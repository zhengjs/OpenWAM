"""OpenWAM joint video-action trainer (self-contained).

Call order — core skeleton only:

  __init__():  seed -> build_architecture -> freeze -> init_schedulers
               -> [latent setup] -> log param counts
  train():     build optimizer/dataloader/scheduler -> setup output dir
               -> accelerate prepare -> loop{ compute_loss -> backward/clip/step
               -> reduce metrics -> log step -> maybe save ckpt }
               -> finish_training (final ckpt, drop resume state, close wandb)

Methods below are ordered by call sequence: __init__, train, then the
helpers in the order train() reaches them (sub-helpers follow their caller).

Stateless helpers live in ``openwam.train.utils`` (config / param report / LR /
wandb / metric reduction / debug-CSV / checkpoint mgmt / optimizer groups /
seeding).

Usage:
    trainer = OpenWAMTrainer(cfg, accelerator, dataset)
    trainer.train()
"""

import contextlib
import functools
import math
import time as _time

import os

import torch
from tqdm import tqdm
from omegaconf import DictConfig

from openwam.contracts.data_contract import ModelInputBatch
from openwam.dataloader.utils.robot_data_adapter import collate_training_batch
from openwam.train.utils.checkpointing import (
    compute_resume_position,
    finalize_keep_weights_only,
    find_latest_accel_state,
    load_full_state,
    manage_checkpoints,
    save_config,
    save_full_state,
    save_normalization_stats,
    save_weights,
    verify_resume_normalization_stats,
)
from openwam.train.utils.optimizer_groups import build_trainable_parameters
from openwam.train.utils.seeding import per_step_seed, seed_process, wire_sampler_seed
from openwam.train.utils.training_utils import (
    build_cosine_scheduler,
    cfg_get,
    init_visualizer,
    log_parameter_counts,
    reduce_step_metrics,
    write_debug_loss_row,
)

from openwam.utils.logger import get_logger, set_log_dir

logger = get_logger(__name__)


def _apply_debug_num_layers(model_cfg, num_layers: int) -> None:
    """Truncate transformer depth in-place on model_cfg before architecture build."""
    from omegaconf import OmegaConf

    n = int(num_layers)
    vlm_cfg = cfg_get(model_cfg, "vlm_backbone", None)
    if vlm_cfg is not None:
        if isinstance(vlm_cfg, DictConfig):
            OmegaConf.set_struct(vlm_cfg, False)
        vlm_cfg["num_hidden_layers"] = n
    for branch_key in ("connector", "action_backbone"):
        branch_cfg = cfg_get(model_cfg, branch_key, None)
        if branch_cfg is not None and cfg_get(branch_cfg, "num_layers", None) is not None:
            if isinstance(branch_cfg, DictConfig):
                OmegaConf.set_struct(branch_cfg, False)
            branch_cfg["num_layers"] = min(int(branch_cfg["num_layers"]), n)


class OpenWAMTrainer:
    """Joint video-action trainer for OpenWAM. See module docstring for call order.

    Args:
        cfg: Hydra DictConfig with model, training, data, project sections.
        accelerator: HuggingFace Accelerator instance.
        dataset: Training dataset (used for action stats loading).
    """

    _active_sampler = None

    # (1) Constructor — seed -> build architecture -> freeze -> init schedulers -> param report.
    def __init__(self, cfg: DictConfig, accelerator=None, dataset=None):
        self.cfg = cfg
        self.dataset = dataset
        self.accelerator = accelerator

        # ---- Reproducible seed (FastWAM-style, yaml-driven) ----
        # Seed before build_architecture so DiT/ActionDiT weight init is
        # deterministic. seed_process uses the same RANK_OFFSET rank stride as
        # per_step_seed and the launcher's seed_everything, so a process's init
        # and per-step seeds share one rank window (cudnn left to the launcher).
        project_cfg = getattr(cfg, "project", None)
        yaml_seed = getattr(project_cfg, "seed", None) if project_cfg is not None else None
        self._rank = int(os.environ.get("RANK", 0))
        self._run_seed = int(yaml_seed) if yaml_seed is not None else None
        if self._run_seed is not None:
            seed_process(self._run_seed, rank=self._rank)
            logger.info("Reproducible mode: cfg.project.seed=%d (rank=%d)", self._run_seed, self._rank)

        t = cfg.training
        m = cfg.model

        # Build architecture (creates video_backbone internally from config).
        from openwam.model import build_architecture, resolve_architecture_config

        # Finetune/resume: build from the self-contained checkpoint dir
        # (skeletons from its config.yaml component specs, weights from its
        # safetensors) so model.video_backbone.model_path need not exist on
        # this host. Weights land here, BEFORE the freeze below. The ckpt config
        # is the reconstruction BASE only — on finetune this run's cfg.model is
        # layered on top (see ckpt_model_loader.merge_ckpt_model_cfg).
        finetune_path = cfg_get(t, "finetune_ckpt_path", None) or None
        resume_path = cfg_get(t, "resume_ckpt_path", None) or None
        if finetune_path and resume_path:
            raise ValueError("finetune_ckpt_path and resume_ckpt_path are mutually exclusive; set at most one.")
        self._ckpt_source_dir = finetune_path or resume_path
        if self._ckpt_source_dir is not None:
            from openwam.train.utils.ckpt_model_loader import (
                build_architecture_from_ckpt_dir,
                propagate_component_specs,
                warn_live_model_cfg_ignored,
            )

            # Finetune starts a NEW run: the ckpt config is only the
            # reconstruction base (it alone carries the component/tokenizer
            # specs), and this run's cfg.model overrides it — merged in place, so
            # the architecture built here and the config save_config() writes to
            # the new run dir are the same one. Resume continues ONE run whose
            # config.yaml is already on disk and is reused untouched, so there the
            # ckpt config stays authoritative and divergence is only reported.
            resolved_arch, self.architecture, ckpt_cfg = build_architecture_from_ckpt_dir(
                self._ckpt_source_dir,
                weights_required=finetune_path is not None,
                override_cfg=cfg if finetune_path is not None else None,
            )
            if finetune_path is not None:
                # The merge replaced the cfg.model node, so `m` (bound above)
                # still points at the pre-merge one — rebind it before `freeze`
                # and the architecture logging below read from it.
                m = cfg.model
            else:
                warn_live_model_cfg_ignored(ckpt_cfg, cfg, self._ckpt_source_dir)
                propagate_component_specs(ckpt_cfg, cfg)
        else:
            debug_num_layers = cfg_get(t, "debug_num_layers", None)
            if debug_num_layers is not None:
                _apply_debug_num_layers(m, int(debug_num_layers))
            resolved_arch = resolve_architecture_config(m)
            self.architecture = build_architecture(resolved_arch.registry_name, resolved_arch.params)
        logger.info("Architecture: %s", resolved_arch.registry_name)

        # Device placement: skip .to(device) when initialize_model_on_cpu and a real
        # training Accelerator is present — DeepSpeed's prepare() then handles the move.
        # On CPU-only hosts keep float32 so ops without bf16 CPU kernels don't fail.
        _init_on_cpu = bool(t.get("initialize_model_on_cpu", False))
        _on_cpu = not torch.cuda.is_available() or (
            self.accelerator is not None and self.accelerator.device.type == "cpu"
        )
        if not (_init_on_cpu and self.accelerator is not None):
            target_device = torch.device("cpu") if _on_cpu else self.architecture.device
            target_dtype = torch.float32 if _on_cpu else self.architecture.dtype
            self.architecture.set_dtype_device(target_dtype, target_device)

        self._active_sampler = None

        # --- Freeze & no_grad: declared per-architecture in the model yaml;
        # freeze_modules disables parameter updates (module or param paths),
        # wrap_frozen_in_no_grad adds torch.no_grad (explicit list or graph-inferred).
        freeze_list = list(getattr(m, "freeze", []) or [])
        for name in self.architecture.freeze_modules(freeze_list):
            logger.info("Frozen: %s", name)
        if hasattr(self.architecture, "wrap_frozen_in_no_grad"):
            no_grad_cfg = getattr(m, "no_grad", None)
            no_grad_list = list(no_grad_cfg) if no_grad_cfg is not None else None
            for name in self.architecture.wrap_frozen_in_no_grad(no_grad_list):
                logger.info("No-grad: %s", name)

        # Hand the generic training config to the architecture: it owns every
        # algorithm-specific setup step (denoise scheduler grids, timestep
        # sampling window, activation checkpointing), so the trainer stays a
        # framework-agnostic training loop.
        self.architecture.setup_training(t)

        # Loss weights from the training config
        self.lambda_video = float(t.lambda_video)
        self.lambda_action = float(t.lambda_action)

        self.model = self  # self-reference some external callers expect

        is_main = self.accelerator is None or self.accelerator.is_main_process
        log_parameter_counts(self.architecture, is_main=is_main)

    # (2) Driver — resolve mode -> build optimizer/dataloader/scheduler -> setup dir
    #     -> accelerate prepare -> (resume) -> dispatch to the epoch or step loop
    #     -> finish_training.
    def train(self, num_epochs: int = None, max_steps: int = None):
        """Run the training loop (HuggingFace Accelerate distributed).

        Two mutually exclusive stop modes:
          - epoch-based (``num_epochs``): run exactly ``num_epochs`` passes.
          - iter-based (``max_steps``): run until ``global_step`` reaches
            ``max_steps`` (micro-steps), restarting the dataloader as needed.
        Setting both is rejected so the stop condition is never ambiguous.

        Three entry modes (train.yaml finetune/resume fields): fresh, finetune warm-start
        (weights loaded at construction), or resume (load full state after prepare).
        """
        t = self.cfg.training
        num_epochs = num_epochs or cfg_get(t, "num_epochs", None)
        num_epochs = int(num_epochs) if num_epochs is not None else None
        max_steps = max_steps or getattr(t, "max_steps", None)
        max_steps = int(max_steps) if max_steps else None
        debug = bool(getattr(t, "debug", False))
        if num_epochs is None and max_steps is None:
            if debug:
                # Debug with no explicit horizon: fall back to a short iter-based run.
                max_steps = 20
                logger.info("DEBUG mode: no explicit horizon, defaulting to iter-based max_steps=%d", max_steps)
            else:
                raise ValueError(
                    "training.num_epochs and training.max_steps are both unset; "
                    "set num_epochs for epoch-based training, or max_steps for iter-based training."
                )
        if num_epochs is not None and max_steps is not None:
            raise ValueError(
                "training.num_epochs and training.max_steps are mutually exclusive; "
                "set num_epochs for epoch-based training, or max_steps for iter-based training."
            )

        epoch_mode = num_epochs is not None

        batch_size = int(t.batch_size)
        grad_accum = int(t.gradient_accumulation_steps)

        # finetune/resume validation + architecture construction happen in
        # __init__ (self-contained ckpt-dir path); only resume needs a path here.
        resume_path = cfg_get(t, "resume_ckpt_path", None) or None

        optimizer = self.build_optimizer()
        self._prepare_dataset_schedule(num_epochs=num_epochs, max_steps=max_steps, batch_size=batch_size)
        dataloader = self.build_dataloader(batch_size)
        max_grad_norm = float(t.max_grad_norm) if getattr(t, "max_grad_norm", None) else None

        n_proc = self.accelerator.num_processes
        if epoch_mode:
            # prepare() shards the dataloader ~1/n_proc; fold that in so total_opt_steps is the
            # per-process optimizer steps the loop actually runs.
            steps_per_epoch = math.ceil(math.ceil(len(dataloader) / grad_accum) / n_proc)
            total_opt_steps = steps_per_epoch * num_epochs
        else:
            # max_steps counts micro-steps (global_step); convert to optimizer steps for the LR horizon.
            total_opt_steps = math.ceil(max_steps / grad_accum)
        scheduler = self.build_lr_scheduler(optimizer, total_opt_steps, debug=debug)

        if debug and not epoch_mode:
            # Debug keeps its dense checkpoint cadence on the iter-based path only; an
            # epoch-based debug run stays on the configured save_steps.
            save_steps = min(10, max_steps)
            logger.info("DEBUG mode: iter-based max_steps=%d, save@%d, constant LR", max_steps, save_steps)
        else:
            save_steps = getattr(t, "save_steps", None)
            if save_steps is not None:
                save_steps = int(save_steps)
        keep_last_k = int(getattr(t, "keep_last_k_ckpts", 3))
        save_full_states_for_resume = bool(getattr(t, "save_full_states_for_resume", False))
        vis_steps = int(getattr(t, "vis_steps", 0) or 0)

        # Finetune warm-start weights were already loaded at architecture
        # construction (__init__, self-contained ckpt-dir path). Step stays 0.

        output_path, resume_state_dir = self.setup_output_dir(debug, resume_path)
        optimizer, dataloader, scheduler = self.prepare_accelerate(optimizer, dataloader, scheduler)
        # Pretrained HF/video backbones (from_pretrained / .eval()) start with
        # training=False; ensure trainable modules enter train mode before the loop
        # so gradient checkpointing (self.gradient_checkpointing and self.training)
        # and dropout run. BaseArchitecture.train() keeps explicit no_grad in eval.
        if hasattr(self.architecture, "train"):
            self.architecture.train()

        if self._run_seed is not None:
            from openwam.dataloader.dataset.iter_mixture_dataset import IterMixtureDataset
            from openwam.dataloader.dataset.mixture_dataset import MixtureDataset

            if isinstance(self.dataset, (MixtureDataset, IterMixtureDataset)):
                logger.info(
                    "Skipping DataLoader sampler seed wiring for %s; "
                    "sampling order is seeded by the dataset/sampler itself.",
                    type(self.dataset).__name__,
                )
            else:
                wire_sampler_seed(dataloader, int(self._run_seed), rank=self._rank)

        all_params = [p for group in optimizer.param_groups for p in group["params"]]

        is_main = self.accelerator is None or self.accelerator.is_main_process
        # Training-curve backend (project.vis_backend: wandb / tensorboard / none); debug runs skip it.
        log_visualizer = None if (debug or not is_main) else init_visualizer(self.cfg, output_path)

        opt_step = 0
        global_step = 0
        start_epoch = 0
        skip_first = 0

        # Resume: restore full state AFTER prepare, then map global_step -> (epoch, skip).
        if resume_state_dir is not None:
            global_step, opt_step, start_epoch, skip_first = self.resume_if_configured(
                resume_state_dir, dataloader, grad_accum
            )
            already_done = start_epoch >= num_epochs if epoch_mode else global_step >= max_steps
            if already_done:
                logger.info("[resume] global_step=%d already complete; finishing.", global_step)
                self.finish_training(output_path, global_step, save_steps, keep_last_k, is_main, log_visualizer)
                return
            if skip_first > 0 and self._run_seed is None:
                logger.warning(
                    "[resume] mid-epoch resume (skip_first=%d) without project.seed: DataLoader "
                    "shuffle is non-reproducible, so the resumed epoch's batch order differs from "
                    "the original run — samples may be silently re-fed or skipped. Set project.seed "
                    "for faithful mid-epoch resume.",
                    skip_first,
                )

        # Progress-bar horizon: read len() AFTER prepare, which shards the dataloader per rank.
        total_steps = len(dataloader) * num_epochs if epoch_mode else max_steps
        pbar = tqdm(total=total_steps, desc="Training", unit="step", initial=min(global_step, total_steps))

        assert self.accelerator is not None, "OpenWAMTrainer requires an Accelerator"

        step_t0 = _time.monotonic()

        def begin_epoch(epoch):
            """Per-epoch setup: reshuffle hooks + resume batch skipping. Returns the batch iterator."""
            if hasattr(dataloader, "set_epoch"):
                dataloader.set_epoch(epoch)
            if hasattr(self.dataset, "set_epoch"):
                self.dataset.set_epoch(epoch)
            # On the resumed epoch, skip the batches already consumed before the checkpoint.
            # WeightAnnealingSampler restores its consumed position via sampler state_dict directly.
            if epoch == start_epoch and skip_first > 0 and self._active_sampler is None:
                from accelerate import skip_first_batches

                return skip_first_batches(dataloader, skip_first)
            return dataloader

        def training_step(batch, epoch):
            """One micro-step: seed -> forward/backward -> optimizer step -> metrics -> log -> maybe save."""
            nonlocal global_step, opt_step, step_t0

            # Per-step manual_seed makes timestep + noise sampling in compute_loss
            # reproducible across runs and ZeRO stages: same (rank, step) -> same RNG,
            # different ranks at the same step keep in-batch timestep diversity.
            # Gated on _run_seed so unseeded production runs stay fully stochastic.
            if self._run_seed is not None:
                step_seed = per_step_seed(self._run_seed, rank=self._rank, step=global_step)
                torch.manual_seed(step_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(step_seed)
            autocast_ctx = self.accelerator.autocast() if self._plain_mixed_precision() else contextlib.nullcontext()
            with self.accelerator.accumulate(self.architecture), autocast_ctx:
                losses = self.compute_loss(batch)
                loss = losses["total"]
                self.accelerator.backward(loss)

                grad_norm = torch.tensor(0.0, device=loss.device)
                if self.accelerator.sync_gradients:
                    if max_grad_norm is not None:
                        grad_norm_val = self.accelerator.clip_grad_norm_(all_params, max_grad_norm)
                        grad_norm = torch.tensor(float(grad_norm_val or 0.0), device=loss.device)
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    optimizer.zero_grad()
                    opt_step += 1

            global_step += 1

            metrics = reduce_step_metrics(self.accelerator, losses, grad_norm)

            current_lr = optimizer.param_groups[0]["lr"]
            _now = _time.monotonic()
            steps_per_sec = 1.0 / max(_now - step_t0, 1e-9)
            step_t0 = _now

            self.log_step(
                metrics=metrics,
                global_step=global_step,
                opt_step=opt_step,
                epoch=epoch,
                lr=current_lr,
                steps_per_sec=steps_per_sec,
                batch_size=batch_size,
                pbar=pbar,
                log_visualizer=log_visualizer,
                debug=debug,
                output_path=output_path,
            )

            # training.vis_steps: cameras / BEV / control-curve panel for sample 0 of the batch.
            if vis_steps and global_step % vis_steps == 0 and is_main:
                self._render_training_sample(batch, global_step, output_path, log_visualizer)

            # save_steps: write the weights line (+ the resumable full state when
            # save_full_states_for_resume=true), then prune in lockstep.
            if save_steps and global_step > 0 and global_step % save_steps == 0:
                save_weights(self.accelerator, self.architecture, output_path, global_step, final=False)
                if save_full_states_for_resume:
                    save_full_state(
                        self.accelerator,
                        output_path,
                        global_step,
                        opt_step,
                        epoch,
                        sampler=self._active_sampler,
                    )
                if is_main:
                    manage_checkpoints(output_path, keep_last_k)

        def run_epochs():
            """Epoch-based loop: exactly ``num_epochs`` passes, no step cap."""
            for epoch in range(start_epoch, num_epochs):
                for batch in begin_epoch(epoch):
                    training_step(batch, epoch)

        def run_steps():
            """Iter-based loop: restart the loader until ``global_step`` reaches ``max_steps``.

            A pass that yields zero batches cannot advance ``global_step`` and would
            spin forever, so it fails loudly instead (e.g. a sampler plan already
            exhausted by resume).
            """
            epoch = start_epoch
            while global_step < max_steps:
                consumed = 0
                for batch in begin_epoch(epoch):
                    training_step(batch, epoch)
                    consumed += 1
                    if global_step >= max_steps:
                        break
                if consumed == 0:
                    raise RuntimeError(
                        f"Iter-based training stalled: epoch {epoch} yielded no batches "
                        f"(global_step={global_step}, max_steps={max_steps}). The dataloader / "
                        "sampler plan is exhausted — check the sampler horizon or the resume position."
                    )
                epoch += 1

        if epoch_mode:
            run_epochs()
        else:
            run_steps()

        pbar.close()
        self.finish_training(output_path, global_step, save_steps, keep_last_k, is_main, log_visualizer)

    # (3) Called by train() first — AdamW over the per-module (action/video) LR param groups.
    def _prepare_dataset_schedule(self, *, num_epochs, max_steps, batch_size: int) -> None:
        """Bind epoch horizon for MixtureDataset or attach WeightAnnealingSampler for IterMixtureDataset.

        The two horizons are mutually exclusive, so the sampler plan comes from
        exactly one of them (no ``min()`` mixing): ``epoch_steps * num_epochs`` in
        epoch mode, ``max_steps`` in iter mode.
        """
        if self.dataset is None:
            return
        from openwam.dataloader.dataset.iter_mixture_dataset import IterMixtureDataset, WeightAnnealingSampler
        from openwam.dataloader.dataset.mixture_dataset import MixtureDataset

        if isinstance(self.dataset, MixtureDataset):
            if num_epochs is not None:
                self.dataset.set_num_epochs(int(num_epochs))
            return

        if not isinstance(self.dataset, IterMixtureDataset):
            return

        dl_cfg = getattr(self.cfg, "dataloader", None)
        world_size = self.accelerator.num_processes if self.accelerator is not None else 1
        rank = self.accelerator.process_index if self.accelerator is not None else self._rank
        n_src = len(self.dataset.datasets)

        start_w = [1.0] * n_src
        end_w = [1.0] * n_src
        datasets_cfg = cfg_get(dl_cfg, "datasets", None) if dl_cfg is not None else None
        if isinstance(datasets_cfg, (dict, DictConfig)):
            for i, name in enumerate(self.dataset.names):
                sub = datasets_cfg.get(name) if name in datasets_cfg else None
                if sub is not None:
                    w = float(cfg_get(sub, "weight", 1.0))
                    start_w[i] = float(cfg_get(sub, "weight_start", w))
                    end_w[i] = float(cfg_get(sub, "weight_end", w))
        elif isinstance(datasets_cfg, list):
            enabled_subs = [c for c in datasets_cfg if bool(cfg_get(c, "enabled", True))]
            if len(enabled_subs) == n_src:
                for i, sub in enumerate(enabled_subs):
                    w = float(cfg_get(sub, "weight", 1.0))
                    start_w[i] = float(cfg_get(sub, "weight_start", w))
                    end_w[i] = float(cfg_get(sub, "weight_end", w))

        total_real = sum(len(d) for d in self.dataset.datasets)
        epoch_steps = max(1, math.ceil(total_real / max(batch_size * world_size, 1)))
        if num_epochs is not None:
            sampler_steps = epoch_steps * int(num_epochs)
        else:
            sampler_steps = int(max_steps)

        schedule = (
            str(cfg_get(dl_cfg, "weight_anneal_schedule", cfg_get(dl_cfg, "schedule", "linear")))
            if dl_cfg is not None
            else "linear"
        )
        default_seed = self._run_seed if self._run_seed is not None else 42
        seed = int(cfg_get(dl_cfg, "seed", default_seed)) if dl_cfg is not None else int(default_seed)
        sample_seed = cfg_get(dl_cfg, "sample_seed", None) if dl_cfg is not None else None
        self._active_sampler = WeightAnnealingSampler(
            self.dataset,
            weight_start=start_w,
            weight_end=end_w,
            total_steps=max(1, sampler_steps),
            batch_size=batch_size,
            rank=rank,
            world_size=world_size,
            seed=seed,
            sample_seed=int(sample_seed) if sample_seed is not None else None,
            schedule=schedule,
        )

    def build_optimizer(self) -> torch.optim.Optimizer:
        """AdamW over the per-module (action/video) LR parameter groups."""
        t = self.cfg.training
        params = build_trainable_parameters(
            self,
            action_lr=float(t.action_lr) if getattr(t, "action_lr", None) else None,
            video_lr=float(t.video_lr) if getattr(t, "video_lr", None) else None,
        )
        betas = tuple(getattr(t, "adam_betas", [0.9, 0.95]))
        foreach = getattr(t, "adam_foreach", None)
        extra = {"foreach": bool(foreach)} if foreach is not None else {}
        return torch.optim.AdamW(params, lr=float(t.learning_rate), weight_decay=float(t.weight_decay), betas=betas, **extra)

    # (4) Called by train() — build the training DataLoader (seeded generator when reproducible).
    def build_dataloader(self, batch_size: int) -> torch.utils.data.DataLoader:
        """Build the training DataLoader.

        ``MixtureDataset`` already owns a shuffled virtual index map and
        reshuffles it in ``set_epoch``.  Do not wrap it in PyTorch's
        ``RandomSampler``: on a large mixture that would build a second full-size
        permutation, convert it to Python integers, and duplicate it in every
        rank. Other datasets keep the standard DataLoader shuffle.

        When ``cfg.project.seed`` is set, wires a per-rank ``generator`` and a
        ``worker_init_fn`` so dataset-side randomness is reproducible across
        runs while keeping per-epoch / per-worker variation.
        """
        from openwam.dataloader.dataset.iter_mixture_dataset import IterMixtureDataset
        from openwam.dataloader.dataset.mixture_dataset import MixtureDataset

        t = self.cfg.training
        has_custom_sampler = self._active_sampler is not None
        shuffle = not isinstance(self.dataset, (MixtureDataset, IterMixtureDataset)) and not has_custom_sampler
        padding_side = str(getattr(t, "padding_side", "right") or "right")
        if padding_side == "left":
            logger.info(
                "Collate left padding enabled (training.padding_side=left); pair it with "
                "vlm_backbone.padding_side=left for the prompt/tokenizer path."
            )
        kwargs: dict = dict(
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=int(t.dataset_num_workers),
            collate_fn=functools.partial(collate_training_batch, padding_side=padding_side),
            pin_memory=torch.cuda.is_available(),
        )
        if has_custom_sampler:
            kwargs["sampler"] = self._active_sampler
        elif not shuffle:
            logger.info(
                "DataLoader shuffle disabled for %s; its sampling order is owned by the dataset.",
                type(self.dataset).__name__,
            )
        if self._run_seed is not None:
            from openwam.train.utils.seeding import dataloader_worker_init_fn, make_dataloader_generator

            kwargs["generator"] = make_dataloader_generator(self._run_seed, rank=self._rank)
            kwargs["worker_init_fn"] = dataloader_worker_init_fn
        return torch.utils.data.DataLoader(self.dataset, **kwargs)

    # (5) Called by train() — linear-warmup + cosine schedule, or None (constant LR / debug).
    def build_lr_scheduler(self, optimizer, total_opt_steps: int, debug: bool = False):
        """Linear-warmup + cosine schedule, or None (constant LR / debug)."""
        t = self.cfg.training
        if debug:
            return None
        if getattr(t, "lr_scheduler", None) == "cosine":
            return build_cosine_scheduler(
                optimizer, total_opt_steps=total_opt_steps, cfg=self.cfg, num_processes=self.accelerator.num_processes
            )
        return None

    # (6) Called by train() — locate/create the run dir and resolve the resume state dir.
    def setup_output_dir(self, debug: bool, resume_path: str | None) -> tuple[str, str | None]:
        """Locate/create the run dir and resolve the resume state dir.

        With a usable resume state the run dir is REUSED (assets/config/norm already
        present); otherwise rank-0 creates a fresh timestamped dir and broadcasts it.
        All ranks resolve ``resume_state_dir`` independently (shared FS, deterministic),
        so a missing-state error raises on every rank without deadlocking the broadcast.
        Returns ``(output_path, resume_state_dir)``.
        """
        base_output_path = getattr(self.cfg.training, "output_path", "./models")
        is_main = self.accelerator.is_main_process

        resume_state_dir = find_latest_accel_state(resume_path) if resume_path else None
        if resume_path and resume_state_dir is None:
            raise FileNotFoundError(
                f"resume_ckpt_path={resume_path} has no usable accel_state_step_*; full states "
                f"are only written when training.save_full_states_for_resume=true (and a finished run drops "
                f"them) — use finetune_ckpt_path to warm-start from weights instead."
            )
        if resume_state_dir is not None:
            output_path = os.path.dirname(resume_state_dir)
            set_log_dir(os.path.join(output_path, "logs"), migrate_existing=True)
            logger.info("[resume] reusing run dir %s (state=%s)", output_path, os.path.basename(resume_state_dir))
            # Keep the checkpoint-dir deploy artifact; refuse resume when it
            # diverges from the dataset transform (legacy or regenerated stats).
            if self.dataset is not None:
                verify_resume_normalization_stats(output_path, self.dataset)
            return output_path, resume_state_dir

        if is_main:
            from datetime import datetime

            run_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            if debug:
                run_dir_name += "_debug"
            output_path = os.path.join(base_output_path, run_dir_name)
            os.makedirs(output_path, exist_ok=True)
            # Self-contained deploy: backbones save assets, then config + action stats.
            # BEFORE save_config so config.yaml carries the merged reconstruction specs.
            self.architecture.save_assets_for_deployment(output_path, self.cfg)
            if self._ckpt_source_dir is not None:
                # Self-contained finetune/resume: model_path may be unreachable,
                # so relay the tokenizer files from the source ckpt dir instead.
                from openwam.train.utils.ckpt_model_loader import copy_ckpt_artifacts

                copy_ckpt_artifacts(self._ckpt_source_dir, output_path)
            save_config(output_path, self.cfg)
            if self.dataset is not None:
                save_normalization_stats(output_path, self.dataset)
        else:
            output_path = None
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            path_list = [output_path] if is_main else [None]
            dist.broadcast_object_list(path_list, src=0)
            output_path = path_list[0]
        if output_path:
            set_log_dir(os.path.join(output_path, "logs"), migrate_existing=True)
        logger.info("Checkpoints will be saved to %s", output_path)
        return output_path, None

    # (7) Called by train() — wrap architecture/optimizer/dataloader with the DeepSpeed Accelerator.
    def _plain_mixed_precision(self) -> str | None:
        """Accelerate mixed-precision mode under a plain (non-DeepSpeed) Accelerator, else ``None``.

        Plain Accelerator (direct single-process launch): bf16/fp16 mixed precision
        carries no fp32 master weights, so a trainable param updated in bf16 rounds an
        Adam step (~lr) below half a bf16 ULP away (norm gains at 1.0 never move at
        lr 1e-4). DeepSpeed keeps its own fp32 master copies and is not affected.
        """
        state = getattr(self.accelerator, "state", None)
        if getattr(state, "deepspeed_plugin", None) is not None:
            return None
        mode = getattr(self.accelerator, "mixed_precision", "no")
        return mode if mode and mode != "no" else None

    def prepare_accelerate(self, optimizer, dataloader, scheduler):
        """Wrap architecture/optimizer/dataloader with the DeepSpeed Accelerator."""
        prepare_args = [self.architecture, optimizer, dataloader]
        if scheduler is not None:
            prepare_args.append(scheduler)
            self.architecture, optimizer, dataloader, scheduler = self.accelerator.prepare(*prepare_args)
        else:
            self.architecture, optimizer, dataloader = self.accelerator.prepare(*prepare_args)
        # After prepare, self.architecture is the wrapped handle used for the loop's
        # forward/backward. Architecture-level helpers must run on the UNDERLYING
        # module, not the wrapper: DeepSpeedEngine.__getattr__ forwards unknown attrs
        # to the inner module, but DistributedDataParallel does NOT — so calling
        # set_dtype_device/move_frozen_to_device on the wrapper would raise
        # AttributeError under a hypothetical plain-DDP accelerator (world_size>1).
        # unwrap_model returns the inner module for both backends (no-op single-GPU,
        # where Accelerate adds no wrapper). NB: this only covers these setup-time
        # helpers — the training loop's self.architecture.prepare_inputs/compute_loss
        # calls would hit the same non-forwarding wrapper if a non-DeepSpeed multi-GPU
        # path is ever reintroduced.
        arch = self.accelerator.unwrap_model(self.architecture)
        # Propagate device down through architecture; frozen modules (T5/VAE) idempotent move.
        target_dtype = torch.float32 if self.accelerator.device.type == "cpu" else arch.dtype
        arch.set_dtype_device(target_dtype, self.accelerator.device)
        arch.move_frozen_to_device(self.accelerator.device)
        # Trainable params stay in fp32 under plain-Accelerator mixed precision and
        # autocast runs the matmuls in bf16 (see _plain_mixed_precision / training_step),
        # unless training.plain_fp32_params is explicitly disabled (e.g. >1B co-training on 16 GB).
        mixed_precision = self._plain_mixed_precision()
        t_cfg = getattr(getattr(self, "cfg", None), "training", None)
        plain_fp32 = bool(getattr(t_cfg, "plain_fp32_params", True))
        if mixed_precision and plain_fp32:
            for p in arch.parameters():
                if p.requires_grad:
                    p.data = p.data.float()
            logger.info("Trainable params kept in fp32 under %s autocast (no DeepSpeed master weights)", mixed_precision)
        logger.info(
            "architecture wrapped (%s), device=%s",
            type(self.architecture).__name__,
            self.accelerator.device,
        )
        return optimizer, dataloader, scheduler

    # (8) Called by train() on the resume path — restore full state, map step -> (start_epoch, skip).
    def resume_if_configured(self, resume_state_dir: str, dataloader, grad_accum: int) -> tuple[int, int, int, int]:
        """Load full state (after prepare) and map global_step -> (start_epoch, skip_first_batches).

        Returns (global_step, opt_step, start_epoch, skip).
        """
        is_main = self.accelerator.is_main_process
        if is_main:
            logger.info("[resume] loading Accelerate state from %s", resume_state_dir)
        meta = load_full_state(self.accelerator, resume_state_dir, sampler=self._active_sampler)
        global_step = int(meta.get("global_step", 0))
        # Align global_step to the grad_accum boundary skip was floored to, then derive
        # opt_step from it — otherwise floored-off batches re-train and per-step seeds
        # (keyed on global_step) drift. No-op at grad_accum=1.
        start_epoch, skip, global_step = compute_resume_position(global_step, len(dataloader), grad_accum)
        opt_step = global_step // grad_accum
        if is_main:
            logger.info(
                "[resume] resumed at global_step=%d opt_step=%d epoch=%d skip_first=%d",
                global_step,
                opt_step,
                start_epoch,
                skip,
            )
        return global_step, opt_step, start_epoch, skip

    # (9) Called each step in train()'s loop — joint video-action loss dict (total/video/action).
    def compute_loss(self, batch) -> dict:
        """Compute joint video-action loss. Returns dict: total/video/action.

        ``batch`` is the contract ``ModelInputBatch`` produced by the
        DataLoader's ``collate_training_batch``."""
        if not isinstance(batch, (list, ModelInputBatch)):
            batch = [batch]

        inputs = self.architecture.prepare_inputs(batch)
        if self.lambda_action > 0 and inputs.get("actions") is None:
            raise ValueError("lambda_action > 0 but no action in data.")

        result = self.architecture.compute_loss(
            **inputs,
            lambda_video=self.lambda_video,
            lambda_action=self.lambda_action,
        )

        out = {
            "total": result["loss"],
            "video": result.get("loss_video", torch.tensor(0.0)),
            "action": result.get("loss_action", torch.tensor(0.0)),
        }
        if result.get("loss_vlm") is not None:
            out["vlm"] = result["loss_vlm"]
        return out

    # Called every training.vis_steps steps — driving sample panel for the current batch.
    def _render_training_sample(self, batch, global_step: int, output_path: str, log_visualizer) -> None:
        """Render the driving sample panel (see openwam.utils.driving_visualizer) for the current batch.

        Writes ``<output_path>/visuals/step_<n>.png`` (+ the html gallery) and pushes the
        image to the visualizer when it supports ``log_image``. A diagnostic must never
        kill the run, so rendering errors are logged and swallowed.
        """
        from openwam.utils.driving_visualizer import render_training_sample

        try:
            arch = self.accelerator.unwrap_model(self.architecture)
            image = render_training_sample(batch, architecture=arch, step=global_step, output_path=output_path)
        except Exception as exc:  # noqa: BLE001 - visualization is best effort
            logger.warning("training visualization failed at step %d: %s", global_step, exc)
            return
        if image is not None and log_visualizer is not None and hasattr(log_visualizer, "log_image"):
            log_visualizer.log_image("train/sample", image, step=global_step)

    # (10) Called each step in train()'s loop — progress bar, visualizer log, periodic / debug loss line, debug CSV.
    def log_step(
        self,
        *,
        metrics,
        global_step,
        opt_step,
        epoch,
        lr,
        steps_per_sec,
        batch_size,
        pbar,
        log_visualizer,
        debug,
        output_path,
    ) -> None:
        """Update progress bar, log to the visualizer, write the run-log loss line and (debug) the loss-history CSV row."""
        labels = [("action", "loss_action")]
        if "loss_vlm" in metrics:
            labels.append(("vlm", "loss_vlm"))
        loss_total = metrics["loss_total"]
        loss_video = metrics["loss_video"]
        grad_norm = metrics["grad_norm"]

        if pbar is not None:
            postfix = {"loss": f"{loss_total:.4f}", "video": f"{loss_video:.4f}"}
            for name, key in labels:
                postfix[name] = f"{metrics[key]:.4f}"
            postfix["lr"] = f"{lr:.2e}"
            postfix["epoch"] = epoch
            pbar.set_postfix(postfix)
            pbar.update(1)

        if log_visualizer is not None:
            num_procs = self.accelerator.num_processes if self.accelerator is not None else 1
            log_dict = {
                "train/loss": loss_total,
                "train/loss_video": loss_video,
                "train/grad_norm": grad_norm,
                "train/lr": lr,
                "performance/steps_per_sec": steps_per_sec,
                "performance/samples_per_sec": steps_per_sec * batch_size * num_procs,
            }
            for name, key in labels:
                log_dict[f"train/loss_{name}"] = metrics[key]
            log_visualizer.log(log_dict, step=global_step)

        # Loss line to the run log: every step in debug mode, otherwise every
        # ``training.log_steps`` steps (0/null disables) on the main rank only.
        is_main = self.accelerator is None or self.accelerator.is_main_process
        training_cfg = getattr(getattr(self, "cfg", None), "training", None)
        log_steps = int(getattr(training_cfg, "log_steps", 0) or 0)
        periodic = log_steps > 0 and global_step % log_steps == 0
        if (debug or periodic) and is_main:
            loss_parts = " ".join(f"{name}={metrics[key]:.6f}" for name, key in labels)
            prefix = "[debug]" if debug else ""
            msg = (
                f"{prefix}[step {global_step:04d} opt {opt_step:04d}] "
                f"loss={loss_total:.6f} video={loss_video:.6f} {loss_parts} "
                f"grad_norm={grad_norm:.6f} lr={lr:.3e} epoch={epoch} "
                f"steps_per_sec={steps_per_sec:.3f}"
            )
            logger.info(msg)
            if debug:
                if pbar is not None:
                    pbar.write(msg)
                else:
                    print(msg, flush=True)

        if not debug:
            return
        if not is_main:
            return

        if output_path:
            write_debug_loss_row(
                output_path,
                labels=labels,
                metrics=metrics,
                global_step=global_step,
                opt_step=opt_step,
                epoch=epoch,
                lr=lr,
                steps_per_sec=steps_per_sec,
            )

    # (11) Called on every train() exit — final weights, drop resume state, close wandb.
    def finish_training(
        self,
        output_path: str,
        global_step: int,
        save_steps,
        keep_last_k: int,
        is_main: bool,
        log_visualizer,
    ) -> None:
        """Unified teardown for every exit path: final weights, drop resume state, close the visualizer.

        Falsy ``save_steps`` = a profiling/no-write run, so no final artifact (matches the
        periodic-save gating). After the final weights land, ``finalize_keep_weights_only``
        removes every ``accel_state_step_*`` and retains the configured number of recent
        weight checkpoints (rank-0, post-barrier).
        """
        if save_steps:
            save_weights(self.accelerator, self.architecture, output_path, global_step, final=True)
        self.accelerator.wait_for_everyone()
        if is_main:
            finalize_keep_weights_only(output_path, keep_last_k)
        if log_visualizer is not None:
            log_visualizer.finish()
