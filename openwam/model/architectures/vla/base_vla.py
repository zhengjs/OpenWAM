"""BaseVLAArchitecture: the VLM-conditioned action-prediction contract shared
by the VLA architecture family (config-driven composition per spec_zh.md
§6.3: ``vlm_backbone + connector + action_head``).

Extends the family-agnostic :class:`BaseArchitecture` and owns the WHOLE
flow as final methods — ingestion, encoding, connector conditioning,
co-training composition, inference — so subclasses never override entry
points and only supply preset/wiring hooks:

- ``DEFAULTS``                 — per-architecture defaults deep-merged under the user config
- ``_init_action_head(cfg)``   — build the action head with VLM-aligned dims
- ``_default_connector()``     — registry name of the preset connector (``None`` = none)
- ``_STATE_IN_INSTRUCTION``    — proprio state rides the instruction as
                                 discretised text tokens (π₀.5 style) instead
                                 of the head's state encoder
- ``_build_prompt_suffix()``   — prompt engineering (OFT: action-token prompt)
- ``_num_last_layers()``       — which hidden layers condition the head
                                 (``None`` = last layer only)
- ``_head_conditioning(cond)`` — unpack :class:`ConnectorOutput` into the
                                 head's per-type shape convention

Inputs cross the boundary as :class:`PipelineContext` (the framework
data-model contract): raw dataset sample dicts are adapted in-place via
``robot_sample_to_context``; contexts carrying worker-side tokenized
``input_ids`` fail fast until the data-chain phase lands, and the latest
context frame is bridged to PIL model-side (the interim until worker-side
qwen_vl_patch pixels land).

Unlike the WAM families there is no video stream: no ``video_backbone`` is
built and ``loss_video`` is always zero; the trainer needs no changes —
``prepare_inputs`` keeps the trainer's ``inputs.get("actions")`` guard
satisfied.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, is_dataclass
from typing import Optional, Union

import numpy as np
import torch
from torch import Tensor

from openwam.contracts.data_contract import ModelInputBatch
from openwam.contracts.model_contract import ConnectorOutput, SystemOutput
from openwam.model.architectures.base import BaseArchitecture
from openwam.model.architectures.utils.common import frame_tensor_to_pil
from openwam.model.vlm_backbone import build_vlm_backbone

logger = logging.getLogger(__name__)


def _merge_dict(base: dict, override: dict) -> dict:
    """Recursive dict merge; ``override`` wins on conflicts."""
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def deep_merge_defaults(defaults, cfg=None) -> dict:
    """Deep-merge per-architecture defaults with the user config; config wins.

    Replaces starVLA's ``merge_framework_config`` / AccessTrackedConfig: plain
    dict or dataclass in, plain dict out. ``cfg`` may be a dict, an OmegaConf
    DictConfig, or ``None``.
    """
    base = asdict(defaults) if is_dataclass(defaults) else dict(defaults)
    if cfg is None:
        return base
    if not isinstance(cfg, dict):
        from omegaconf import OmegaConf

        cfg = OmegaConf.to_container(cfg, resolve=True)
    return _merge_dict(base, cfg)


def state2str_transform(state: "np.ndarray", num_bins: int = 256) -> str:
    """Quantise a state vector into ``num_bins`` uniform bins over [-1, 1]
    and return space-separated bin indices.

    Example: [-0.5, 0.1, 0.8] -> "95 133 203"
    """
    discretized_state = np.digitize(state, bins=np.linspace(-1, 1, num_bins + 1)[:-1]) - 1
    return " ".join(map(str, discretized_state))


def add_discretized_state_to_instruction(instructions: "list[str]", states: "list[np.ndarray]", num_bins: int = 256):
    """Append discretised proprio state tokens to each instruction.

    Format: ``<original instruction> [STATE] <bin indices> [ACTION]``
    Lets the VLM attend to the robot state purely through its existing
    text-token pathway — no extra encoder required (π₀.5 style).
    """
    updated_instructions = []
    for instr, state in zip(instructions, states):
        # Use latest observation step (identical to state[0] when T_hist == 1).
        state_str = state2str_transform(state[-1], num_bins=num_bins)
        updated_instructions.append(f"{instr} [STATE] {state_str} [ACTION]")
    return updated_instructions


def _resize_images(images: list, target_size: tuple) -> list:
    """Resize per-sample PIL image lists to ``target_size`` (H, W)."""
    resized = []
    for multi_view in images:
        resized.append([img.resize((int(target_size[1]), int(target_size[0]))) for img in multi_view])
    return resized


def _global_token_mean(sum_ce: Tensor, n_tokens: Tensor) -> Tensor:
    """Global token-sum CE normalization (§6.5, FluxVLA ``causal_lm`` pattern):
    all-reduce (sum_ce, n_tokens) across ranks when distributed, then divide —
    every rank gets the identical scalar, so long sequences on one rank don't
    dominate per-rank gradients."""
    total = torch.stack([sum_ce.float().reshape(()), n_tokens.float().reshape(())])
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(total)
    return total[0] / total[1].clamp(min=1.0)


class BaseVLAArchitecture(BaseArchitecture):
    """Base class for VLA architecture variants.

    Composes a ``vlm_backbone`` (frozen / trainable VLM feature extractor,
    built via the ``vlm_backbone`` registry), a ``connector`` (conditioning
    layer, built via the connector registry) and an ``action_backbone`` (a
    :class:`VLAActionHead`, built by the subclass ``_init_action_head`` hook).
    Subclasses declare a ``DEFAULTS`` dict merged under the user config and
    supply the preset/wiring hooks listed in the module docstring — every
    entry point is final here.

    Args:
        cfg: Architecture-specific configuration (OmegaConf DictConfig or dict),
            containing the flattened ``architecture:`` block plus the
            ``vlm_backbone:`` group.
    """

    # Per-architecture defaults, deep-merged under the user config.
    DEFAULTS: dict = {}
    # Whether the proprioceptive state rides the instruction as discretised
    # text tokens (π₀.5 style, QwenOFT) instead of the head's state encoder
    # (QwenPI / QwenGR00T).
    _STATE_IN_INSTRUCTION: bool = False

    # --- Construction ---

    def __init__(self, cfg=None):
        if cfg is not None:
            cfg = deep_merge_defaults(self.DEFAULTS, cfg)
        super().__init__(cfg)
        if cfg is not None:
            self._init_vlm_backbone(cfg)
            self.action_backbone = self._init_action_head(cfg)
            self._repeated_diffusion_steps = int(self._cfg_get(cfg, "repeated_diffusion_steps", 1) or 1)
            # Co-training weight (§6.5): 0/None = head-only. > 0 makes the VLM
            # a training target — enforced against the freeze list in
            # ``freeze_modules`` (build-time fast-fail).
            self.vlm_loss_weight = float(self._cfg_get(cfg, "vlm_loss_weight", 0.0) or 0.0)

    def _init_vlm_backbone(self, cfg) -> None:
        """Build the VLM backbone from ``cfg.vlm_backbone`` via the registry,
        then the connector that packages its hidden states for the head.

        Mirrors ``BaseWAMArchitecture._init_video_backbone`` (registry-key
        training path / ``_source`` deploy path are not needed here — the VLM
        is always rebuilt from ``checkpoint_path``).
        """
        vlm_cfg = self._cfg_get(cfg, "vlm_backbone", None)
        if vlm_cfg is None:
            raise ValueError("VLA architectures require a `vlm_backbone` config group.")
        vlm_name = self._cfg_get(vlm_cfg, "name")
        vlm_kwargs = {k: v for k, v in vlm_cfg.items() if k != "name"}
        self.vlm_backbone = build_vlm_backbone(vlm_name, **vlm_kwargs)
        self.connector = self._init_connector(cfg)

    def _init_connector(self, cfg):
        """Build the conditioning connector: ``cfg.connector`` wins over the
        subclass default (``_default_connector``). VLM-aligned connector
        kwargs are resolved regardless of which connector the config picked;
        only kwargs the connector actually accepts are passed (e.g. the
        cross-attn connector takes none)."""
        connector_name = self._cfg_get(cfg, "connector", None) or self._default_connector()
        if connector_name is None:
            return None
        connector_kwargs = dict(self._cfg_get(cfg, "connector_kwargs", None) or {})
        import inspect

        from openwam.model.architectures.connectors import build_connector
        from openwam.model.architectures.connectors.registry import CONNECTOR_REGISTRY

        params = inspect.signature(CONNECTOR_REGISTRY[connector_name]).parameters
        if "num_layers" in params and "num_layers" not in connector_kwargs:
            connector_kwargs["num_layers"] = self.vlm_backbone.num_vl_layers
        if "action_horizon" in params and "action_horizon" not in connector_kwargs:
            head_cfg = self._cfg_get(cfg, "action_head", None)
            connector_kwargs["action_horizon"] = self._cfg_get(head_cfg, "action_horizon", 8)
        return build_connector(connector_name, **connector_kwargs)

    def _default_connector(self) -> Optional[str]:
        """Registry name of the subclass's preset connector (``None`` = none)."""
        return None

    def _init_action_head(self, cfg):
        """Build the :class:`VLAActionHead` from ``cfg.action_head``. Subclasses
        inject the VLM-aligned dims (``hidden_size`` / ``cross_attention_dim`` /
        ``num_layers``) via the factory's ``overrides``."""
        from openwam.model.action_backbone.vla_heads import build_vla_action_head

        head_cfg = self._cfg_get(cfg, "action_head", None)
        return build_vla_action_head(head_cfg)

    def freeze_modules(self, names: list[str]) -> list[str]:
        """Freeze with the co-training guard (§6.5): ``vlm_loss_weight > 0``
        requires a trainable VLM — a freeze list that touches
        ``vlm_backbone`` is a config contradiction and fast-fails here,
        before the first training step."""
        frozen = super().freeze_modules(names)
        if self.vlm_loss_weight > 0:
            hit = [n for n in frozen if n == "vlm_backbone" or n.startswith("vlm_backbone.")]
            if hit:
                raise ValueError(
                    f"vlm_loss_weight={self.vlm_loss_weight} requires a trainable VLM, but the "
                    f"freeze list freezes {hit}. Remove the vlm_backbone entries from `freeze:` "
                    f"(or set vlm_loss_weight to 0 for head-only finetuning)."
                )
        return frozen

    def _expect_action_model_type(self, cfg, allowed: tuple, default: str) -> str:
        """Fail-fast when the yaml ``action_head.action_model_type`` conflicts
        with the architecture variant (e.g. ``variant=pi`` left with the OFT
        head type); returns the effective type."""
        head_cfg = self._cfg_get(cfg, "action_head", None)
        model_type = self._cfg_get(head_cfg, "action_model_type", None)
        if model_type is not None and str(model_type) not in allowed:
            raise ValueError(
                f"{type(self).__name__} requires action_head.action_model_type in "
                f"{list(allowed)}, got '{model_type}'. Update the yaml action_head block."
            )
        return str(model_type) if model_type is not None else default

    # --- Backbone composition ---

    @property
    def action_horizon(self) -> int:
        """Number of future action steps predicted per chunk (owned by the head)."""
        return self.action_backbone.action_horizon

    # --- Trainer bridge ---

    @torch.no_grad()
    def prepare_inputs(self, batch: ModelInputBatch) -> dict:
        """Trainer bridge (``openwam_trainer.compute_loss`` orchestration).

        Returns ``batch`` plus the ground-truth ``actions`` (satisfying the
        trainer's ``inputs.get("actions")`` guard).
        """
        return {"batch": batch, "actions": self._extract_actions(batch)}

    def compute_loss(
        self,
        *,
        batch=None,
        lambda_action: float = 1.0,
        lambda_video: float = 0.0,
        **_,  # trainer passes the WAM kwarg set (latents / flags / masks); unused here
    ) -> dict:
        """VLA training loss entry (final — the trainer's
        ``compute_loss(**prepare_inputs(batch), lambda_video=..., lambda_action=...)``
        call shape lands here for the whole family).

        §6.5 composition: ``total = lambda_action * action_loss`` plus the VLM
        co-training leg when ``vlm_loss_weight > 0`` — a single tensor, ONE
        backward. Returns the trainer loss-dict contract: ``{"loss",
        "loss_video", "loss_action"}`` (+ ``loss_vlm`` for logging when
        co-trained). There is no video stream in the VLA family —
        ``loss_video`` is always zero.
        """
        if batch is None:
            raise ValueError("VLA compute_loss requires the dataset batch (via prepare_inputs).")
        action_loss, vlm_loss = self._coforward(batch)
        total = lambda_action * action_loss
        if vlm_loss is not None:
            total = total + self.vlm_loss_weight * vlm_loss
        result = {
            "loss": total,
            "loss_video": torch.tensor(0.0, device=total.device),
            "loss_action": (lambda_action * action_loss).detach(),
            **({"loss_vlm": vlm_loss.detach()} if vlm_loss is not None else {}),
        }
        head_components = getattr(self.action_backbone, "last_loss_components", None)
        if head_components:
            for k, v in head_components.items():
                result[k] = v.detach() if isinstance(v, torch.Tensor) else v
        return result

    # --- Unified BaseArchitecture contract (spec_zh.md §6.1) ---

    def forward(self, batch=None, **_) -> SystemOutput:
        """Primary contract entry: ``ModelInputBatch -> SystemOutput``."""
        if batch is None:
            raise ValueError("VLA forward requires the dataset batch.")
        action_loss, vlm_loss = self._coforward(batch)
        total = action_loss if vlm_loss is None else action_loss + self.vlm_loss_weight * vlm_loss
        metrics = {"loss_action": float(action_loss.detach().item())}
        if vlm_loss is not None:
            metrics["loss_vlm"] = float(vlm_loss.detach().item())
        head_components = getattr(self.action_backbone, "last_loss_components", None)
        if head_components:
            for k, v in head_components.items():
                metrics[k] = float(v.detach().item()) if isinstance(v, torch.Tensor) else float(v)
        return SystemOutput(
            total_loss=total,
            action_loss=action_loss,
            vlm_loss=vlm_loss,
            metrics=metrics,
        )

    @torch.no_grad()
    def encode_scene_tokens(self, batch: ModelInputBatch, *, obs_image_size=None) -> ConnectorOutput:
        """Low-frequency scene encoding unit (spec §6.1): runs VLM + connector
        once per observation and returns ``ConnectorOutput``."""
        hidden, attention_mask, vlm_inputs = self._encode(
            batch,
            num_last_layers=self._num_last_layers(),
            obs_image_size=obs_image_size if obs_image_size is not None else self._cfg_get(self.cfg, "obs_image_size", None),
        )
        return self._condition(hidden, attention_mask, vlm_inputs, times=1)

    @torch.no_grad()
    def denoise_action_step(
        self,
        cond: ConnectorOutput,
        noisy_action: Tensor,
        timestep: Tensor,
        *,
        state: Optional[Tensor] = None,
    ) -> Tensor:
        """High-frequency single denoising step over cached ``ConnectorOutput``."""
        return self.action_backbone.denoise_step(
            self._head_conditioning(cond),
            noisy_action,
            timestep,
            state=state,
            encoder_attention_mask=cond.condition_mask.to(dtype=torch.bool),
        )

    @torch.no_grad()
    def predict_trajectory(self, batch: ModelInputBatch) -> Tensor:
        """End-to-end inference returning denormalized (or physical) trajectory tensor."""
        cond = self.encode_scene_tokens(batch)
        state = self._extract_state(batch)
        predict_kwargs: dict = {
            "state": state,
            "encoder_attention_mask": cond.condition_mask.to(dtype=torch.bool),
        }
        if getattr(self.action_backbone, "requires_kinematic_supervision", False) and batch.ego_current_state is not None:
            predict_kwargs["ego_current_state"] = batch.ego_current_state.to(device=self.device)
        pred = self.action_backbone.predict_action(
            self._head_conditioning(cond),
            **predict_kwargs,
        )
        if getattr(self.action_backbone, "outputs_physical_units", False):
            return pred
        if self.normalizer is not None:
            unnorm = self.normalizer.unnormalize(pred.detach().float().cpu().numpy())
            return torch.as_tensor(unnorm, device=pred.device, dtype=pred.dtype)
        return pred

    # --- Inference ---

    @torch.no_grad()
    def predict_action(self, batch) -> dict:
        """Inference entry: predict a normalized action chunk.

        Returns ``{"actions": np.ndarray (B, action_horizon, action_dim)}`` —
        real-scale actions when a normalizer is attached (same contract as the
        WAM families' ``generate``), normalized otherwise.
        """
        actions_t = self.predict_trajectory(batch)
        return {"actions": actions_t.detach().float().cpu().numpy()}

    # --- Shared plumbing (used by the final flows) ---

    def _extract_actions(self, batch: ModelInputBatch, horizon: Optional[int] = None) -> Tensor:
        raw = batch.gt_trajectory_norm
        if raw is None and getattr(self, "action_backbone", None) is not None:
            if getattr(self.action_backbone, "requires_kinematic_supervision", False):
                raw = batch.gt_future_trajectory
        if raw is None:
            raise ValueError("VLA training requires actions in every sample.")
        tensor = raw.to(device=self.device, dtype=self.dtype)
        if tensor.dim() == 2:
            tensor = tensor.unsqueeze(0)
        if horizon is not None:
            tensor = tensor[:, -horizon:, :]
        return tensor

    def _extract_state(self, batch: ModelInputBatch, times: int = 1) -> Optional[Tensor]:
        if batch.ego_state_tensor is None:
            return None
        state = batch.ego_state_tensor.to(device=self.device, dtype=self.dtype)
        if state.dim() == 2:
            state = state.unsqueeze(0)
        if times > 1:
            state = state.repeat(times, 1, 1)
        return state

    def _repeat_context(self, hidden: Union[Tensor, list], times: int) -> Union[Tensor, list]:
        """Repeat context features along the batch axis (``repeated_diffusion_steps``)."""
        if isinstance(hidden, list):
            return [h.repeat(times, 1, 1) for h in hidden]
        return hidden.repeat(times, 1, 1)

    def _prepare_prompts(self, batch: ModelInputBatch) -> Optional[list[str]]:
        if batch.input_ids is not None:
            return None
        instructions = list(batch.prompt or [])
        if batch.ego_state_tensor is not None and self._STATE_IN_INSTRUCTION:
            states_np = batch.ego_state_tensor.detach().cpu().numpy()
            instructions = add_discretized_state_to_instruction(
                instructions, [states_np[i] for i in range(states_np.shape[0])]
            )
        prompt_suffix = self._build_prompt_suffix()
        if prompt_suffix:
            instructions = [instruction + prompt_suffix for instruction in instructions]
        return instructions

    def _build_vlm_inputs(self, batch: ModelInputBatch, *, obs_image_size=None) -> dict:
        """Build VLM inputs via GPU pure-tensor path when available, falling back
        to the legacy PIL processor bridge for test stubs."""
        instructions = self._prepare_prompts(batch)
        if hasattr(self.vlm_backbone, "prepare_vlm_inputs_from_batch"):
            return self.vlm_backbone.prepare_vlm_inputs_from_batch(
                batch, prompts=instructions, obs_image_size=obs_image_size
            )
        # Stub VLM / legacy fallback
        if batch.input_ids is not None:
            vlm_inputs = {
                "input_ids": batch.input_ids,
                "attention_mask": (
                    batch.attention_mask
                    if batch.attention_mask is not None
                    else torch.ones_like(batch.input_ids, dtype=torch.long)
                ),
            }
            if batch.pixel_values is not None:
                vlm_inputs["pixel_values"] = batch.pixel_values
            if batch.image_grid_thw is not None:
                vlm_inputs["image_grid_thw"] = batch.image_grid_thw
            if batch.vlm_labels is not None:
                vlm_inputs["vlm_labels"] = batch.vlm_labels
            return vlm_inputs
        if batch.pixel_values_by_cam is not None:
            images = [
                [frame_tensor_to_pil(cam_t[i, -1]) for cam_t in batch.pixel_values_by_cam.values()]
                for i in range(len(instructions or []))
            ]
        elif batch.pixel_values is not None:
            images = [[frame_tensor_to_pil(batch.pixel_values[i, -1])] for i in range(batch.pixel_values.shape[0])]
        else:
            images = [[] for _ in (instructions or [])]
        if obs_image_size:
            images = _resize_images(images, obs_image_size)
        return self.vlm_backbone.prepare_vlm_inputs(prompts=instructions, images=images)

    def _build_extra_query_embeds(self, batch_size: int) -> Optional[Tensor]:
        """Optional learnable query embeddings ([B, Q, H]) appended right of the prompt."""
        return None

    def _infer_vlm_batch_size(self, vlm_inputs: dict, model_batch: ModelInputBatch) -> int:
        for key in ("input_ids", "attention_mask"):
            val = vlm_inputs.get(key)
            if isinstance(val, Tensor) and val.ndim >= 1:
                return int(val.shape[0])
        if model_batch.gt_trajectory_norm is not None:
            return int(model_batch.gt_trajectory_norm.shape[0])
        if model_batch.gt_future_trajectory is not None:
            return int(model_batch.gt_future_trajectory.shape[0])
        return 1

    def _prepare_inputs_with_queries(
        self, vlm_inputs: dict, query_embeds: Tensor
    ) -> tuple[dict[str, Tensor], Optional[Tensor]]:
        """Append learnable query embeddings ([B, Q, H]) to the right of VLM inputs."""
        batch = self.vlm_backbone.batch_vlm_inputs(vlm_inputs)
        model_inputs = self.vlm_backbone._move_inputs(batch)
        input_ids = model_inputs.get("input_ids")
        if input_ids is None:
            raise ValueError("trajectory query embeddings require input_ids in vlm_inputs.")
        bsz, q_len, _ = query_embeds.shape
        if input_ids.shape[0] != bsz:
            raise ValueError(
                f"query_embeds batch size ({bsz}) != input_ids batch size ({input_ids.shape[0]})"
            )

        embed_layer = self.vlm_backbone.vlm_model.get_input_embeddings()
        text_embeds = embed_layer(input_ids)
        q_embeds = query_embeds.to(device=text_embeds.device, dtype=text_embeds.dtype)
        model_inputs["inputs_embeds"] = torch.cat([text_embeds, q_embeds], dim=1)

        pad_id = self.vlm_backbone._pad_token_id()
        pad_ids = torch.full((bsz, q_len), pad_id, dtype=input_ids.dtype, device=input_ids.device)
        model_inputs["input_ids"] = torch.cat([input_ids, pad_ids], dim=1)

        attn_mask = model_inputs.get("attention_mask")
        if attn_mask is not None:
            ones = torch.ones((bsz, q_len), dtype=attn_mask.dtype, device=attn_mask.device)
            model_inputs["attention_mask"] = torch.cat([attn_mask, ones], dim=1)

        mm_types = model_inputs.get("mm_token_type_ids")
        if mm_types is not None:
            zeros = torch.zeros((bsz, q_len), dtype=mm_types.dtype, device=mm_types.device)
            model_inputs["mm_token_type_ids"] = torch.cat([mm_types, zeros], dim=1)

        return model_inputs, input_ids

    def _forward_vlm_with_queries(
        self,
        vlm_inputs: dict,
        *,
        num_last_layers: Optional[int],
        query_embeds: Tensor,
        with_loss: bool = False,
        labels: Optional[Tensor] = None,
    ) -> tuple:
        """Run the VLM with right-appended query embeddings entirely inside the VLA layer."""
        model_inputs, orig_input_ids = self._prepare_inputs_with_queries(vlm_inputs, query_embeds)
        vlm_model = self.vlm_backbone.vlm_model
        base_model = getattr(vlm_model, "model", None)
        backend = getattr(self.vlm_backbone, "_model_backend", None)
        common_kwargs = dict(
            past_key_values=None,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )

        logits = None
        if backend == "hf" and base_model is not None and hasattr(base_model, "compute_3d_position_ids"):
            # HF Qwen3VLModel rejects passing input_ids and inputs_embeds together.
            from openwam.model.vlm_backbone.multimodal_merge import MultimodalMerger

            inputs_embeds = model_inputs["inputs_embeds"]
            input_ids = model_inputs["input_ids"]
            attention_mask = model_inputs.get("attention_mask")
            visual_pos_masks = None
            deepstack_visual_embeds = None
            if model_inputs.get("pixel_values") is not None:
                vis_out = base_model.get_image_features(
                    model_inputs["pixel_values"],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                )
                image_embeds = vis_out.pooler_output
                if isinstance(image_embeds, (tuple, list)):
                    image_embeds = torch.cat(image_embeds, dim=0)
                merger = MultimodalMerger(image_token_id=vlm_model.config.image_token_id)
                flat_idx, visual_pos_masks = merger.compute_indices(input_ids)
                inputs_embeds = merger.merge(inputs_embeds, image_embeds, flat_indices=flat_idx)
                deepstack_visual_embeds = getattr(vis_out, "deepstack_features", None)

            position_ids = base_model.compute_3d_position_ids(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                image_grid_thw=model_inputs.get("image_grid_thw"),
                video_grid_thw=model_inputs.get("video_grid_thw"),
                mm_token_type_ids=model_inputs.get("mm_token_type_ids"),
            )
            outputs = base_model.language_model(
                input_ids=None,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                visual_pos_masks=visual_pos_masks,
                deepstack_visual_embeds=deepstack_visual_embeds,
                **common_kwargs,
            )
        elif base_model is not None and hasattr(base_model, "language_model"):
            outputs = base_model(**model_inputs, **common_kwargs)
        else:
            # Families whose vision encoder runs inside the outer CausalLM forward (e.g. Qwen2.5-VL).
            outputs = vlm_model(**model_inputs, **common_kwargs)
            logits = getattr(outputs, "logits", None)

        hidden_states = outputs.hidden_states
        hidden = list(hidden_states[-num_last_layers:]) if num_last_layers else hidden_states[-1]
        attention_mask = model_inputs.get("attention_mask")
        if not with_loss:
            return hidden, attention_mask

        if logits is None:
            logits = vlm_model.lm_head(outputs.last_hidden_state)
        eff_labels = labels if labels is not None else vlm_inputs.get("vlm_labels")
        if eff_labels is None:
            eff_labels = orig_input_ids.to(device=logits.device)
        else:
            eff_labels = eff_labels.to(device=logits.device)
        if eff_labels.shape[1] < logits.shape[1]:
            ignore_tail = torch.full(
                (eff_labels.shape[0], logits.shape[1] - eff_labels.shape[1]),
                -100,
                dtype=eff_labels.dtype,
                device=logits.device,
            )
            eff_labels = torch.cat([eff_labels, ignore_tail], dim=1)
        sum_ce, n_tokens = self.vlm_backbone._ce_sum_and_count(logits, eff_labels)
        return hidden, attention_mask, sum_ce, n_tokens

    def _encode(
        self,
        model_batch: ModelInputBatch,
        *,
        num_last_layers: Optional[int] = None,
        obs_image_size=None,
    ) -> tuple:
        """Build VLM inputs and run the VLM; returns (hidden, attention_mask, vlm_inputs)."""
        vlm_inputs = self._build_vlm_inputs(model_batch, obs_image_size=obs_image_size)
        extra_queries = self._build_extra_query_embeds(self._infer_vlm_batch_size(vlm_inputs, model_batch))
        if extra_queries is not None:
            hidden, attention_mask = self._forward_vlm_with_queries(
                vlm_inputs,
                num_last_layers=num_last_layers,
                query_embeds=extra_queries,
                with_loss=False,
            )
        else:
            hidden, attention_mask = self.vlm_backbone.forward_hidden_states(
                vlm_inputs, num_last_layers=num_last_layers
            )
        return hidden, attention_mask, vlm_inputs

    # --- Training flow (§6.5 single-backward composition) ---

    def _coforward(self, model_batch: ModelInputBatch) -> tuple:
        """One encode, both legs (§6.5 single-backward rule): the action leg
        through the connector/head, plus the optional language CE leg when
        ``vlm_loss_weight > 0``. Uses a single VLM forward pass when supported."""
        num_last_layers = self._num_last_layers()
        vlm_inputs = self._build_vlm_inputs(model_batch)
        extra_queries = self._build_extra_query_embeds(self._infer_vlm_batch_size(vlm_inputs, model_batch))

        vlm_loss = None
        if extra_queries is not None:
            if self.vlm_loss_weight > 0:
                hidden, attention_mask, sum_ce, n_tokens = self._forward_vlm_with_queries(
                    vlm_inputs,
                    num_last_layers=num_last_layers,
                    query_embeds=extra_queries,
                    with_loss=True,
                    labels=vlm_inputs.get("vlm_labels"),
                )
                vlm_loss = _global_token_mean(sum_ce, n_tokens)
            else:
                hidden, attention_mask = self._forward_vlm_with_queries(
                    vlm_inputs,
                    num_last_layers=num_last_layers,
                    query_embeds=extra_queries,
                    with_loss=False,
                )
        elif self.vlm_loss_weight > 0 and hasattr(self.vlm_backbone, "forward_hidden_states_and_loss"):
            hidden, attention_mask, sum_ce, n_tokens = self.vlm_backbone.forward_hidden_states_and_loss(
                vlm_inputs,
                num_last_layers=num_last_layers,
                labels=vlm_inputs.get("vlm_labels"),
            )
            vlm_loss = _global_token_mean(sum_ce, n_tokens)
        else:
            hidden, attention_mask = self.vlm_backbone.forward_hidden_states(
                vlm_inputs, num_last_layers=num_last_layers
            )
            if self.vlm_loss_weight > 0:
                if not hasattr(self.vlm_backbone, "compute_vlm_loss"):
                    raise TypeError(
                        f"vlm_loss_weight > 0 requires the VLM backbone to expose compute_vlm_loss; "
                        f"got {type(self.vlm_backbone).__name__}"
                    )
                sum_ce, n_tokens = self.vlm_backbone.compute_vlm_loss(
                    vlm_inputs, labels=vlm_inputs.get("vlm_labels")
                )
                vlm_loss = _global_token_mean(sum_ce, n_tokens)

        times = self._repeated_diffusion_steps
        actions = self._extract_actions(model_batch, self.action_horizon)
        state = self._extract_state(model_batch, times)
        sample_weights = model_batch.sample_weights
        if sample_weights is not None and bool((sample_weights == 1.0).all()):
            sample_weights = None
        if times > 1:
            actions = actions.repeat(times, 1, 1)
            hidden = self._repeat_context(hidden, times)
            if attention_mask is not None:
                attention_mask = attention_mask.repeat(times, 1).to(dtype=torch.bool)
            if sample_weights is not None:
                sample_weights = sample_weights.repeat(times)

        cond = self._condition(hidden, attention_mask, vlm_inputs, times)
        head_kwargs: dict = {
            "state": state,
            "encoder_attention_mask": cond.condition_mask.to(dtype=torch.bool),
        }
        if sample_weights is not None:
            head_kwargs["sample_weights"] = sample_weights
        if getattr(self.action_backbone, "requires_kinematic_supervision", False):
            for field_name in (
                "gt_future_trajectory",
                "gt_future_vxvy",
                "gt_future_alon",
                "gt_future_dyaw",
                "ego_current_state",
            ):
                val = getattr(model_batch, field_name, None)
                if val is not None:
                    val = val.to(device=self.device)
                    if times > 1:
                        val = val.repeat(times, *([1] * (val.ndim - 1)))
                head_kwargs[field_name] = val
            if model_batch.trajectory_mask is not None:
                mask = model_batch.trajectory_mask.to(device=self.device)
                if times > 1:
                    mask = mask.repeat(times, *([1] * (mask.ndim - 1)))
                head_kwargs["action_mask"] = mask
        action_loss = self.action_backbone.compute_loss(
            self._head_conditioning(cond),
            actions,
            **head_kwargs,
        )
        return action_loss, vlm_loss

    def _condition(self, hidden: Union[Tensor, list], attention_mask, vlm_inputs: dict, times: int):
        """Package the backbone run through the connector into ConnectorOutput."""
        from openwam.contracts.model_contract import BackboneOutput

        if self.connector is None:
            raise RuntimeError(
                f"{type(self).__name__} has no connector configured; set `connector` in the "
                f"model config (or provide a preset default via _default_connector)."
            )

        if isinstance(hidden, list):
            backbone_out = BackboneOutput(
                last_hidden_state=hidden[-1],
                context_mask=attention_mask.to(dtype=torch.bool) if attention_mask is not None
                else torch.ones(hidden[-1].shape[:2], dtype=torch.bool),
                hidden_states=hidden,
            )
        else:
            backbone_out = BackboneOutput(
                last_hidden_state=hidden,
                context_mask=attention_mask.to(dtype=torch.bool) if attention_mask is not None
                else torch.ones(hidden.shape[:2], dtype=torch.bool),
            )
        aux = {}
        if "input_ids" in (vlm_inputs or {}):
            aux["input_ids"] = vlm_inputs["input_ids"]
            if times > 1:
                aux["input_ids"] = aux["input_ids"].repeat(times, 1)
        return self.connector(backbone_out, **aux)

    # --- Per-architecture hooks ---

    def _build_prompt_suffix(self) -> str:
        """Prompt engineering appended to each instruction. Default: none."""
        return ""

    def _num_last_layers(self) -> Optional[int]:
        """How many last hidden layers condition the action head.
        ``None`` = last layer only (QwenOFT / QwenGR00T); QwenPI returns the
        layer-wise count."""
        return None
