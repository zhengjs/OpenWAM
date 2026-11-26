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

from openwam.contracts.data_contract import ModelInputBatch, PipelineContext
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
        state_str = state2str_transform(state[0], num_bins=num_bins)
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
        return default

    # --- Backbone composition ---

    @property
    def action_horizon(self) -> int:
        """Number of future action steps predicted per chunk (owned by the head)."""
        return self.action_backbone.action_horizon

    # --- Trainer bridge ---

    @torch.no_grad()
    def prepare_inputs(self, batch) -> dict:
        """Trainer bridge (``openwam_trainer.compute_loss`` orchestration).

        Normalizes the batch to :class:`PipelineContext` and returns it under
        ``batch`` plus the stacked ground-truth ``actions`` (satisfying the
        trainer's ``inputs.get("actions")`` guard); ``compute_loss`` re-derives
        the targets from the contexts.
        """
        ctxs = self._ingest(batch)
        return {"batch": ctxs, "actions": self._stack_actions(ctxs)}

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
        ctxs = self._ingest(batch)
        action_loss, vlm_loss = self._coforward(ctxs)
        total = lambda_action * action_loss
        if vlm_loss is not None:
            total = total + self.vlm_loss_weight * vlm_loss
        return {
            "loss": total,
            "loss_video": torch.tensor(0.0, device=total.device),
            "loss_action": (lambda_action * action_loss).detach(),
            **({"loss_vlm": vlm_loss.detach()} if vlm_loss is not None else {}),
        }

    # --- starVLA-compatible standalone forward ---

    def forward(self, batch=None, **_) -> dict:
        """Training forward (satisfies the :class:`BaseArchitecture` ABC):
        batch -> ``{"action_loss": Tensor}``."""
        if batch is None:
            raise ValueError("VLA forward requires the dataset batch.")
        return {"action_loss": self._coforward(self._ingest(batch))[0]}

    # --- Inference ---

    @torch.no_grad()
    def predict_action(self, batch) -> dict:
        """Inference entry: predict a normalized action chunk.

        Returns ``{"actions": np.ndarray (B, action_horizon, action_dim)}`` —
        real-scale actions when a normalizer is attached (same contract as the
        WAM families' ``generate``), normalized otherwise.
        """
        ctxs = self._ingest(batch)
        hidden, attention_mask, vlm_inputs = self._encode(
            ctxs,
            num_last_layers=self._num_last_layers(),
            obs_image_size=self._cfg_get(self.cfg, "obs_image_size", None),
        )
        state = self._stack_state(ctxs)
        cond = self._condition(hidden, attention_mask, vlm_inputs, times=1)
        pred = self.action_backbone.predict_action(
            self._head_conditioning(cond),
            state=state,
            encoder_attention_mask=cond.condition_mask.to(dtype=torch.bool),
        )
        actions = pred.detach().float().cpu().numpy()
        if self.normalizer is not None:
            actions = self.normalizer.unnormalize(actions)
        return {"actions": actions}

    # --- Ingestion (data-model contract) ---

    def _ingest(self, batch) -> list[PipelineContext]:
        """Normalize the trainer batch to ``list[PipelineContext]`` — the
        framework data-model contract. Accepts the collated ``ModelInputBatch``
        or an already-ingested context list (the ``prepare_inputs`` ->
        ``compute_loss`` round-trip). Raw-dict adaptation lives entirely in
        the data layer (``collate_training_batch``) — dicts are rejected here.

        Contexts carrying worker-side tokenized ``input_ids`` are not
        consumable yet (model-side PIL bridge this round) and fail fast;
        support lands with the data-chain phase (worker-side qwen_vl_patch
        pixels + tokenized prompts).
        """
        if isinstance(batch, ModelInputBatch):
            ctxs = self._unbatch(batch)
        elif isinstance(batch, PipelineContext):
            ctxs = [batch]
        elif isinstance(batch, list) and all(isinstance(element, PipelineContext) for element in batch):
            ctxs = batch
        else:
            raise TypeError(
                f"VLA entries consume the contract batch (ModelInputBatch, via "
                f"collate_training_batch); got {type(batch).__name__}."
            )
        if any(ctx.input_ids is not None for ctx in ctxs):
            raise NotImplementedError(
                "PipelineContext with worker-side tokenized input_ids is not supported yet; "
                "VLA consumes raw prompts until the data-chain phase lands."
            )
        return ctxs

    def _unbatch(self, batch: ModelInputBatch) -> list[PipelineContext]:
        """Split a collated contract batch into per-sample contexts (row views).

        The VLA flows are per-sample-list based; slicing a stacked tensor
        yields identical values, so the pinned losses are unaffected. Packed
        qwen_vl_patch layouts are not consumable yet (wam_canvas only until
        the data-chain phase lands).
        """
        if batch.image_grid_thw is not None:
            raise NotImplementedError(
                "ModelInputBatch with packed qwen_vl_patch pixels is not supported yet; "
                "VLA consumes wam_canvas layouts until the data-chain phase lands."
            )
        contexts = []
        for i in range(batch.gt_trajectory_norm.shape[0]):
            contexts.append(
                PipelineContext(
                    sample_id="",
                    source_name="contract_batch",
                    pixel_values=batch.pixel_values[i] if batch.pixel_values is not None else None,
                    video_mask=batch.video_mask[i] if batch.video_mask is not None else None,
                    prompt=batch.prompt[i] if batch.prompt is not None else None,
                    input_ids=batch.input_ids[i] if batch.input_ids is not None else None,
                    attention_mask=batch.attention_mask[i] if batch.attention_mask is not None else None,
                    vlm_labels=batch.vlm_labels[i] if batch.vlm_labels is not None else None,
                    ego_state_tensor=batch.ego_state_tensor[i] if batch.ego_state_tensor is not None else None,
                    ego_state_mask=batch.ego_state_mask[i] if batch.ego_state_mask is not None else None,
                    gt_trajectory_norm=(
                        batch.gt_trajectory_norm[i] if batch.gt_trajectory_norm is not None else None
                    ),
                    trajectory_mask=batch.trajectory_mask[i] if batch.trajectory_mask is not None else None,
                )
            )
        return contexts

    # --- Shared plumbing (used by the final flows) ---

    def _stack_actions(self, ctxs: list[PipelineContext], horizon: Optional[int] = None) -> Tensor:
        """Stack per-context actions -> (B, T, action_dim) tensor, taking the
        last ``horizon`` segment (the dataloader may emit longer windows)."""
        actions = [ctx.gt_trajectory_norm for ctx in ctxs]
        if any(a is None for a in actions):
            raise ValueError("VLA training requires actions in every sample.")
        tensor = torch.as_tensor(np.array(actions), device=self.device, dtype=self.dtype)
        if tensor.dim() == 2:
            tensor = tensor.unsqueeze(0)
        if horizon is not None:
            tensor = tensor[:, -horizon:, :]
        return tensor

    def _stack_state(self, ctxs: list[PipelineContext], times: int = 1) -> Optional[Tensor]:
        """Stack per-context proprio states -> (B, 1, state_dim) tensor (or None)."""
        states = [ctx.ego_state_tensor for ctx in ctxs]
        if any(s is None for s in states):
            if any(s is not None for s in states):
                raise ValueError("Mixed state presence in batch: all samples must be consistent.")
            return None
        state = torch.as_tensor(np.array(states), device=self.device, dtype=self.dtype)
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

    def _encode(
        self, ctxs: list[PipelineContext], *, num_last_layers: Optional[int] = None, obs_image_size=None
    ) -> tuple:
        """Build VLM inputs and run the VLM; returns (hidden, attention_mask, vlm_inputs).

        Images come from the contexts' latest frame (single-observation VLA
        semantics), bridged to PIL model-side (``_frame_to_pil``); optionally
        resized to ``obs_image_size`` (predict path only). ``hidden`` is the
        last layer (B, L, H) or the last ``num_last_layers`` layers as a list.
        Optionally prepends the discretised proprio state to the instruction
        (``_STATE_IN_INSTRUCTION``, π₀.5 style) and the per-architecture
        prompt suffix.
        """
        images = [[frame_tensor_to_pil(ctx.pixel_values[:, -1])] for ctx in ctxs]
        if obs_image_size:
            images = _resize_images(images, obs_image_size)
        instructions = [ctx.prompt for ctx in ctxs]
        state = [ctx.ego_state_tensor for ctx in ctxs] if ctxs[0].ego_state_tensor is not None else None
        if state is not None and self._STATE_IN_INSTRUCTION:
            instructions = add_discretized_state_to_instruction(instructions, state)
        prompt_suffix = self._build_prompt_suffix()
        if prompt_suffix:
            instructions = [instruction + prompt_suffix for instruction in instructions]

        vlm_inputs = self.vlm_backbone.prepare_vlm_inputs(prompts=instructions, images=images)
        hidden, attention_mask = self.vlm_backbone.forward_hidden_states(
            vlm_inputs, num_last_layers=num_last_layers
        )
        return hidden, attention_mask, vlm_inputs

    # --- Training flow (§6.5 single-backward composition) ---

    def _coforward(self, ctxs: list[PipelineContext]) -> tuple:
        """One encode, both legs (§6.5 single-backward rule): the action leg
        through the connector/head, plus the optional language CE leg when
        ``vlm_loss_weight > 0``. With the weight at 0 the VLM leg is skipped
        entirely — RNG consumption is identical to the single-leg path
        (pinned by the loss-reproduction test)."""
        hidden, attention_mask, vlm_inputs = self._encode(ctxs, num_last_layers=self._num_last_layers())
        times = self._repeated_diffusion_steps
        actions = self._stack_actions(ctxs, self.action_horizon)
        state = self._stack_state(ctxs, times)
        if times > 1:
            actions = actions.repeat(times, 1, 1)
            hidden = self._repeat_context(hidden, times)
            if attention_mask is not None:
                attention_mask = attention_mask.repeat(times, 1).to(dtype=torch.bool)

        cond = self._condition(hidden, attention_mask, vlm_inputs, times)
        action_loss = self.action_backbone.compute_loss(
            self._head_conditioning(cond),
            actions,
            state=state,
            encoder_attention_mask=cond.condition_mask.to(dtype=torch.bool),
        )

        vlm_loss = None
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
