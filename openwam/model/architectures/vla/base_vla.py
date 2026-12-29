"""BaseVLAArchitecture: explicit VLM-conditioned action-prediction pipeline.

Composes ``vlm_backbone`` + ``connector`` + ``action_backbone`` (a
:class:`VLAActionHead`) following the explicit multimodal flow of
``e2e_planner_v1``:

    _encode_vision
      -> _build_text_inputs
      -> _merge_multimodal_embeddings
      -> _append_query_embeds (optional variant hook, e.g. alondyaw)
      -> _run_llm_decoder
      -> _extract_action_condition (connector)
      -> _compute_action_loss / predict_action
      (+ optional _compute_language_loss for single-backward co-training)

Public entry points have no leading underscore (``prepare_inputs``,
``compute_loss``, ``forward``, ``encode_scene_tokens``, ``denoise_action_step``,
``predict_trajectory``, ``predict_action``, ``freeze_modules``). All internal
pipeline stages and subclass hooks start with ``_``.

``qwen2_5/``, ``qwen3_vl/``, and ``qwen3_5/`` stay completely free of VLA logic:
component access and 3D M-RoPE dispatch go through :class:`QwenMultimodalView`
(a plain non-``nn.Module`` wrapper, avoiding duplicate ``state_dict`` keys).
"""

from __future__ import annotations

import inspect
from dataclasses import asdict, is_dataclass
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from openwam.contracts.data_contract import ModelInputBatch
from openwam.contracts.model_contract import BackboneOutput, ConnectorOutput, SystemOutput
from openwam.model.architectures.base import BaseArchitecture
from openwam.model.architectures.vla.vlm_components import (
    LLMDecoderOutput,
    MultimodalState,
    QwenMultimodalView,
)
from openwam.model.vlm_backbone import build_vlm_backbone
from openwam.model.vlm_backbone.multimodal_merge import MultimodalMerger
from openwam.model.vlm_backbone.vision_types import VisionOutput, VisionSlotMeta
from openwam.utils.logger import get_logger

logger = get_logger(__name__)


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
    """Deep-merge per-architecture defaults with the user config; config wins."""
    base = asdict(defaults) if is_dataclass(defaults) else dict(defaults)
    if cfg is None:
        return base
    if not isinstance(cfg, dict):
        from omegaconf import OmegaConf

        cfg = OmegaConf.to_container(cfg, resolve=True)
    return _merge_dict(base, cfg)


def state2str_transform(state: "np.ndarray", num_bins: int = 256) -> str:
    """Quantise a normalized state vector in ``[-1, 1]`` into space-separated bin indices.

    Example:
        ``[-0.5, 0.1, 0.8] -> "95 133 203"`` (with ``num_bins=256``).
    """
    discretized_state = np.digitize(state, bins=np.linspace(-1, 1, num_bins + 1)[:-1]) - 1
    return " ".join(map(str, discretized_state))


def add_discretized_state_to_instruction(
    instructions: "list[str]", states: "list[np.ndarray]", num_bins: int = 256
) -> "list[str]":
    """Append discretised proprio state tokens to each instruction.

    Format: ``<original instruction> [STATE] <bin indices> [ACTION]``
    Uses the latest observation step (``state[-1]``, identical to ``state[0]``
    when ``T_hist == 1``) so the VLM attends to ego/robot state purely via text.
    """
    updated_instructions = []
    for instr, state in zip(instructions, states):
        state_str = state2str_transform(state[-1], num_bins=num_bins)
        updated_instructions.append(f"{instr} [STATE] {state_str} [ACTION]")
    return updated_instructions


def _global_token_mean(sum_ce: Tensor, n_tokens: Tensor) -> Tensor:
    """Global token-sum CE normalization across distributed ranks.

    All-reduces ``(sum_ce, n_tokens)`` across ranks when distributed before
    dividing, so every rank receives the same token-weighted scalar and long
    sequences on one rank do not dominate gradients.
    """
    total = torch.stack([sum_ce.float().reshape(()), n_tokens.float().reshape(())])
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(total)
    return total[0] / total[1].clamp(min=1.0)


class BaseVLAArchitecture(BaseArchitecture):
    """Base class for VLA architectures composing VLM + connector + action head.

    Methods are ordered bottom-up by dependency: leaf hooks & helpers first,
    composed internal stages next, and public entry points at the bottom.

    Subclasses supply preset defaults (``DEFAULTS``) and ``_``-prefixed wiring
    hooks (``_default_connector``, ``_init_action_head``,
    ``_use_state_in_instruction``, ``_build_prompt_suffix``,
    ``_append_query_embeds``, ``_required_llm_layers``,
    ``_unpack_head_conditioning``). All public entry points and internal
    multimodal execution stages are owned here.

    Args:
        cfg: Architecture config (OmegaConf DictConfig or dict) containing the
            flattened ``architecture:`` block plus the ``vlm_backbone:`` group.
    """

    DEFAULTS: dict = {}
    _use_state_in_instruction: bool = False

    # =========================================================================
    # 1. Leaf hooks & dependency-free internal helpers
    # =========================================================================

    def _default_connector(self) -> Optional[str]:
        """Registry name of the variant's default connector (``None`` = require YAML)."""
        return None

    def _build_prompt_suffix(self) -> str:
        """Prompt suffix appended to raw instructions (e.g. OFT action placeholders)."""
        return ""

    def _required_llm_layers(self) -> Optional[int]:
        """Number of trailing LLM hidden layers to return (``None`` = last layer only)."""
        return None

    def _unpack_head_conditioning(self, cond: ConnectorOutput):
        """Unpack ``ConnectorOutput`` into the tensor/list shape expected by ``action_backbone``."""
        raise NotImplementedError

    def _append_query_embeds(self, mm_state: MultimodalState) -> MultimodalState:
        """Step 4 (hook): optionally right-append learnable query embeddings. Default: no-op."""
        return mm_state

    def _concat_right_query_embeds(
        self, mm_state: MultimodalState, query_embeds: Tensor
    ) -> MultimodalState:
        """Right-append ``query_embeds`` (``[B, Q, H]``) onto ``mm_state``.

        Query slots are VALID tokens: attended by the decoder, never
        supervised, never routed as visual positions. The fill value per
        aligned field is load-bearing — check the consumers listed below
        before changing any of them:

        - ``input_ids`` <- ``query_token_id``: a semantic-free placeholder
          (embeddings bypass via ``inputs_embeds``); must not collide with
          vision special ids, which id-based consumers (Qwen
          ``get_rope_index``, ``derive_mm_token_type_ids``) route as visual
          positions.
        - ``attention_mask`` <- ``1``: query slots MUST be attended — the
          opposite of real padding's ``0``; a ``0`` here would hide them from
          the decoder entirely.
        - ``mm_token_type_ids`` <- ``0`` (text): locked by the Qwen mRoPE
          groupby value space {0 text, 1 image, 2 video}; ``0`` merges query
          slots with trailing text into one segment receiving sequential
          positions.
        - ``visual_pos_masks`` <- ``False``: never overwritten by deepstack
          visual injection.
        - ``orig_input_ids`` stays untouched: CE loss never supervises query
          slots.
        """
        bsz, q_len, _ = query_embeds.shape
        if mm_state.input_ids.shape[0] != bsz:
            raise ValueError(
                f"query_embeds batch size ({bsz}) != input_ids batch size ({mm_state.input_ids.shape[0]})"
            )
        q_embeds = query_embeds.to(device=mm_state.inputs_embeds.device, dtype=mm_state.inputs_embeds.dtype)
        inputs_embeds = torch.cat([mm_state.inputs_embeds, q_embeds], dim=1)

        query_id = self._vlm_view.query_token_id
        query_ids = torch.full(
            (bsz, q_len), query_id, dtype=mm_state.input_ids.dtype, device=mm_state.input_ids.device
        )
        input_ids = torch.cat([mm_state.input_ids, query_ids], dim=1)

        attention_mask = mm_state.attention_mask
        if attention_mask is not None:
            ones = torch.ones((bsz, q_len), dtype=attention_mask.dtype, device=attention_mask.device)
            attention_mask = torch.cat([attention_mask, ones], dim=1)

        mm_token_type_ids = mm_state.mm_token_type_ids
        if mm_token_type_ids is not None:
            zeros = torch.zeros((bsz, q_len), dtype=mm_token_type_ids.dtype, device=mm_token_type_ids.device)
            mm_token_type_ids = torch.cat([mm_token_type_ids, zeros], dim=1)

        visual_pos_masks = mm_state.visual_pos_masks
        if visual_pos_masks is not None:
            false_tail = torch.zeros((bsz, q_len), dtype=visual_pos_masks.dtype, device=visual_pos_masks.device)
            visual_pos_masks = torch.cat([visual_pos_masks, false_tail], dim=1)

        return MultimodalState(
            inputs_embeds=inputs_embeds,
            input_ids=input_ids,
            orig_input_ids=mm_state.orig_input_ids,
            attention_mask=attention_mask,
            mm_token_type_ids=mm_token_type_ids,
            image_grid_thw=mm_state.image_grid_thw,
            video_grid_thw=mm_state.video_grid_thw,
            visual_pos_masks=visual_pos_masks,
            deepstack_embeds=mm_state.deepstack_embeds,
        )

    def _expect_action_model_type(self, cfg, allowed: tuple, default: str) -> str:
        """Validate ``action_head.action_model_type`` against ``allowed``; return effective type."""
        head_cfg = self._cfg_get(cfg, "action_head", None)
        model_type = self._cfg_get(head_cfg, "action_model_type", None)
        if model_type is not None and str(model_type) not in allowed:
            raise ValueError(
                f"{type(self).__name__} requires action_head.action_model_type in "
                f"{list(allowed)}, got '{model_type}'. Update the yaml action_head block."
            )
        return str(model_type) if model_type is not None else default

    def _init_action_head(self, cfg):
        """Build the :class:`VLAActionHead` from ``cfg.action_head``.

        Subclasses override this to enforce variant/head compatibility and
        inject VLM-aligned dimensions (e.g. ``hidden_size``,
        ``cross_attention_dim``, ``num_layers``, ``input_channels``).
        """
        from openwam.model.action_backbone.vla_heads import build_vla_action_head

        head_cfg = self._cfg_get(cfg, "action_head", None)
        return build_vla_action_head(head_cfg)

    def _extract_actions(self, batch: ModelInputBatch, horizon: Optional[int] = None) -> Tensor:
        """Extract ``gt_trajectory_norm`` as ``(B, T, D)`` on ``(self.device, self.dtype)``.

        When ``horizon`` is provided, slices the last ``horizon`` steps
        (``tensor[:, -horizon:, :]``).
        """
        if batch.gt_trajectory_norm is None:
            raise ValueError("VLA training requires actions in every sample.")
        tensor = batch.gt_trajectory_norm.to(device=self.device, dtype=self.dtype)
        if tensor.dim() == 2:
            tensor = tensor.unsqueeze(0)
        if horizon is not None:
            tensor = tensor[:, -horizon:, :]
        return tensor

    def _extract_state(self, batch: ModelInputBatch, times: int = 1) -> Optional[Tensor]:
        """Extract optional ``ego_state_tensor`` as ``(B * times, T_hist, D_state)``."""
        if batch.ego_state_tensor is None:
            return None
        state = batch.ego_state_tensor.to(device=self.device, dtype=self.dtype)
        if state.dim() == 2:
            state = state.unsqueeze(0)
        if times > 1:
            state = state.repeat(times, 1, 1)
        return state

    def _repeat_context(self, hidden: Union[Tensor, list], times: int) -> Union[Tensor, list]:
        """Repeat context features along the batch axis for ``repeated_diffusion_steps``."""
        if isinstance(hidden, list):
            return [h.repeat(times, 1, 1) for h in hidden]
        return hidden.repeat(times, 1, 1)

    def _encode_vision(
        self, batch: ModelInputBatch, *, obs_image_size=None
    ) -> tuple[Optional[VisionOutput], Optional[Tensor], List[List[VisionSlotMeta]]]:
        """Step 1: pack (when needed) and encode multi-view images via ``_vision_encoder``.

        Args:
            batch: Collated :class:`ModelInputBatch`.
            obs_image_size: Optional ``(H, W)`` resize applied before patching.

        Returns:
            ``(vision_output, grid_thw, per_sample_slots)``. For text-only
            batches, returns ``(None, None, [[] for _ in range(B)])``.
        """
        if self._vision_encoder is None:
            if batch.pixel_values is not None or batch.pixel_values_by_cam is not None:
                raise RuntimeError(
                    f"{type(self).__name__}: VLM exposes no visual tower to encode vision inputs."
                )
            bsz = (
                int(batch.input_ids.shape[0])
                if batch.input_ids is not None
                else len(batch.prompt or [])
            )
            return None, None, [[] for _ in range(bsz)]
        return self._vision_encoder.forward(batch, obs_image_size=obs_image_size)

    def _merge_multimodal_embeddings(
        self,
        text_inputs: Dict[str, Tensor],
        vision_out: Optional[VisionOutput],
        *,
        grid_thw: Optional[Tensor] = None,
    ) -> MultimodalState:
        """Step 3: embed ``input_ids`` and scatter visual tokens into image placeholders.

        Keeps ``orig_input_ids`` unchanged so ``_compute_language_loss`` can
        mask any query tokens appended later in Step 4 with ``-100``.
        """
        input_ids = text_inputs["input_ids"]
        attention_mask = text_inputs.get("attention_mask")
        mm_token_type_ids = text_inputs.get("mm_token_type_ids")
        inputs_embeds = self._vlm_view.embed_tokens(input_ids)

        visual_pos_masks: Optional[Tensor] = None
        deepstack_embeds: Optional[List[Tensor]] = None
        if vision_out is not None:
            img_tok_id = self._vlm_view.image_token_id
            if img_tok_id is None:
                raise ValueError(
                    f"{type(self.vlm_backbone).__name__}: image_token_id is required to merge visual tokens."
                )
            merger = MultimodalMerger(image_token_id=img_tok_id)
            flat_indices, visual_pos_masks = merger.compute_indices(input_ids)
            inputs_embeds = merger.merge(inputs_embeds, vision_out.merged_tokens, flat_indices=flat_indices)
            deepstack_embeds = vision_out.deepstack_embeds

        return MultimodalState(
            inputs_embeds=inputs_embeds,
            input_ids=input_ids,
            orig_input_ids=input_ids,
            attention_mask=attention_mask,
            mm_token_type_ids=mm_token_type_ids,
            image_grid_thw=grid_thw,
            visual_pos_masks=visual_pos_masks,
            deepstack_embeds=deepstack_embeds,
        )

    def _run_llm_decoder(
        self,
        mm_state: MultimodalState,
        *,
        num_last_layers: Optional[int] = None,
    ) -> LLMDecoderOutput:
        """Step 5: run the pure LLM decoder with 3D M-RoPE position IDs."""
        position_ids = self._vlm_view.compute_position_ids(mm_state)
        lm_kwargs: dict = dict(
            input_ids=None,
            inputs_embeds=mm_state.inputs_embeds,
            attention_mask=mm_state.attention_mask,
            position_ids=position_ids,
            past_key_values=None,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )
        if mm_state.deepstack_embeds is not None:
            lm_kwargs["visual_pos_masks"] = mm_state.visual_pos_masks
            lm_kwargs["deepstack_visual_embeds"] = mm_state.deepstack_embeds

        outputs = self._vlm_view.language_model(**lm_kwargs)
        hidden_states = outputs.hidden_states
        selected = list(hidden_states[-num_last_layers:]) if num_last_layers else hidden_states[-1]
        last_hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else hidden_states[-1]
        return LLMDecoderOutput(
            last_hidden_state=last_hidden,
            selected_hidden=selected,
            attention_mask=mm_state.attention_mask,
        )

    def _compute_language_loss(
        self, last_hidden_state: Tensor, labels: Optional[Tensor], orig_input_ids: Tensor
    ) -> Tensor:
        """Optional VLM co-training CE loss (single forward, tail -100 padded for query tokens).

        Only positions whose shifted label is not ``-100`` are gathered before
        ``lm_head``, so the full-vocab projection never materializes ``B x L x V``
        logits for vision / padding / query positions (behavior is unchanged:
        ignored positions contributed neither loss nor gradient before).
        """
        lm_head = self._vlm_view.lm_head
        if lm_head is None:
            raise TypeError(f"{type(self.vlm_backbone).__name__} has no lm_head for VLM co-training loss.")
        seq_len = last_hidden_state.shape[1]
        eff_labels = orig_input_ids if labels is None else labels
        eff_labels = eff_labels.to(device=last_hidden_state.device)
        if eff_labels.shape[1] < seq_len:
            ignore_tail = torch.full(
                (eff_labels.shape[0], seq_len - eff_labels.shape[1]),
                -100,
                dtype=eff_labels.dtype,
                device=eff_labels.device,
            )
            eff_labels = torch.cat([eff_labels, ignore_tail], dim=1)
        shift_labels = eff_labels[:, 1:]
        loss_mask = shift_labels != -100
        n_tokens = loss_mask.sum()
        row_idx, col_idx = loss_mask.nonzero(as_tuple=True)
        # Flat index into the contiguous [B * L, H] view; col_idx <= L - 2, so the
        # never-supervised last position of each row is skipped naturally.
        flat_indices = row_idx * seq_len + col_idx
        selected_hidden = last_hidden_state.reshape(-1, last_hidden_state.shape[-1]).index_select(0, flat_indices)
        logits = lm_head(selected_hidden).float()
        sum_ce = F.cross_entropy(
            logits,
            shift_labels[row_idx, col_idx],
            reduction="sum",
        )
        return _global_token_mean(sum_ce, n_tokens)

    # =========================================================================
    # 2. Composed construction & internal pipeline stages
    # =========================================================================

    def _init_connector(self, cfg):
        """Build the conditioning connector (``cfg.connector`` overrides ``_default_connector()``).

        Automatically forwards ``num_layers`` (from ``vlm_backbone.num_vl_layers``)
        and ``action_horizon`` (from ``cfg.action_head.action_horizon``) when the
        connector's constructor accepts them and ``connector_kwargs`` omits them.
        """
        connector_name = self._cfg_get(cfg, "connector", None) or self._default_connector()
        if connector_name is None:
            return None
        connector_kwargs = dict(self._cfg_get(cfg, "connector_kwargs", None) or {})
        from openwam.model.architectures.connectors import build_connector
        from openwam.model.architectures.connectors.registry import CONNECTOR_REGISTRY

        params = inspect.signature(CONNECTOR_REGISTRY[connector_name]).parameters
        if "num_layers" in params and "num_layers" not in connector_kwargs:
            connector_kwargs["num_layers"] = self.vlm_backbone.num_vl_layers
        if "action_horizon" in params and "action_horizon" not in connector_kwargs:
            head_cfg = self._cfg_get(cfg, "action_head", None)
            connector_kwargs["action_horizon"] = self._cfg_get(head_cfg, "action_horizon", 8)
        return build_connector(connector_name, **connector_kwargs)

    def _init_vlm_backbone(self, cfg) -> None:
        """Build the VLM backbone, its non-registered multimodal view / vision encoder, and connector."""
        vlm_cfg = self._cfg_get(cfg, "vlm_backbone", None)
        if vlm_cfg is None:
            raise ValueError("VLA architectures require a `vlm_backbone` config group.")
        vlm_name = self._cfg_get(vlm_cfg, "name")
        vlm_kwargs = {k: v for k, v in vlm_cfg.items() if k != "name"}
        self.vlm_backbone = build_vlm_backbone(vlm_name, **vlm_kwargs)
        if getattr(self.vlm_backbone, "register_special_tokens", None) is not None:
            from openwam.model.utils.special_tokens import VOCAB_SIZE_MULTIPLE
            from openwam.utils.constant import VLM_SPECIAL_TOKENS
            self.vlm_backbone.register_special_tokens(
                VLM_SPECIAL_TOKENS,
                pad_to_multiple=VOCAB_SIZE_MULTIPLE,
            )
        self._vlm_view = QwenMultimodalView(self.vlm_backbone)
        self.connector = self._init_connector(cfg)

        # Plain Python reference (NOT nn.Module children) so state_dict() has zero duplicate keys.
        object.__setattr__(self, "_vision_encoder", self._vlm_view.build_vision_encoder())

    def __init__(self, cfg=None):
        if cfg is not None:
            cfg = deep_merge_defaults(self.DEFAULTS, cfg)
        super().__init__(cfg)
        if cfg is not None:
            self._init_vlm_backbone(cfg)
            self.action_backbone = self._init_action_head(cfg)
            self._repeated_diffusion_steps = int(self._cfg_get(cfg, "repeated_diffusion_steps", 1) or 1)
            self.vlm_loss_weight = float(self._cfg_get(cfg, "vlm_loss_weight", 0.0) or 0.0)

    def _prepare_prompts(self, batch: ModelInputBatch) -> List[str]:
        instructions = list(batch.prompt or [])
        if batch.ego_state_tensor is not None and self._use_state_in_instruction:
            states_np = batch.ego_state_tensor.detach().cpu().numpy()
            instructions = add_discretized_state_to_instruction(
                instructions, [states_np[i] for i in range(states_np.shape[0])]
            )
        prompt_suffix = self._build_prompt_suffix()
        if prompt_suffix:
            instructions = [instruction + prompt_suffix for instruction in instructions]
        return instructions

    def _build_text_inputs(
        self,
        batch: ModelInputBatch,
        per_sample_slots: List[List[VisionSlotMeta]],
        *,
        grid_thw: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Step 2: pass through pre-tokenized ``input_ids`` or render & tokenize prompts."""
        device = self._vlm_view.device
        img_tok_id = self._vlm_view.image_token_id
        if batch.input_ids is not None:
            input_ids = batch.input_ids.to(device=device)
            attention_mask = (
                batch.attention_mask.to(device=device)
                if batch.attention_mask is not None
                else torch.ones_like(input_ids, dtype=torch.long)
            )
            out: Dict[str, Tensor] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if grid_thw is not None and img_tok_id is not None:
                out["mm_token_type_ids"] = (input_ids == img_tok_id).to(torch.int32)
            return out

        instructions = self._prepare_prompts(batch)
        return self._vlm_view.tokenize_text_inputs(instructions, per_sample_slots)

    def _extract_llm_outputs(
        self,
        batch: ModelInputBatch,
        *,
        num_last_layers: Optional[int] = None,
        obs_image_size=None,
    ) -> tuple[LLMDecoderOutput, MultimodalState]:
        """Single shared multimodal execution path for both training and inference."""
        vision_out, grid_thw, per_sample_slots = self._encode_vision(batch, obs_image_size=obs_image_size)
        text_inputs = self._build_text_inputs(batch, per_sample_slots, grid_thw=grid_thw)
        mm_state = self._merge_multimodal_embeddings(text_inputs, vision_out, grid_thw=grid_thw)
        mm_state = self._append_query_embeds(mm_state)
        llm_out = self._run_llm_decoder(mm_state, num_last_layers=num_last_layers)
        return llm_out, mm_state

    def _extract_action_condition(
        self, llm_out: LLMDecoderOutput, mm_state: MultimodalState, *, times: int
    ) -> ConnectorOutput:
        """Step 6: package LLM hidden states through ``self.connector``."""
        if self.connector is None:
            raise RuntimeError(
                f"{type(self).__name__} has no connector configured; set `connector` in the "
                f"model config (or provide a preset default via _default_connector)."
            )
        hidden = llm_out.selected_hidden
        attention_mask = llm_out.attention_mask
        if times > 1:
            hidden = self._repeat_context(hidden, times)
            if attention_mask is not None:
                attention_mask = attention_mask.repeat(times, 1).to(dtype=torch.bool)

        if isinstance(hidden, list):
            backbone_out = BackboneOutput(
                last_hidden_state=hidden[-1],
                context_mask=(
                    attention_mask.to(dtype=torch.bool)
                    if attention_mask is not None
                    else torch.ones(hidden[-1].shape[:2], dtype=torch.bool, device=hidden[-1].device)
                ),
                hidden_states=hidden,
            )
        else:
            backbone_out = BackboneOutput(
                last_hidden_state=hidden,
                context_mask=(
                    attention_mask.to(dtype=torch.bool)
                    if attention_mask is not None
                    else torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
                ),
            )
        aux: dict = {
            "input_ids": mm_state.input_ids.repeat(times, 1) if times > 1 else mm_state.input_ids,
            # Pre-append ids so trailing-token connectors can verify query appending.
            "orig_input_ids": mm_state.orig_input_ids.repeat(times, 1) if times > 1 else mm_state.orig_input_ids,
        }
        return self.connector(backbone_out, **aux)

    def _compute_action_loss(
        self, cond: ConnectorOutput, batch: ModelInputBatch, *, times: int
    ) -> Tensor:
        """Compute action-head loss with optional repeated diffusion steps & kinematic targets."""
        actions = self._extract_actions(batch, self.action_horizon)
        state = self._extract_state(batch, times)
        sample_weights = batch.sample_weights
        if sample_weights is not None and bool((sample_weights == 1.0).all()):
            sample_weights = None
        if times > 1:
            actions = actions.repeat(times, 1, 1)
            if sample_weights is not None:
                sample_weights = sample_weights.repeat(times)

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
                val = getattr(batch, field_name, None)
                if val is not None:
                    val = val.to(device=self.device)
                    if times > 1:
                        val = val.repeat(times, *([1] * (val.ndim - 1)))
                head_kwargs[field_name] = val
            if batch.trajectory_mask is not None:
                mask = batch.trajectory_mask.to(device=self.device)
                if times > 1:
                    mask = mask.repeat(times, *([1] * (mask.ndim - 1)))
                head_kwargs["action_mask"] = mask
        return self.action_backbone.compute_loss(
            self._unpack_head_conditioning(cond),
            actions,
            **head_kwargs,
        )

    def _compute_losses(self, batch: ModelInputBatch) -> tuple[Tensor, Optional[Tensor]]:
        """Single-backward training composition: action loss + optional language CE loss."""
        llm_out, mm_state = self._extract_llm_outputs(batch, num_last_layers=self._required_llm_layers())
        vlm_loss = (
            self._compute_language_loss(llm_out.last_hidden_state, batch.vlm_labels, mm_state.orig_input_ids)
            if self.vlm_loss_weight > 0
            else None
        )
        times = self._repeated_diffusion_steps
        cond = self._extract_action_condition(llm_out, mm_state, times=times)
        action_loss = self._compute_action_loss(cond, batch, times=times)
        return action_loss, vlm_loss

    # =========================================================================
    # 3. Public trainer / architecture / inference entry points
    # =========================================================================

    @property
    def action_horizon(self) -> int:
        return self.action_backbone.action_horizon

    def freeze_modules(self, names: list[str]) -> list[str]:
        """Freeze with co-training guard: ``vlm_loss_weight > 0`` requires a trainable VLM."""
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

    def wrap_frozen_in_no_grad(self, names: Optional[list[str]] = None) -> list[str]:
        """Guard against explicit ``no_grad`` on VLM when ``vlm_loss_weight > 0``."""
        if self.vlm_loss_weight > 0 and names is not None:
            hit = [n for n in names if n == "vlm_backbone" or n.startswith("vlm_backbone.")]
            if hit:
                raise ValueError(
                    f"vlm_loss_weight={self.vlm_loss_weight} requires a trainable VLM, but "
                    f"`no_grad` includes {hit}."
                )
        return super().wrap_frozen_in_no_grad(names)

    @torch.no_grad()
    def prepare_inputs(self, batch: ModelInputBatch) -> dict:
        """Trainer bridge returning ``batch`` plus ground-truth ``actions``."""
        return {"batch": batch, "actions": self._extract_actions(batch)}

    def compute_loss(
        self,
        *,
        batch=None,
        lambda_action: float = 1.0,
        lambda_video: float = 0.0,
        **_,
    ) -> dict:
        """Trainer loss entry: ``total = lambda_action * action_loss [+ vlm_loss_weight * vlm_loss]``.

        Returns ``{"loss", "loss_video", "loss_action"}`` (plus ``"loss_vlm"``
        when ``vlm_loss_weight > 0``). There is no video stream in VLA models,
        so ``loss_video`` is always zero.
        """
        if batch is None:
            raise ValueError("VLA compute_loss requires the dataset batch (via prepare_inputs).")
        action_loss, vlm_loss = self._compute_losses(batch)
        total = lambda_action * action_loss
        if vlm_loss is not None:
            total = total + self.vlm_loss_weight * vlm_loss
        return {
            "loss": total,
            "loss_video": torch.tensor(0.0, device=total.device),
            "loss_action": (lambda_action * action_loss).detach(),
            **({"loss_vlm": vlm_loss.detach()} if vlm_loss is not None else {}),
        }

    def forward(self, batch=None, **_) -> SystemOutput:
        """Primary contract entry: ``ModelInputBatch -> SystemOutput``."""
        if batch is None:
            raise ValueError("VLA forward requires the dataset batch.")
        action_loss, vlm_loss = self._compute_losses(batch)
        total = action_loss if vlm_loss is None else action_loss + self.vlm_loss_weight * vlm_loss
        metrics = {"loss_action": float(action_loss.detach().item())}
        if vlm_loss is not None:
            metrics["loss_vlm"] = float(vlm_loss.detach().item())
        return SystemOutput(
            total_loss=total,
            action_loss=action_loss,
            vlm_loss=vlm_loss,
            metrics=metrics,
        )

    @torch.no_grad()
    def encode_scene_tokens(self, batch: ModelInputBatch, *, obs_image_size=None) -> ConnectorOutput:
        """Low-frequency scene encoding unit returning ``ConnectorOutput``."""
        eff_size = (
            obs_image_size if obs_image_size is not None else self._cfg_get(self.cfg, "obs_image_size", None)
        )
        llm_out, mm_state = self._extract_llm_outputs(
            batch,
            num_last_layers=self._required_llm_layers(),
            obs_image_size=eff_size,
        )
        return self._extract_action_condition(llm_out, mm_state, times=1)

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
            self._unpack_head_conditioning(cond),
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
        if (
            getattr(self.action_backbone, "requires_kinematic_supervision", False)
            and batch.ego_current_state is not None
        ):
            predict_kwargs["ego_current_state"] = batch.ego_current_state.to(device=self.device)
        pred = self.action_backbone.predict_action(
            self._unpack_head_conditioning(cond),
            **predict_kwargs,
        )
        if getattr(self.action_backbone, "outputs_physical_units", False):
            return pred
        if self.normalizer is not None:
            unnorm = self.normalizer.unnormalize(pred.detach().float().cpu().numpy())
            return torch.as_tensor(unnorm, device=pred.device, dtype=pred.dtype)
        return pred

    @torch.no_grad()
    def predict_action(self, batch: ModelInputBatch) -> dict:
        """Inference entry returning ``{"actions": np.ndarray}`` of shape ``(B, action_horizon, action_dim)``.

        Returns real-scale actions when a normalizer is attached or when the
        action head sets ``outputs_physical_units=True``; normalized otherwise.
        """
        actions_t = self.predict_trajectory(batch)
        return {"actions": actions_t.detach().float().cpu().numpy()}
