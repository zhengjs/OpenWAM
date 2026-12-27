"""VLASystemArchitecture: config-driven VLA preset composition.

Composes ``vlm_backbone`` + ``connector`` + ``action_head`` via a single
registered class. All multimodal execution stages live in
:class:`BaseVLAArchitecture`; this subclass only supplies preset defaults
and the variant-specific ``_``-prefixed wiring hooks.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from openwam.model.action_backbone.vla_heads import build_vla_action_head
from openwam.model.architectures.connectors.last_hidden_trailing_tokens import (
    LastHiddenTrailingTokensConnector,
)
from openwam.model.architectures.registry import register_architecture
from openwam.model.architectures.vla.base_vla import BaseVLAArchitecture, deep_merge_defaults
from openwam.model.architectures.vla.vlm_components import MultimodalState


class _VariantPreset:
    """Per-variant wiring metadata (defaults + connector/head pairing).

    Args:
        defaults: Nested default config deep-merged under user YAML.
        connector: Default connector registry name.
        connector_kwargs_key_map: Optional mapping from connector kwarg names
            to VLM attribute names.
        head_type: Default ``action_model_type`` for this variant.
        head_type_allowed: Tuple of compatible ``action_model_type`` values.
        head_dim_overrides: Mapping ``head_kwarg -> vlm_backbone_attr`` injected
            at build time (e.g. ``{"cross_attention_dim": "hidden_size"}``).
        state_in_instruction: If True, serialize proprio state into the prompt
            text and append OFT action placeholder tokens.
    """

    def __init__(
        self,
        *,
        defaults: dict,
        connector: str,
        connector_kwargs_key_map: Optional[dict] = None,
        head_type: str,
        head_type_allowed: tuple,
        head_dim_overrides: dict,
        state_in_instruction: bool,
    ):
        self.defaults = defaults
        self.connector = connector
        self.connector_kwargs_key_map = connector_kwargs_key_map or {}
        self.head_type = head_type
        self.head_type_allowed = head_type_allowed
        self.head_dim_overrides = head_dim_overrides
        self.state_in_instruction = state_in_instruction


_VARIANTS: dict = {
    "oftp": _VariantPreset(
        defaults={
            "action_head": {
                "action_model_type": "MLP",
                "action_dim": 7,
                "action_hidden_dim": 2560,
                "action_horizon": 8,
            },
            "repeated_diffusion_steps": 1,
        },
        connector="last_hidden_tokens",
        head_type="MLP",
        head_type_allowed=("MLP",),
        head_dim_overrides={"action_hidden_dim": "hidden_size"},
        state_in_instruction=True,
    ),
    "pi": _VariantPreset(
        defaults={
            "action_head": {
                "action_model_type": "LayerwiseFM",
                "action_dim": 7,
                "state_dim": 7,
                "action_horizon": 16,
                "num_inference_timesteps": 4,
                "num_target_vision_tokens": 32,
                "add_pos_embed": True,
                "max_seq_len": 1024,
                "noise_beta_alpha": 1.5,
                "noise_beta_beta": 1.0,
                "noise_s": 0.999,
                "num_timestep_buckets": 1000,
                "diffusion_model_cfg": {
                    "dropout": 0.2,
                    "final_dropout": True,
                    "interleave_self_attention": True,
                    "norm_type": "ada_norm",
                    "positional_embeddings": None,
                    "attention_head_dim": 64,
                },
            },
            "repeated_diffusion_steps": 2,
        },
        connector="layerwise_hidden",
        connector_kwargs_key_map={"num_layers": "num_vl_layers"},
        head_type="LayerwiseFM",
        head_type_allowed=("LayerwiseFM",),
        head_dim_overrides={"hidden_size": "hidden_size", "num_layers": "num_vl_layers"},
        state_in_instruction=False,
    ),
    "groot": _VariantPreset(
        defaults={
            "action_head": {
                "action_model_type": "DiT-B",
                "action_dim": 7,
                "state_dim": 7,
                "action_horizon": 8,
                "hidden_size": 1024,
                "num_inference_timesteps": 4,
                "num_target_vision_tokens": 32,
                "add_pos_embed": True,
                "max_seq_len": 1024,
                "noise_beta_alpha": 1.5,
                "noise_beta_beta": 1.0,
                "noise_s": 0.999,
                "num_timestep_buckets": 1000,
                "diffusion_model_cfg": {
                    "dropout": 0.2,
                    "final_dropout": True,
                    "interleave_self_attention": True,
                    "norm_type": "ada_norm",
                    "num_layers": 16,
                    "output_dim": 1024,
                    "positional_embeddings": None,
                },
            },
            "repeated_diffusion_steps": 8,
        },
        connector="last_hidden_cross_attn",
        head_type="DiT-B",
        head_type_allowed=("DiT-B", "DiT-L"),
        head_dim_overrides={"cross_attention_dim": "hidden_size"},
        state_in_instruction=False,
    ),
    "alondyaw": _VariantPreset(
        defaults={
            "action_head": {
                "action_model_type": "AlonDyawLightning",
                "action_dim": 3,
                "action_horizon": 60,
                "trajectory_frequency": 10.0,
                "use_trapezoidal_dyaw": True,
                "dyaw_output_scale": 0.1,
                "num_heads": 8,
                "num_decoder_layer": 5,
                "dropout": 0.1,
                "smooth_l1_beta": 0.1,
                "loss_weight_traj": 1.5,
                "loss_weight_vxvy": 0.2,
                "loss_weight_alon": 1.0,
                "loss_weight_dyaw": 20.0,
                "traj_decay_start_step": 6,
                "traj_decay_gamma": 0.976,
            },
            "repeated_diffusion_steps": 1,
        },
        connector="last_hidden_trailing_tokens",
        head_type="AlonDyawLightning",
        head_type_allowed=("AlonDyawLightning", "AlonDyawMLP"),
        head_dim_overrides={"input_channels": "hidden_size"},
        state_in_instruction=False,
    ),
}


@register_architecture(
    "VLASystemArchitecture",
    status="supported",
    note="VLA System: config-driven vlm_backbone + connector + action_head composition (§6.3).",
)
class VLASystemArchitecture(BaseVLAArchitecture):
    """Config-driven VLA architecture supporting ``oftp``, ``pi``, ``groot``, and ``alondyaw``.

    Two composition knobs:
    - ``variant``: preset selector configuring defaults, state routing, and
      connector/head pairing (``oftp`` | ``pi`` | ``groot`` | ``alondyaw``).
    - ``connector`` (optional): registry name overriding the preset's
      connector, with ``connector_kwargs`` forwarded to its constructor.
    """

    def __init__(self, cfg=None):
        self._preset = None
        if cfg is not None:
            variant = self._cfg_get(cfg, "variant", "oftp")
            if variant not in _VARIANTS:
                raise ValueError(
                    f"VLASystem variant must be one of {sorted(_VARIANTS)}, got '{variant}'"
                )
            self._preset = _VARIANTS[variant]
            cfg = deep_merge_defaults(self._preset.defaults, cfg)
        super().__init__(cfg)
        if cfg is None:
            return

        # OFT: resolve action-token placeholder id from the VLM processor.
        if hasattr(self.connector, "action_token_id"):
            processor = getattr(self.vlm_backbone, "processor", None)
            tok = getattr(processor, "tokenizer", None)
            if tok is not None:
                self.connector.action_token_id = tok.convert_tokens_to_ids("🔍")

        # AlonDyaw: learnable trajectory query tokens appended right of the prompt.
        # Gate on the connector TYPE: the registry stores keys in a dict and never
        # sets a ``name`` attribute on connector instances.
        self.trajectory_embed: Optional[nn.Parameter] = None
        if isinstance(self.connector, LastHiddenTrailingTokensConnector):
            self.trajectory_embed = nn.Parameter(
                torch.empty(1, self.action_backbone.action_horizon, self.vlm_backbone.hidden_size)
            )
            nn.init.trunc_normal_(self.trajectory_embed, std=0.02, a=-0.02, b=0.02)

    # --- Preset / wiring hooks ---

    def _default_connector(self) -> str:
        return self._preset.connector

    def _init_action_head(self, cfg):
        model_type = self._expect_action_model_type(cfg, self._preset.head_type_allowed, self._preset.head_type)
        head_cfg = self._cfg_get(cfg, "action_head", None)
        overrides = {
            target: getattr(self.vlm_backbone, source)
            for target, source in self._preset.head_dim_overrides.items()
        }
        return build_vla_action_head(head_cfg, action_model_type=model_type, **overrides)

    @property
    def _use_state_in_instruction(self) -> bool:
        return self._preset.state_in_instruction

    def _build_prompt_suffix(self) -> str:
        if not self._preset.state_in_instruction:
            return ""
        horizon = self.action_backbone.action_horizon
        action_tokens = "🔍" * horizon
        return f" Please predict the next {horizon} robot actions: <action>{action_tokens}<action>."

    def _append_query_embeds(self, mm_state: MultimodalState) -> MultimodalState:
        if self.trajectory_embed is None:
            return mm_state
        batch_size = mm_state.input_ids.shape[0]
        queries = self.trajectory_embed.expand(batch_size, -1, -1)
        return self._concat_right_query_embeds(mm_state, queries)

    def _required_llm_layers(self) -> Optional[int]:
        return self.connector.required_backbone_layers

    def _unpack_head_conditioning(self, cond):
        """Unpack ``ConnectorOutput`` based on the instantiated head class so YAML overrides work."""
        from openwam.model.action_backbone.vla_heads.layerwise_fm_head import LayerwiseFlowMatchingActionHead

        if isinstance(self.action_backbone, LayerwiseFlowMatchingActionHead):
            return cond.condition_tokens  # list of per-layer (B, L, H)
        return cond.condition_tokens[0]  # single stream (B, chunk, H) or (B, L, H)
