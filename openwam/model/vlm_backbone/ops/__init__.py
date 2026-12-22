"""Operator proxy layer with pure-PyTorch fallback backends."""

from openwam.model.vlm_backbone.ops.activation import silu_and_mul
from openwam.model.vlm_backbone.ops.adarmsnorm import adarmsnorm
from openwam.model.vlm_backbone.ops.index import get_rope_index, get_window_index
from openwam.model.vlm_backbone.ops.norm import (
    add_rmsnorm,
    gated_rmsnorm,
    layernorm,
    rmsnorm,
    scaled_add_layernorm,
)
from openwam.model.vlm_backbone.ops.position import pos_embed_interp
from openwam.model.vlm_backbone.ops.qwen35_index import qwen35_get_rope_index
from openwam.model.vlm_backbone.ops.rope import m_rope, rope, rot_pos_emb

__all__ = [
    "rmsnorm",
    "layernorm",
    "scaled_add_layernorm",
    "adarmsnorm",
    "add_rmsnorm",
    "gated_rmsnorm",
    "silu_and_mul",
    "pos_embed_interp",
    "rope",
    "m_rope",
    "rot_pos_emb",
    "get_rope_index",
    "qwen35_get_rope_index",
    "get_window_index",
]
