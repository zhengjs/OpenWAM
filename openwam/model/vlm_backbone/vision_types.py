"""Data contracts shared by vision packing, encoders, sequence building, and VLM backbones."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from torch import Tensor

__all__ = ["VisionSlotMeta", "MultiViewVisionBatch", "VisionOutput"]


@dataclass(frozen=True)
class VisionSlotMeta:
    """Metadata describing one packed camera slot entering a vision encoder or LLM."""

    sample_idx: int
    cam_name: str
    grid_t: int
    grid_h: int
    grid_w: int
    merged_tokens: int
    frame_indices: tuple[int, ...] = ()


@dataclass
class MultiViewVisionBatch:
    """Packed multi-camera/multi-frame pixel batch and aligned slot metadata."""

    pixel_values: Tensor                           # [L_patches_total, C * t_p * p * p]
    grid_thw: Tensor                               # [N_slots, 3] long (t, h, w)
    slots: List[VisionSlotMeta]                    # 1:1 with rows of grid_thw
    per_sample_slots: List[List[VisionSlotMeta]]   # grouped by sample_idx
    frame_timestamps_us: Optional[Tensor] = None   # [B, T] int64
    frame_valid_mask: Optional[Tensor] = None      # [B, T] bool


@dataclass
class VisionOutput:
    """Standardized output of a vision encoder."""

    merged_tokens: Tensor                          # [total_out_tokens, D_llm]
    slot_token_counts: List[int]                   # per-output-slot token counts
    out_slots: List[VisionSlotMeta]                # aligned with slot_token_counts
    deepstack_embeds: Optional[List[Tensor]] = None
