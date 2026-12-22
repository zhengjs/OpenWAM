"""Pure-tensor Qwen-VL visual packing and placeholder expansion helpers."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from torch import Tensor

from openwam.model.vlm_backbone.vision_packer import pack_multiview_frames

__all__ = ["pack_qwen_vision_tensors", "expand_qwen_image_placeholders"]

_QWEN3_DEFAULT_MEAN = (0.5, 0.5, 0.5)
_QWEN3_DEFAULT_STD = (0.5, 0.5, 0.5)


def pack_qwen_vision_tensors(
    *,
    pixel_values: Optional[Tensor] = None,
    pixel_values_by_cam: Optional[Dict[str, Tensor]] = None,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    image_mean: Sequence[float] = _QWEN3_DEFAULT_MEAN,
    image_std: Sequence[float] = _QWEN3_DEFAULT_STD,
    use_last_frame_only: bool = False,
    obs_image_size: Optional[Sequence[int]] = None,
) -> Tuple[Tensor, Tensor, List[List[Tuple[int, int, int]]]]:
    """Pack ``wam_canvas`` or ``standard_tensor`` batches into camera-major
    ``(pixel_values, image_grid_thw, per_sample_grids)``."""
    if use_last_frame_only:
        if pixel_values is not None:
            pixel_values = pixel_values[:, -1:]
        elif pixel_values_by_cam is not None:
            pixel_values_by_cam = {cam: t[:, -1:] for cam, t in pixel_values_by_cam.items()}
    batch = pack_multiview_frames(
        pixel_values=pixel_values,
        pixel_values_by_cam=pixel_values_by_cam,
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        merge_size=merge_size,
        image_mean=image_mean,
        image_std=image_std,
        obs_image_size=obs_image_size,
    )
    per_sample_grids = [
        [(s.grid_t, s.grid_h, s.grid_w) for s in sample_slots]
        for sample_slots in batch.per_sample_slots
    ]
    return batch.pixel_values, batch.grid_thw, per_sample_grids


def expand_qwen_image_placeholders(
    prompt: str,
    grids: Sequence[Tuple[int, int, int]],
    *,
    merge_size: int = 2,
    image_token: str = "<|image_pad|>",
    vision_start: str = "<|vision_start|>",
    vision_end: str = "<|vision_end|>",
    placeholder: str = "<image>",
) -> str:
    """Expand per-slot placeholders to exact ``(t * h * w) // merge^2`` tokens."""
    m2 = int(merge_size) ** 2
    blocks = [
        f"{vision_start}{image_token * ((int(t) * int(h) * int(w)) // m2)}{vision_end}"
        for t, h, w in grids
    ]
    if not blocks:
        return prompt
    if prompt.count(placeholder) == len(blocks):
        parts = prompt.split(placeholder)
        out = [parts[0]]
        for block, tail in zip(blocks, parts[1:]):
            out.append(block)
            out.append(tail)
        return "".join(out)
    return "".join(blocks) + prompt
