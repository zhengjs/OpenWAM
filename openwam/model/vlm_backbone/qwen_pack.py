"""Pure-tensor GPU/CPU Qwen-VL visual packing and placeholder expansion.

Replaces the model-side ``tensor -> PIL -> AutoProcessor`` bridge for
``standard_tensor`` (``pixel_values_by_cam``) and ``wam_canvas`` batches:
normalizes, aligns to ``patch_size * merge_size``, and runs the exact
``Qwen2VLImageProcessorFast.patchify`` layout in pure PyTorch tensors.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = ["pack_qwen_vision_tensors", "expand_qwen_image_placeholders"]

_QWEN3_DEFAULT_MEAN = (0.5, 0.5, 0.5)
_QWEN3_DEFAULT_STD = (0.5, 0.5, 0.5)


def _snap_to_factor(h: int, w: int, factor: int) -> Tuple[int, int]:
    """Round (H, W) to the nearest positive multiples of ``factor``."""
    th = max(1, round(h / factor)) * factor
    tw = max(1, round(w / factor)) * factor
    return th, tw


def _patchify_4d(
    images: Tensor,
    *,
    patch_size: int,
    merge_size: int,
    temporal_patch_size: int,
) -> Tuple[Tensor, int, int]:
    """Match ``Qwen2VLImageProcessorFast.patchify`` for ``[N, C, H, W]`` tensors."""
    n, c, h, w = images.shape
    grid_h, grid_w = h // patch_size, w // patch_size
    patches = images.reshape(
        n,
        c,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    # [N, grid_h/merge, grid_w/merge, merge, merge, C, patch, patch]
    patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)
    flatten = (
        patches.unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, temporal_patch_size, -1, -1)
        .reshape(n, grid_h * grid_w, c * temporal_patch_size * patch_size * patch_size)
    )
    return flatten, grid_h, grid_w


def pack_qwen_vision_tensors(
    *,
    pixel_values: Optional[Tensor] = None,
    pixel_values_by_cam: Optional[Dict[str, Tensor]] = None,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    image_mean: Sequence[float] = _QWEN3_DEFAULT_MEAN,
    image_std: Sequence[float] = _QWEN3_DEFAULT_STD,
    use_last_frame_only: bool = True,
    obs_image_size: Optional[Sequence[int]] = None,
) -> Tuple[Tensor, Tensor, List[List[Tuple[int, int, int]]]]:
    """Convert ``wam_canvas`` or ``standard_tensor`` batches into HF Qwen-VL
    packed ``(pixel_values, image_grid_thw, per_sample_grids)`` without PIL.

    Args:
        pixel_values: ``[B, T, C, H, W]`` (``wam_canvas``).
        pixel_values_by_cam: ``{cam: [B, T, C, H_cam, W_cam]}`` (``standard_tensor``).
        patch_size / temporal_patch_size / merge_size: Vision tower patch config.
        image_mean / image_std: Channel normalization constants in ``[0, 1]`` scale.
        use_last_frame_only: Keep only the latest observation frame ``[:, -1:]``.
        obs_image_size: Optional ``(H, W)`` override before factor alignment.

    Returns:
        ``(packed_pixels, image_grid_thw, per_sample_grids)`` where
        ``packed_pixels`` is ``[L_patches_total, C * t_p * p * p]`` and
        ``image_grid_thw`` is ``[N_img_total, 3]`` (long) ordered sample-major,
        camera-order, frame-order.
    """
    if (pixel_values is None) == (pixel_values_by_cam is None):
        raise ValueError("pack_qwen_vision_tensors requires exactly one of pixel_values or pixel_values_by_cam")

    cam_tensors: List[Tensor] = (
        [pixel_values] if pixel_values is not None else list(pixel_values_by_cam.values())
    )
    if not cam_tensors:
        raise ValueError("pack_qwen_vision_tensors: empty pixel_values_by_cam")

    b = cam_tensors[0].shape[0]
    factor = int(patch_size) * int(merge_size)
    first = cam_tensors[0]
    mean = torch.tensor(image_mean, dtype=torch.float32, device=first.device).view(1, 3, 1, 1)
    std = torch.tensor(image_std, dtype=torch.float32, device=first.device).view(1, 3, 1, 1)

    # Patchify all (B * T_used) frames per camera in one vectorized pass, then
    # interleave back into sample-major order so image_grid_thw matches input_ids.
    per_cam_patches: List[Tensor] = []  # each [B, T_used, N_p, patch_dim]
    per_cam_grids: List[Tuple[int, int, int]] = []
    t_used_per_cam: List[int] = []

    for cam_t in cam_tensors:
        if cam_t.ndim != 5:
            raise ValueError(f"Expected 5D [B, T, C, H, W] tensor, got {tuple(cam_t.shape)}")
        if use_last_frame_only:
            cam_t = cam_t[:, -1:]
        bt, t_used, c, h, w = cam_t.shape
        t_used_per_cam.append(t_used)
        flat_imgs = cam_t.reshape(bt * t_used, c, h, w)
        if flat_imgs.dtype == torch.uint8:
            flat_imgs = flat_imgs.float().div_(255.0)
        else:
            flat_imgs = flat_imgs.float()

        th, tw = (int(obs_image_size[0]), int(obs_image_size[1])) if obs_image_size else (h, w)
        th, tw = _snap_to_factor(th, tw, factor)
        if (th, tw) != (h, w):
            flat_imgs = F.interpolate(flat_imgs, size=(th, tw), mode="bilinear", align_corners=False)

        flat_imgs = (flat_imgs - mean) / std
        patches, gh, gw = _patchify_4d(
            flat_imgs,
            patch_size=int(patch_size),
            merge_size=int(merge_size),
            temporal_patch_size=int(temporal_patch_size),
        )
        per_cam_patches.append(patches.reshape(b, t_used, gh * gw, -1))
        per_cam_grids.append((1, gh, gw))

    ordered_patches: List[Tensor] = []
    ordered_grids: List[List[int]] = []
    per_sample_grids: List[List[Tuple[int, int, int]]] = []
    for sample_idx in range(b):
        sample_grids: List[Tuple[int, int, int]] = []
        for cam_patches, grid, t_used in zip(per_cam_patches, per_cam_grids, t_used_per_cam):
            for t_idx in range(t_used):
                ordered_patches.append(cam_patches[sample_idx, t_idx])
                ordered_grids.append(list(grid))
                sample_grids.append(grid)
        per_sample_grids.append(sample_grids)

    packed = torch.cat(ordered_patches, dim=0)
    grid_thw = torch.tensor(ordered_grids, dtype=torch.long, device=packed.device)
    return packed, grid_thw, per_sample_grids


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
    """Expand per-image placeholders to exact ``(t * h * w) // merge^2`` tokens.

    If ``prompt`` contains exactly ``len(grids)`` occurrences of ``placeholder``,
    each is replaced in order; otherwise the vision blocks are prepended.
    """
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
