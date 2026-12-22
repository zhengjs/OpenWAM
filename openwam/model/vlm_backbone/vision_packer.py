"""Pure-tensor camera-major multi-view vision packing with temporal pairing.

Each camera's ``[B, T, C, H_cam, W_cam]`` video tensor is grouped into
consecutive temporal windows of size ``temporal_patch_size`` (repeating the
final frame when ``T`` is not evenly divisible), normalized, and flattened into
Conv3D patch layout. Output slots are ordered ``sample -> camera`` with one
contiguous slot per camera holding all of its temporal slices.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from openwam.model.vlm_backbone.vision_types import MultiViewVisionBatch, VisionSlotMeta

__all__ = ["pack_multiview_frames"]

_DEFAULT_MEAN = (0.5, 0.5, 0.5)
_DEFAULT_STD = (0.5, 0.5, 0.5)


def _snap_to_factor(h: int, w: int, factor: int) -> Tuple[int, int]:
    """Round (H, W) to the nearest positive multiples of ``factor``."""
    return max(1, round(h / factor)) * factor, max(1, round(w / factor)) * factor


def _patchify_pair_5d(
    frames: Tensor,
    *,
    patch_size: int,
    merge_size: int,
    temporal_patch_size: int,
) -> Tuple[Tensor, int, int, int, tuple[int, ...]]:
    """Patchify ``[B, T, C, H, W]`` into ``[B, grid_t * gh * gw, C * t_p * p * p]``."""
    b, t, c, h, w = frames.shape
    p, m, tp = int(patch_size), int(merge_size), int(temporal_patch_size)
    gh, gw = h // p, w // p

    rem = t % tp
    if rem != 0:
        pad_tail = frames[:, -1:].expand(-1, tp - rem, -1, -1, -1)
        frames = torch.cat([frames, pad_tail], dim=1)
    grid_t = frames.shape[1] // tp
    grouped = frames.reshape(b, grid_t, tp, c, h, w)

    # [B, grid_t, tp, C, gh//m, m, p, gw//m, m, p] -> [B, grid_t, gh//m, gw//m, m, m, C, tp, p, p]
    patches = grouped.reshape(b, grid_t, tp, c, gh // m, m, p, gw // m, m, p)
    patches = patches.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9).contiguous()
    patches = patches.reshape(b, grid_t * gh * gw, c * tp * p * p)
    frame_ids = tuple(range(t))
    return patches, grid_t, gh, gw, frame_ids


def pack_multiview_frames(
    *,
    pixel_values: Optional[Tensor] = None,
    pixel_values_by_cam: Optional[Dict[str, Tensor]] = None,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    image_mean: Sequence[float] = _DEFAULT_MEAN,
    image_std: Sequence[float] = _DEFAULT_STD,
    obs_image_size: Optional[Sequence[int]] = None,
    camera_order: Optional[Sequence[str]] = None,
    frame_timestamps_us: Optional[Tensor] = None,
    frame_valid_mask: Optional[Tensor] = None,
) -> MultiViewVisionBatch:
    """Pack multi-camera video tensors into a camera-major ``MultiViewVisionBatch``."""
    if (pixel_values is None) == (pixel_values_by_cam is None):
        raise ValueError("pack_multiview_frames requires exactly one of pixel_values or pixel_values_by_cam")

    if pixel_values is not None:
        cam_items: List[Tuple[str, Tensor]] = [("canvas", pixel_values)]
    else:
        if not pixel_values_by_cam:
            raise ValueError("pack_multiview_frames: empty pixel_values_by_cam")
        if camera_order is not None:
            missing = set(camera_order) - set(pixel_values_by_cam.keys())
            extra = set(pixel_values_by_cam.keys()) - set(camera_order)
            if missing or extra:
                raise ValueError(f"camera_order mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
            cam_names = list(camera_order)
        else:
            cam_names = list(pixel_values_by_cam.keys())
        cam_items = [(cam, pixel_values_by_cam[cam]) for cam in cam_names]

    first = cam_items[0][1]
    if first.ndim != 5:
        raise ValueError(f"Expected 5D [B, T, C, H, W] tensor, got {tuple(first.shape)}")
    b = int(first.shape[0])
    factor = int(patch_size) * int(merge_size)
    m2 = int(merge_size) ** 2
    mean = torch.tensor(image_mean, dtype=torch.float32, device=first.device).view(1, 1, 3, 1, 1)
    std = torch.tensor(image_std, dtype=torch.float32, device=first.device).view(1, 1, 3, 1, 1)

    per_cam_data = []
    for cam_name, cam_t in cam_items:
        if cam_t.ndim != 5:
            raise ValueError(f"Camera {cam_name!r} expected 5D [B, T, C, H, W], got {tuple(cam_t.shape)}")
        if cam_t.shape[0] != b:
            raise ValueError(f"Camera {cam_name!r} batch size {cam_t.shape[0]} != {b}")
        bt, t_len, c, h, w = cam_t.shape
        x = cam_t.float().div_(255.0) if cam_t.dtype == torch.uint8 else cam_t.float()

        th, tw = (int(obs_image_size[0]), int(obs_image_size[1])) if obs_image_size else (h, w)
        th, tw = _snap_to_factor(th, tw, factor)
        if (th, tw) != (h, w):
            flat = F.interpolate(x.reshape(bt * t_len, c, h, w), size=(th, tw), mode="bilinear", align_corners=False)
            x = flat.reshape(bt, t_len, c, th, tw)

        x = (x - mean) / std
        patches, grid_t, gh, gw, frame_ids = _patchify_pair_5d(
            x,
            patch_size=int(patch_size),
            merge_size=int(merge_size),
            temporal_patch_size=int(temporal_patch_size),
        )
        per_cam_data.append((cam_name, patches, grid_t, gh, gw, frame_ids))

    ordered_patches: List[Tensor] = []
    ordered_grids: List[List[int]] = []
    slots: List[VisionSlotMeta] = []
    per_sample_slots: List[List[VisionSlotMeta]] = []
    for sample_idx in range(b):
        sample_slots: List[VisionSlotMeta] = []
        for cam_name, patches, grid_t, gh, gw, frame_ids in per_cam_data:
            ordered_patches.append(patches[sample_idx])
            ordered_grids.append([grid_t, gh, gw])
            meta = VisionSlotMeta(
                sample_idx=sample_idx,
                cam_name=cam_name,
                grid_t=grid_t,
                grid_h=gh,
                grid_w=gw,
                merged_tokens=(grid_t * gh * gw) // m2,
                frame_indices=frame_ids,
            )
            slots.append(meta)
            sample_slots.append(meta)
        per_sample_slots.append(sample_slots)

    packed = torch.cat(ordered_patches, dim=0)
    grid_thw = torch.tensor(ordered_grids, dtype=torch.long, device=packed.device)
    return MultiViewVisionBatch(
        pixel_values=packed,
        grid_thw=grid_thw,
        slots=slots,
        per_sample_slots=per_sample_slots,
        frame_timestamps_us=frame_timestamps_us,
        frame_valid_mask=frame_valid_mask,
    )
