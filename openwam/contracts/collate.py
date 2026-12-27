"""Collation: a list of PipelineContext -> one ModelInputBatch (spec_data_zh.md §1.2).

Collation is owned exclusively by this module — no architecture may collate.

Rules (normative):

- Visual layouts are mutually exclusive; exactly one per batch: ``wam_canvas``
  (uniform stacked tensor), ``standard_tensor`` (per-cam dict), ``qwen_vl_patch``
  (packed patches + grids). An all-empty visual section is allowed only for
  synthetic/state-only batches.
- ``pixel_values_by_cam`` stacks PER CAMERA: iteration order = ``camera_order``
  argument, falling back to the first sample's insertion order. A missing
  camera on any sample is a hard error, never a zero-fill.
- ``image_grid_thw`` concatenates along dim 0 across frames/cams/batch (HF
  Qwen-VL convention): no batch dim, no padding; per-image boundaries recover
  via ``cumsum(t*h*w)``.
- Language paths are mutually exclusive: WAM raw ``prompt`` strings XOR VLA
  ``input_ids``. ``input_ids``/``attention_mask``/``vlm_labels`` pad to the max
  sequence length (pad 0 / mask 0 / labels -100) on the configurable
  ``padding_side`` (default ``"right"``; ``"left"`` keeps every sample's content
  ending at the sequence tail so tail-appended query/generation tokens stay
  adjacent to real tokens).
- Optional tensor fields are all-or-none; mixed presence is a hard error.
- ``trajectory_mask`` rank reconciliation: all-1D -> ``[B, T]``; all-2D ->
  ``[B, T, D]``; mixed ranks -> hard error.
- ``ego_state_tensor`` promotes ``[D]`` to ``[1, D]`` before stacking.
- e2e control channels (``gt_future_alon`` / ``gt_future_dyaw`` / ``ego_current_state``)
  are all-or-none: ``[B, T_pred, 1]`` / ``[B, 6]``, or ``None`` when the
  trajectory processor did not run.
- ``sample_weights`` is always emitted (``[B]`` float32, default 1.0).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
from torch import Tensor

from openwam.contracts.data_contract import ModelInputBatch, PipelineContext
from openwam.utils.constant import order_camera_keys

__all__ = ["collate_pipeline_contexts"]


def _all_or_none(name: str, values: Sequence[Optional[object]]) -> bool:
    """Return True when present on every sample; raise on mixed presence."""
    present = [v is not None for v in values]
    if any(present) and not all(present):
        raise ValueError(f"collate: field {name!r} present on some samples and missing on others")
    return bool(present and all(present))


def _stack_equal_shapes(tensors: List[Tensor], name: str) -> Tensor:
    """Stack along a new batch dim; every tensor must share one shape."""
    shapes = {tuple(t.shape) for t in tensors}
    if len(shapes) != 1:
        raise ValueError(f"collate: {name!r} shapes differ across batch: {sorted(shapes)}")
    return torch.stack(tensors, dim=0)


def _pad_1d(tensors: List[Tensor], pad_value: float, name: str, side: str = "right") -> Tensor:
    """Pad per-sample 1-D tensors to the max length -> [B, L_max]."""
    for t in tensors:
        if t.dim() != 1:
            raise ValueError(f"collate: {name!r} must be per-sample 1-D [L], got {tuple(t.shape)}")
    max_len = max(t.shape[0] for t in tensors)
    pad_vals = {"attention_mask": 0.0, "vlm_labels": -100.0}
    rows = []
    for t in tensors:
        pad_len = max_len - t.shape[0]
        pad = torch.full((pad_len,), pad_vals.get(name, pad_value), dtype=t.dtype, device=t.device)
        pieces = [pad, t] if side == "left" else [t, pad]
        rows.append(torch.cat(pieces, dim=0) if pad_len else t)
    return torch.stack(rows, dim=0)


def _collate_visuals(ctxs: List[PipelineContext], camera_order: Optional[List[str]]) -> dict:
    """Resolve the exactly-one-visual-layout rule; returns batch kwargs."""
    pixel_values = [c.pixel_values for c in ctxs]
    by_cam = [c.pixel_values_by_cam for c in ctxs]
    grids = [c.image_grid_thw for c in ctxs]
    has_pv = _all_or_none("pixel_values", pixel_values)
    has_by_cam = _all_or_none("pixel_values_by_cam", by_cam)
    has_grids = _all_or_none("image_grid_thw", grids)

    # standard_tensor excludes the other two.
    if has_by_cam:
        if has_pv:
            raise ValueError("collate: pixel_values and pixel_values_by_cam are mutually exclusive")
        if has_grids:
            raise ValueError("collate: pixel_values_by_cam and image_grid_thw are mutually exclusive")

        cam_sets = [set(d.keys()) for d in by_cam]
        reference = cam_sets[0]
        for i, cams in enumerate(cam_sets):
            if cams != reference:
                raise ValueError(
                    f"collate: camera set mismatch at sample {i}: "
                    f"{sorted(cams)} vs reference {sorted(reference)}"
                )
        order = order_camera_keys(reference, camera_order)
        merged: Dict[str, Tensor] = {}
        for cam in order:
            per_cam = [d[cam] for d in by_cam]  # each [T_obs, C, H_cam, W_cam]
            merged[cam] = _stack_equal_shapes(per_cam, f"pixel_values_by_cam[{cam!r}]")
        return {"pixel_values_by_cam": merged, "pixel_values": None, "image_grid_thw": None}

    # qwen_vl_patch: packed patches + grids, both concatenated (HF convention).
    if has_grids:
        if not has_pv:
            raise ValueError("collate: image_grid_thw requires packed pixel_values (qwen_vl_patch mode)")
        for i, t in enumerate(pixel_values):
            if t.dim() != 2:
                raise ValueError(
                    f"collate: qwen_vl_patch pixel_values must be [L_patches, patch_dim], "
                    f"sample {i} got {tuple(t.shape)}"
                )
        widths = {t.shape[1] for t in pixel_values}
        if len(widths) != 1:
            raise ValueError(f"collate: qwen patch widths differ across batch: {sorted(widths)}")
        for i, g in enumerate(grids):
            if g.dim() != 2 or g.shape[1] != 3:
                raise ValueError(f"collate: image_grid_thw must be [N_img, 3], sample {i} got {tuple(g.shape)}")
        return {
            "pixel_values": torch.cat(pixel_values, dim=0),
            "image_grid_thw": torch.cat(grids, dim=0),
            "pixel_values_by_cam": None,
        }

    # wam_canvas (or no visuals at all).
    if has_pv:
        stacked = _stack_equal_shapes(pixel_values, "pixel_values")
        if stacked.dim() != 5:
            raise ValueError(
                f"collate: wam_canvas pixel_values must be [T_obs, C, H, W] per sample, got rank {stacked.dim() - 1}"
            )
        return {"pixel_values": stacked, "pixel_values_by_cam": None, "image_grid_thw": None}
    return {"pixel_values": None, "pixel_values_by_cam": None, "image_grid_thw": None}


def _collate_language(ctxs: List[PipelineContext], side: str = "right") -> dict:
    """Resolve the exactly-one-language-path rule; returns batch kwargs."""
    prompts = [c.prompt for c in ctxs]
    ids = [c.input_ids for c in ctxs]
    masks = [c.attention_mask for c in ctxs]
    labels = [c.vlm_labels for c in ctxs]
    has_prompt = _all_or_none("prompt", prompts)
    has_ids = _all_or_none("input_ids", ids)
    if has_prompt and has_ids:
        raise ValueError("collate: prompt (WAM) and input_ids (VLA) are mutually exclusive language paths")

    if has_prompt:
        return {"prompt": list(prompts), "input_ids": None, "attention_mask": None, "vlm_labels": None}
    if has_ids:
        attention = masks[0] is not None
        _all_or_none("attention_mask", masks)
        vlm_labels = labels[0] is not None
        _all_or_none("vlm_labels", labels)
        return {
            "prompt": None,
            "input_ids": _pad_1d(list(ids), 0.0, "input_ids", side=side),
            "attention_mask": _pad_1d(list(masks), 0.0, "attention_mask", side=side) if attention else None,
            "vlm_labels": _pad_1d(list(labels), -100.0, "vlm_labels", side=side) if vlm_labels else None,
        }
    return {"prompt": None, "input_ids": None, "attention_mask": None, "vlm_labels": None}


def _collate_state_action(ctxs: List[PipelineContext]) -> dict:
    """State / supervision stacking with mask-rank reconciliation."""
    egos = [c.ego_state_tensor for c in ctxs]
    kwargs: dict = {
        "ego_state_tensor": None,
        "ego_state_mask": None,
        "gt_trajectory_norm": None,
        "trajectory_mask": None,
        "gt_future_alon": None,
        "gt_future_dyaw": None,
        "gt_future_trajectory": None,
        "gt_future_vxvy": None,
        "ego_current_state": None,
        "obstacles_3d": None,
        "obstacles_mask": None,
    }
    if _all_or_none("ego_state_tensor", egos):
        promoted = [e if e.dim() == 2 else e.unsqueeze(0) for e in egos]  # [D] -> [1, D]
        kwargs["ego_state_tensor"] = _stack_equal_shapes(promoted, "ego_state_tensor")  # [B, T_hist, D]

    state_masks = [c.ego_state_mask for c in ctxs]
    if _all_or_none("ego_state_mask", state_masks):
        # Same 1-D/2-D reconciliation as BaseArchitecture.prepare_inputs: promote
        # a per-dim [D] flag to [1, D] so mixed-rank batches stack.
        promoted_masks = [m if m.dim() == 2 else m.unsqueeze(0) for m in state_masks]
        kwargs["ego_state_mask"] = _stack_equal_shapes(promoted_masks, "ego_state_mask")  # [B, T_hist, D]

    trajs = [c.gt_trajectory_norm for c in ctxs]
    if _all_or_none("gt_trajectory_norm", trajs):
        kwargs["gt_trajectory_norm"] = _stack_equal_shapes(list(trajs), "gt_trajectory_norm")  # [B, T_pred, D]

    masks = [c.trajectory_mask for c in ctxs]
    if _all_or_none("trajectory_mask", masks):
        ranks = {m.dim() for m in masks}
        if len(ranks) != 1:
            raise ValueError(f"collate: trajectory_mask ranks differ across batch: {sorted(ranks)}")
        kwargs["trajectory_mask"] = _stack_equal_shapes(list(masks), "trajectory_mask")  # [B, T] | [B, T, D]

    # e2e control channels: physical units, all-or-none (absent chain -> None).
    alons = [c.gt_future_alon for c in ctxs]
    if _all_or_none("gt_future_alon", alons):
        kwargs["gt_future_alon"] = _stack_equal_shapes(list(alons), "gt_future_alon")  # [B, T_pred, 1]

    dyaws = [c.gt_future_dyaw for c in ctxs]
    if _all_or_none("gt_future_dyaw", dyaws):
        kwargs["gt_future_dyaw"] = _stack_equal_shapes(list(dyaws), "gt_future_dyaw")  # [B, T_pred, 1]

    future_trajs = [c.gt_future_trajectory for c in ctxs]
    if _all_or_none("gt_future_trajectory", future_trajs):
        kwargs["gt_future_trajectory"] = _stack_equal_shapes(
            list(future_trajs), "gt_future_trajectory"
        )  # [B, T_pred, 2]

    future_vxvy = [c.gt_future_vxvy for c in ctxs]
    if _all_or_none("gt_future_vxvy", future_vxvy):
        kwargs["gt_future_vxvy"] = _stack_equal_shapes(
            list(future_vxvy), "gt_future_vxvy"
        )  # [B, T_pred, 2]

    states = [c.ego_current_state for c in ctxs]
    if _all_or_none("ego_current_state", states):
        kwargs["ego_current_state"] = _stack_equal_shapes(list(states), "ego_current_state")  # [B, 6]

    obs_boxes = [c.obstacles_3d for c in ctxs]
    if _all_or_none("obstacles_3d", obs_boxes):
        kwargs["obstacles_3d"] = _stack_equal_shapes(list(obs_boxes), "obstacles_3d")

    obs_masks = [c.obstacles_mask for c in ctxs]
    if _all_or_none("obstacles_mask", obs_masks):
        kwargs["obstacles_mask"] = _stack_equal_shapes(list(obs_masks), "obstacles_mask")
    return kwargs


def collate_pipeline_contexts(
    ctxs: Sequence[PipelineContext],
    *,
    camera_order: Optional[List[str]] = None,
    padding_side: str = "right",
) -> ModelInputBatch:
    """Collate N PipelineContext into one ModelInputBatch (see module rules)."""
    if not ctxs:
        raise ValueError("collate: cannot collate an empty list")
    if padding_side not in ("left", "right"):
        raise ValueError(f"collate: padding_side must be 'left' or 'right', got {padding_side!r}")
    ctxs = list(ctxs)

    videos = [c.video_mask for c in ctxs]
    video_mask = (
        _stack_equal_shapes([torch.as_tensor(v) for v in videos], "video_mask")
        if _all_or_none("video_mask", videos)
        else None
    )

    return ModelInputBatch(
        **_collate_visuals(ctxs, camera_order),
        video_mask=video_mask,
        **_collate_language(ctxs, side=padding_side),
        **_collate_state_action(ctxs),
        sample_weights=torch.tensor([c.sample_weight for c in ctxs], dtype=torch.float32),
    )
