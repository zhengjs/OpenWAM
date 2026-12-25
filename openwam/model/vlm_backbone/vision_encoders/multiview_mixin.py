"""Multi-view / multi-frame packing mixin for pluggable vision encoders.

All dynamic packing, resizing, padding, and dataclass wrapping stay strictly
inside this mixin (outside ``VisionEncoder.forward``) so the encoder's
``forward(pixel_values, grid_thw)`` remains a pure-tensor ONNX/TRT subgraph.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from openwam.contracts.data_contract import ModelInputBatch
from openwam.model.vlm_backbone.vision_types import (
    MultiViewVisionBatch,
    VisionOutput,
    VisionSlotMeta,
)
from openwam.utils.constant import order_camera_keys

__all__ = ["MultiViewPackingMixin"]

_DEFAULT_MEAN = (0.5, 0.5, 0.5)
_DEFAULT_STD = (0.5, 0.5, 0.5)


class MultiViewPackingMixin:
    """Mixin adding camera-major multi-view packing and batch preprocessing to vision encoders."""

    image_mean: Sequence[float] = _DEFAULT_MEAN
    image_std: Sequence[float] = _DEFAULT_STD

    @staticmethod
    def _snap_to_factor(h: int, w: int, factor: int) -> Tuple[int, int]:
        """Round (H, W) to the nearest positive multiples of ``factor``."""
        return max(1, round(h / factor)) * factor, max(1, round(w / factor)) * factor

    def _patchify_pair_5d(
        self,
        frames: Tensor,
    ) -> Tuple[Tensor, int, int, int, tuple[int, ...]]:
        """Patchify ``[B, T, C, H, W]`` into ``[B, grid_t * gh * gw, C * t_p * p * p]``."""
        b, t, c, h, w = frames.shape
        p = int(self.patch_size)
        m = int(self.spatial_merge_size)
        tp = int(self.temporal_patch_size)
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

    @staticmethod
    def _infer_batch_size(batch: ModelInputBatch) -> int:
        if batch.input_ids is not None:
            return int(batch.input_ids.shape[0])
        if batch.prompt is not None:
            return len(batch.prompt)
        if batch.pixel_values_by_cam:
            return int(next(iter(batch.pixel_values_by_cam.values())).shape[0])
        if batch.pixel_values is not None and batch.image_grid_thw is None:
            return int(batch.pixel_values.shape[0])
        if batch.gt_trajectory_norm is not None:
            return int(batch.gt_trajectory_norm.shape[0])
        if batch.gt_future_trajectory is not None:
            return int(batch.gt_future_trajectory.shape[0])
        if batch.ego_state_tensor is not None:
            return int(batch.ego_state_tensor.shape[0])
        return 0

    def _preprocess_multiview_frames(
        self,
        *,
        pixel_values: Optional[Tensor] = None,
        pixel_values_by_cam: Optional[Dict[str, Tensor]] = None,
        obs_image_size: Optional[Sequence[int]] = None,
        align_factor: int = 1,
        camera_order: Optional[Sequence[str]] = None,
    ) -> Tuple[List[Tuple[str, Tensor]], int]:
        """Validate, order, resize, and normalize multi-camera ``[B, T, C, H, W]`` tensors."""
        if (pixel_values is None) == (pixel_values_by_cam is None):
            raise ValueError(
                "_preprocess_multiview_frames requires exactly one of pixel_values or pixel_values_by_cam"
            )

        if pixel_values is not None:
            cam_items: List[Tuple[str, Tensor]] = [("canvas", pixel_values)]
        else:
            if not pixel_values_by_cam:
                raise ValueError("_preprocess_multiview_frames: empty pixel_values_by_cam")
            cam_names = order_camera_keys(pixel_values_by_cam.keys(), camera_order)
            cam_items = [(cam, pixel_values_by_cam[cam]) for cam in cam_names]

        first = cam_items[0][1]
        if first.ndim != 5:
            raise ValueError(f"Expected 5D [B, T, C, H, W] tensor, got {tuple(first.shape)}")
        batch_size = int(first.shape[0])
        factor = max(1, int(align_factor))
        mean = torch.tensor(self.image_mean, dtype=torch.float32, device=first.device).view(1, 1, 3, 1, 1)
        std = torch.tensor(self.image_std, dtype=torch.float32, device=first.device).view(1, 1, 3, 1, 1)

        preprocessed: List[Tuple[str, Tensor]] = []
        for cam_name, cam_t in cam_items:
            if cam_t.ndim != 5:
                raise ValueError(f"Camera {cam_name!r} expected 5D [B, T, C, H, W], got {tuple(cam_t.shape)}")
            if cam_t.shape[0] != batch_size:
                raise ValueError(f"Camera {cam_name!r} batch size {cam_t.shape[0]} != {batch_size}")
            bt, t_len, c, h, w = cam_t.shape
            x = cam_t.float().div_(255.0) if cam_t.dtype == torch.uint8 else cam_t.float()

            th, tw = (int(obs_image_size[0]), int(obs_image_size[1])) if obs_image_size else (h, w)
            th, tw = self._snap_to_factor(th, tw, factor)
            if (th, tw) != (h, w):
                flat = F.interpolate(
                    x.reshape(bt * t_len, c, h, w), size=(th, tw), mode="bilinear", align_corners=False
                )
                x = flat.reshape(bt, t_len, c, th, tw)

            x = (x - mean) / std
            preprocessed.append((cam_name, x))

        return preprocessed, batch_size

    def _pack_cam_sequences_to_sample_major(
        self,
        per_cam_sequences: Sequence[Tuple[str, Tensor, int, int, int, Tuple[int, ...]]],
        *,
        batch_size: int,
    ) -> Tuple[Tensor, Tensor, List[VisionSlotMeta], List[List[VisionSlotMeta]]]:
        """Reorder camera-major ``[B, N_cam, D]`` sequences into sample-major packed 2D layout."""
        m2 = int(self.spatial_merge_size) ** 2
        ordered_seqs: List[Tensor] = []
        ordered_grids: List[List[int]] = []
        slots: List[VisionSlotMeta] = []
        per_sample_slots: List[List[VisionSlotMeta]] = []
        for sample_idx in range(batch_size):
            sample_slots: List[VisionSlotMeta] = []
            for cam_name, seq, grid_t, gh, gw, frame_ids in per_cam_sequences:
                ordered_seqs.append(seq[sample_idx])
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

        packed = torch.cat(ordered_seqs, dim=0)
        grid_thw = torch.tensor(ordered_grids, dtype=torch.long, device=packed.device)
        return packed, grid_thw, slots, per_sample_slots

    def pack_multiview_frames(
        self,
        *,
        pixel_values: Optional[Tensor] = None,
        pixel_values_by_cam: Optional[Dict[str, Tensor]] = None,
        obs_image_size: Optional[Sequence[int]] = None,
        camera_order: Optional[Sequence[str]] = None,
        frame_timestamps_us: Optional[Tensor] = None,
        frame_valid_mask: Optional[Tensor] = None,
    ) -> MultiViewVisionBatch:
        """Pack multi-camera video tensors into a camera-major ``MultiViewVisionBatch``."""
        downsample_factor = int(self.patch_size) * int(self.spatial_merge_size)
        preprocessed_cams, b = self._preprocess_multiview_frames(
            pixel_values=pixel_values,
            pixel_values_by_cam=pixel_values_by_cam,
            obs_image_size=obs_image_size,
            align_factor=downsample_factor,
            camera_order=camera_order,
        )

        per_cam_data = []
        for cam_name, x in preprocessed_cams:
            patches, grid_t, gh, gw, frame_ids = self._patchify_pair_5d(x)
            per_cam_data.append((cam_name, patches, grid_t, gh, gw, frame_ids))

        packed, grid_thw, slots, per_sample_slots = self._pack_cam_sequences_to_sample_major(
            per_cam_data,
            batch_size=b,
        )
        return MultiViewVisionBatch(
            pixel_values=packed,
            grid_thw=grid_thw,
            slots=slots,
            per_sample_slots=per_sample_slots,
            frame_timestamps_us=frame_timestamps_us,
            frame_valid_mask=frame_valid_mask,
        )

    def _resolve_slots_from_grid_thw(
        self, grid_thw: Tensor, batch_size: int
    ) -> Tuple[List[VisionSlotMeta], List[List[VisionSlotMeta]]]:
        """Build slot metadata for worker-packed ``qwen_vl_patch`` batches."""
        n_img = int(grid_thw.shape[0])
        if batch_size <= 0 or n_img % batch_size != 0:
            raise ValueError(
                "qwen_vl_patch with variable images per sample requires worker-side input_ids"
            )
        per = n_img // batch_size
        m2 = int(self.spatial_merge_size) ** 2
        rows = [tuple(int(x) for x in r) for r in grid_thw.tolist()]
        slots: List[VisionSlotMeta] = []
        per_sample_slots: List[List[VisionSlotMeta]] = []
        for i in range(batch_size):
            sample_slots: List[VisionSlotMeta] = []
            for j, (t, h, w) in enumerate(rows[i * per : (i + 1) * per]):
                meta = VisionSlotMeta(
                    sample_idx=i,
                    cam_name=f"image_{j}",
                    grid_t=t,
                    grid_h=h,
                    grid_w=w,
                    merged_tokens=(t * h * w) // m2,
                )
                slots.append(meta)
                sample_slots.append(meta)
            per_sample_slots.append(sample_slots)
        return slots, per_sample_slots

    def encode_from_batch(
        self,
        batch: ModelInputBatch,
        *,
        pack_mode: Optional[str] = None,
        obs_image_size: Optional[Sequence[int]] = None,
        use_last_frame_only: bool = False,
        camera_order: Optional[Sequence[str]] = None,
        align_factor: Optional[int] = None,
    ):
        """Prepare/pack multi-view inputs from a ``ModelInputBatch`` without running ``vision_model``.

        Args:
            batch: Collated :class:`ModelInputBatch`.
            pack_mode: ``"qwen"`` (default, or ``getattr(self, "pack_mode", "qwen")``)
                returns ``(pixels, grid_thw, slots, per_sample_slots)``;
                ``"per_cam"`` returns ``(preprocessed_cams, batch_size)`` where
                ``preprocessed_cams`` is ``[(cam_name, [B, T, C, H, W]), ...]``.
        """
        mode = pack_mode if pack_mode is not None else getattr(self, "pack_mode", "qwen")
        batch_size = self._infer_batch_size(batch)

        if mode == "per_cam":
            if batch.pixel_values_by_cam is None and batch.pixel_values is None:
                return [], batch_size
            pv = (
                batch.pixel_values[:, -1:]
                if (use_last_frame_only and batch.pixel_values is not None)
                else batch.pixel_values
            )
            by_cam = (
                {cam: t[:, -1:] for cam, t in batch.pixel_values_by_cam.items()}
                if (use_last_frame_only and batch.pixel_values_by_cam is not None)
                else batch.pixel_values_by_cam
            )
            factor = int(align_factor) if align_factor is not None else int(getattr(self, "patch_size", 1))
            return self._preprocess_multiview_frames(
                pixel_values=pv,
                pixel_values_by_cam=by_cam,
                obs_image_size=obs_image_size,
                align_factor=factor,
                camera_order=camera_order,
            )

        if mode != "qwen":
            raise ValueError(f"Unsupported pack_mode: {mode!r}")

        if batch.image_grid_thw is not None:
            if batch.pixel_values is None:
                raise ValueError("qwen_vl_patch batch requires both pixel_values and image_grid_thw")
            pixels = batch.pixel_values
            grid_thw = batch.image_grid_thw
            if batch.input_ids is not None:
                m2 = int(self.spatial_merge_size) ** 2
                rows = [tuple(int(x) for x in r) for r in grid_thw.tolist()]
                slots = [
                    VisionSlotMeta(
                        sample_idx=0,
                        cam_name=f"image_{j}",
                        grid_t=t,
                        grid_h=h,
                        grid_w=w,
                        merged_tokens=(t * h * w) // m2,
                    )
                    for j, (t, h, w) in enumerate(rows)
                ]
                per_sample_slots = [[] for _ in range(batch_size)]
            else:
                slots, per_sample_slots = self._resolve_slots_from_grid_thw(grid_thw, batch_size)
            return pixels, grid_thw, slots, per_sample_slots

        if batch.pixel_values_by_cam is not None or batch.pixel_values is not None:
            pv = (
                batch.pixel_values[:, -1:]
                if (use_last_frame_only and batch.pixel_values is not None)
                else batch.pixel_values
            )
            by_cam = (
                {cam: t[:, -1:] for cam, t in batch.pixel_values_by_cam.items()}
                if (use_last_frame_only and batch.pixel_values_by_cam is not None)
                else batch.pixel_values_by_cam
            )
            vis_batch = self.pack_multiview_frames(
                pixel_values=pv,
                pixel_values_by_cam=by_cam,
                obs_image_size=obs_image_size,
                camera_order=camera_order,
            )
            return vis_batch.pixel_values, vis_batch.grid_thw, vis_batch.slots, vis_batch.per_sample_slots

        return None, None, [], [[] for _ in range(batch_size)]
