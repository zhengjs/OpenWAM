"""Standard Qwen-family vision encoder adapter implementing ``BaseVisionEncoder``."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from openwam.contracts.data_contract import ModelInputBatch
from openwam.model.vlm_backbone.vision_encoders.base import BaseVisionEncoder
from openwam.model.vlm_backbone.vision_encoders.multiview_mixin import MultiViewPackingMixin
from openwam.model.vlm_backbone.vision_encoders.registry import register_vision_encoder
from openwam.model.vlm_backbone.vision_types import VisionOutput, VisionSlotMeta

__all__ = ["QwenStandardVisionEncoder"]


@register_vision_encoder("qwen_standard_vision")
class QwenStandardVisionEncoder(MultiViewPackingMixin, BaseVisionEncoder):
    """Wrap a native or HF Qwen vision tower (Qwen2.5-VL / Qwen3-VL / Qwen3.5).

    ``forward(pixel_values, grid_thw)`` uses a pure-tensor signature for direct
    ONNX / TensorRT export; multi-view packing and ``VisionOutput`` wrapping
    live in :class:`MultiViewPackingMixin`.
    """

    def __init__(
        self,
        vision_model: torch.nn.Module,
        *,
        image_mean: Sequence[float] = (0.5, 0.5, 0.5),
        image_std: Sequence[float] = (0.5, 0.5, 0.5),
    ):
        super().__init__()
        self.vision_model = vision_model
        self.image_mean = tuple(float(x) for x in image_mean)
        self.image_std = tuple(float(x) for x in image_std)

    @property
    def _cfg(self):
        return getattr(self.vision_model, "config", None)

    @property
    def patch_size(self) -> int:
        return int(getattr(self.vision_model, "patch_size", getattr(self._cfg, "patch_size", 16)))

    @property
    def temporal_patch_size(self) -> int:
        return int(
            getattr(
                self.vision_model,
                "temporal_patch_size",
                getattr(self._cfg, "temporal_patch_size", 2),
            )
        )

    @property
    def spatial_merge_size(self) -> int:
        return int(
            getattr(
                self.vision_model,
                "spatial_merge_size",
                getattr(self._cfg, "spatial_merge_size", 2),
            )
        )

    @property
    def out_hidden_size(self) -> int:
        cfg = self._cfg
        if cfg is not None and hasattr(cfg, "out_hidden_size"):
            return int(cfg.out_hidden_size)
        return int(getattr(cfg, "hidden_size", 0))

    @property
    def device(self) -> torch.device:
        try:
            return next(self.vision_model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @property
    def dtype(self) -> torch.dtype:
        if hasattr(self.vision_model, "dtype"):
            return self.vision_model.dtype
        try:
            return next(self.vision_model.parameters()).dtype
        except StopIteration:
            return torch.float32

    def forward(
        self,
        batch: ModelInputBatch,
        *,
        obs_image_size: Optional[Sequence[int]] = None,
        use_last_frame_only: bool = False,
        camera_order: Optional[Sequence[str]] = None,
    ) -> Tuple[Optional[VisionOutput], Optional[Tensor], List[List[VisionSlotMeta]]]:
        """Pack multi-view inputs via ``encode_from_batch`` and encode via ``self.vision_model``."""
        pixels, grid_thw, slots, per_sample_slots = self.encode_from_batch(
            batch,
            pack_mode="qwen",
            obs_image_size=obs_image_size,
            use_last_frame_only=use_last_frame_only,
            camera_order=camera_order,
        )
        if pixels is None or grid_thw is None:
            return None, None, per_sample_slots

        pixels = pixels.to(device=self.device, dtype=self.dtype)
        grid_thw = grid_thw.to(device=self.device)
        merged_tokens, deepstack_embeds = self.forward_trt(pixels, grid_thw)

        counts = [int(s.merged_tokens) for s in slots]
        expected_total = sum(counts)
        if merged_tokens.shape[0] != expected_total:
            raise ValueError(
                f"Vision encoder emitted {merged_tokens.shape[0]} merged tokens, "
                f"expected {expected_total} from slot metadata"
            )
        vision_out = VisionOutput(
            merged_tokens=merged_tokens,
            slot_token_counts=counts,
            out_slots=list(slots),
            deepstack_embeds=deepstack_embeds,
        )
        return vision_out, grid_thw, per_sample_slots

    def forward_trt(self, pixel_values: Tensor, grid_thw: Tensor) -> Tuple[Tensor, Optional[List[Tensor]]]:
        """Pure-tensor entry for ONNX / TensorRT export: ``(pixel_values, grid_thw) -> (merged_tokens, deepstack_embeds)``."""
        pixels = pixel_values.to(dtype=self.dtype)
        result = self.vision_model(pixels, grid_thw=grid_thw)

        deepstack: Optional[List[Tensor]] = None
        if isinstance(result, tuple):
            merged = result[0]
            if len(result) > 1 and result[1] is not None:
                deepstack = list(result[1])
        elif hasattr(result, "pooler_output"):
            merged = result.pooler_output
            if isinstance(merged, (list, tuple)):
                merged = torch.cat(list(merged), dim=0)
            ds = getattr(result, "deepstack_features", None)
            if ds is not None:
                deepstack = list(ds)
        else:
            merged = result

        return merged, deepstack

    def to_trt_module(self) -> torch.nn.Module:
        """Return an on-demand ``nn.Module`` wrapper for ``torch.onnx.export`` / TensorRT."""
        encoder = self

        class _TrtVisionWrapper(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.vision_model = encoder.vision_model

            def forward(self, pixel_values: Tensor, grid_thw: Tensor) -> Tuple[Tensor, Optional[List[Tensor]]]:
                return encoder.forward_trt(pixel_values, grid_thw)

        return _TrtVisionWrapper()
