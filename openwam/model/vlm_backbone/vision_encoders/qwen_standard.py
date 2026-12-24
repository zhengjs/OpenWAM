"""Standard Qwen-family vision encoder adapter implementing ``BaseVisionEncoder``."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from openwam.model.vlm_backbone.vision_encoders.base import BaseVisionEncoder
from openwam.model.vlm_backbone.vision_encoders.multiview_mixin import MultiViewPackingMixin
from openwam.model.vlm_backbone.vision_encoders.registry import register_vision_encoder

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

    def forward(self, pixel_values: Tensor, grid_thw: Tensor) -> Tuple[Tensor, Optional[List[Tensor]]]:
        """Pure-tensor forward: ``(pixel_values, grid_thw) -> (merged_tokens, deepstack_embeds)``."""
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
