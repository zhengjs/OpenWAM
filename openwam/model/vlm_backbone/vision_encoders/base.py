"""Abstract base interface for pluggable vision encoders.

``BaseVisionEncoder`` is a lightweight non-``nn.Module`` protocol whose
``forward(batch, ...)`` entry point connects multi-view packing to downstream
language models without duplicating ``vision_model`` parameters in ``BaseVLA``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Sequence, Tuple

from torch import Tensor

from openwam.contracts.data_contract import ModelInputBatch
from openwam.model.vlm_backbone.vision_types import VisionOutput, VisionSlotMeta

__all__ = ["BaseVisionEncoder"]


class BaseVisionEncoder(ABC):
    """Contract between multi-view vision inputs and downstream language models."""

    @property
    @abstractmethod
    def patch_size(self) -> int:
        """Spatial patch edge in pixels."""

    @property
    def temporal_patch_size(self) -> int:
        """Number of frames folded into one temporal patch."""
        return 1

    @property
    def spatial_merge_size(self) -> int:
        """Spatial token merge factor applied after the vision blocks."""
        return 1

    @property
    @abstractmethod
    def out_hidden_size(self) -> int:
        """Channel width of emitted visual tokens."""

    @abstractmethod
    def forward(
        self,
        batch: ModelInputBatch,
        *,
        obs_image_size: Optional[Sequence[int]] = None,
        use_last_frame_only: bool = False,
        camera_order: Optional[Sequence[str]] = None,
    ) -> Tuple[Optional[VisionOutput], Optional[Tensor], List[List[VisionSlotMeta]]]:
        """Encode vision inputs from a ``ModelInputBatch``.

        Returns ``(vision_output, grid_thw, per_sample_slots)``. Encoders that
        do not use Qwen-style ``grid_thw`` may return ``None`` for ``grid_thw``.
        When the batch carries no vision tensors, returns
        ``(None, None, [[] for _ in range(B)])``.
        """
