"""Abstract base interface for pluggable vision encoders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import torch.nn as nn

from openwam.model.vlm_backbone.vision_types import (
    MultiViewVisionBatch,
    VisionOutput,
    VisionSlotMeta,
)

__all__ = ["BaseVisionEncoder"]


class BaseVisionEncoder(nn.Module, ABC):
    """Contract between multi-view vision packing and downstream language models."""

    @property
    @abstractmethod
    def patch_size(self) -> int:
        """Spatial patch edge in pixels."""

    @property
    @abstractmethod
    def temporal_patch_size(self) -> int:
        """Number of frames folded into one temporal patch."""

    @property
    @abstractmethod
    def spatial_merge_size(self) -> int:
        """Spatial token merge factor applied after the vision blocks."""

    @property
    @abstractmethod
    def out_hidden_size(self) -> int:
        """Channel width of emitted visual tokens."""

    def output_slots(self, batch: MultiViewVisionBatch) -> List[List[VisionSlotMeta]]:
        """Per-sample output slots emitted by :meth:`forward`."""
        return batch.per_sample_slots

    @abstractmethod
    def forward(self, batch: MultiViewVisionBatch) -> VisionOutput:
        """Encode packed multi-view pixels into merged visual tokens."""
