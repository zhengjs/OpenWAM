"""Abstract base interface for pluggable vision encoders.

``forward(pixel_values, grid_thw)`` intentionally uses a pure-tensor signature
so each vision encoder can be exported directly as an ONNX / TensorRT subgraph.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

import torch.nn as nn
from torch import Tensor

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

    @abstractmethod
    def forward(self, pixel_values: Tensor, grid_thw: Tensor) -> Tuple[Tensor, Optional[List[Tensor]]]:
        """Encode packed patches into ``(merged_tokens, deepstack_embeds)``."""
