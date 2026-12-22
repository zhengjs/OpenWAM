"""Registry for pluggable vision encoders."""

from __future__ import annotations

from typing import Any, Dict, Type

from openwam.model.vlm_backbone.vision_encoders.base import BaseVisionEncoder

VISION_ENCODER_REGISTRY: Dict[str, Type[BaseVisionEncoder]] = {}


def register_vision_encoder(name: str):
    """Register a :class:`BaseVisionEncoder` subclass under ``name``."""

    def _wrap(cls: Type[BaseVisionEncoder]) -> Type[BaseVisionEncoder]:
        if name in VISION_ENCODER_REGISTRY:
            raise ValueError(f"Vision encoder '{name}' is already registered")
        VISION_ENCODER_REGISTRY[name] = cls
        return cls

    return _wrap


def build_vision_encoder(name: str, **kwargs: Any) -> BaseVisionEncoder:
    """Instantiate a registered vision encoder by name."""
    if name not in VISION_ENCODER_REGISTRY:
        available = ", ".join(sorted(VISION_ENCODER_REGISTRY)) or "(none)"
        raise KeyError(f"Unknown vision encoder '{name}'. Available: {available}")
    return VISION_ENCODER_REGISTRY[name](**kwargs)

