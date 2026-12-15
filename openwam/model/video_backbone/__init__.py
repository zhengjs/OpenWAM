"""Video backbone package for OpenWAM.

This package is the public facade; the pieces live in dedicated modules:
  - ``base``     — :class:`VideoBackbone` ABC + :class:`BlockLoopState`
  - ``registry`` — the registry dict, ``register_video_backbone`` /
                   ``build_video_backbone`` and the built-in registrations
  - one module per implementation (``wan_backbone``, ``cosmos3_backbone``,
    ``cosmos_predict25_backbone``)

Usage::

    from openwam.model.video_backbone import build_video_backbone
    backbone = build_video_backbone("wan22_ti2v_5b", cfg)

Adding a new backbone:
1. Subclass :class:`VideoBackbone` (implement prepare/run_block/finalize).
2. Register it in ``registry._register_builtins`` via
   ``register_video_backbone("name")(YourClass)``.
3. Set ``video_backbone.name: your_name`` in the model config yaml.
"""

from openwam.model.video_backbone.base import BlockLoopState, VideoBackbone
from openwam.model.video_backbone.cosmos3_backbone import Cosmos3EdgeVideoBackbone
from openwam.model.video_backbone.cosmos_predict25_backbone import CosmosPredict25VideoBackbone
from openwam.model.video_backbone.registry import (
    _VIDEO_BACKBONE_REGISTRY,
    build_video_backbone,
    register_video_backbone,
)
from openwam.model.video_backbone.wan_backbone import Wan21, Wan22Ti2v

__all__ = [
    "BlockLoopState",
    "VideoBackbone",
    "Wan22Ti2v",
    "Wan21",
    "CosmosPredict25VideoBackbone",
    "Cosmos3EdgeVideoBackbone",
    "build_video_backbone",
    "register_video_backbone",
    "_VIDEO_BACKBONE_REGISTRY",
]
