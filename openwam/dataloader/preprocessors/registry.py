"""Preprocessor registry (spec_data_zh.md §5).

Same decorator + ``from_config`` discipline as ``dataloader/dataset/registry.py``
(D1: registries are the instantiation path — no builders).

Registry keys ARE the class names: a chain entry reads ``- name:
TrajectoryProcessor`` in YAML and ``ProcessorSpec(name="TrajectoryProcessor")``
in code, so config <-> class lookups need no translation table and a key can
never drift away from the class it builds.
"""

from __future__ import annotations

from typing import Dict, List, Type

from openwam.contracts.config_schema import PreprocessorChainConfig
from openwam.dataloader.preprocessors.base import BasePreprocessor
from openwam.dataloader.utils import get_cfg

PREPROCESSOR_REGISTRY: Dict[str, Type[BasePreprocessor]] = {}


def register_preprocessor(name: str):
    """Decorator registering a preprocessor class under ``name``.

    Built-ins register under their own class name (see ``_register_builtins``);
    the explicit key stays available for out-of-tree processors.
    """

    def wrapper(cls):
        PREPROCESSOR_REGISTRY[name] = cls
        return cls

    return wrapper


def build_preprocessor_chain(
    cfg: PreprocessorChainConfig,
    *,
    training: bool = True,
) -> List[BasePreprocessor]:
    """Instantiate the configured chain in order.

    ``training=False`` filters out ``is_training_only=True`` stages (inference
    runs ego_state + image + prompt only, spec §5 dual mode).
    """
    out: List[BasePreprocessor] = []
    for spec in cfg.chain:
        name = spec.name
        if name not in PREPROCESSOR_REGISTRY:
            raise ValueError(
                f"Unknown preprocessor {name!r}. Available: {list(PREPROCESSOR_REGISTRY)}"
            )
        proc = PREPROCESSOR_REGISTRY[name](**dict(spec.kwargs))
        if proc.is_training_only and not training:
            continue
        proc.training = bool(training)  # randomization is training-only
        out.append(proc)
    return out


def list_registered_preprocessors() -> List[str]:
    return sorted(PREPROCESSOR_REGISTRY.keys())


def _register_builtins() -> None:
    from openwam.dataloader.preprocessors.ego_state_processor import EgoStateProcessor
    from openwam.dataloader.preprocessors.image_preprocess_processor import ImagePreprocessProcessor
    from openwam.dataloader.preprocessors.lane_change_processor import LaneChangeProcessor
    from openwam.dataloader.preprocessors.multiview_image_processor import MultiViewImageProcessor
    from openwam.dataloader.preprocessors.navigation_geometry_processor import NavigationGeometryProcessor
    from openwam.dataloader.preprocessors.navigation_text_processor import NavigationTextProcessor
    from openwam.dataloader.preprocessors.obstacle_processor import ObstacleProcessor
    from openwam.dataloader.preprocessors.prompt_template_processor import PromptTemplateProcessor
    from openwam.dataloader.preprocessors.prompt_text_processor import PromptTextProcessor
    from openwam.dataloader.preprocessors.static_elem_processor import StaticElemProcessor
    from openwam.dataloader.preprocessors.topic_sync_processor import TopicSyncProcessor
    from openwam.dataloader.preprocessors.trajectory_processor import TrajectoryProcessor
    from openwam.dataloader.preprocessors.vision_grid_processor import VisionGridProcessor
    from openwam.dataloader.preprocessors.vla_prompt_processor import VLAPromptTokenizeProcessor
    from openwam.dataloader.preprocessors.video_decode_processor import VideoDecodeProcessor

    # Keyed by class name, so the registry and the chain configs read the same.
    for cls in (
        EgoStateProcessor,
        ImagePreprocessProcessor,
        LaneChangeProcessor,
        MultiViewImageProcessor,
        NavigationGeometryProcessor,
        NavigationTextProcessor,
        ObstacleProcessor,
        PromptTemplateProcessor,
        PromptTextProcessor,
        StaticElemProcessor,
        TopicSyncProcessor,
        TrajectoryProcessor,
        VLAPromptTokenizeProcessor,
        VideoDecodeProcessor,
        VisionGridProcessor,
    ):
        register_preprocessor(cls.__name__)(cls)


_register_builtins()
