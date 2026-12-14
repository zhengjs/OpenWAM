"""Composable preprocessor chain over a plain dict (spec_data_zh.md §5).

Contract:
- ``BasePreprocessor.process`` mutates and returns one free-form ``dict`` —
  the chain's private transport (index keys, raw decoded slots, intermediates).
  ``PipelineContext`` (the model-boundary product) is assembled by the DATASET
  layer after the chain, never passed through it. ``is_training_only=True``
  marks processors that run only on the training path (decode / sync); the
  inference pipeline filters them out and rebuilds from the checkpoint-frozen
  config.
- Dependencies between processors are DECLARED: ``REQUIRED_KEYS`` lists the
  dict keys a processor reads that earlier stages (or the dataset) must have
  produced. ``PreProcessorPipeline`` checks each declaration against the
  accumulated upstream keys at construction time — a broken chain (missing
  stage, typo'd key) fails there instead of as a silent ``None`` three
  processors later.
- Consumed keys are removed (``data.pop(key)``): a downstream processor can
  never read stale raw data.

Ordering IS the contract (e.g. decode → sync → ego_state → image → prompt).
"""

from __future__ import annotations

from typing import List, Optional

from openwam.contracts.config_schema import PreprocessorChainConfig
from openwam.dataloader.preprocessors.constant import DatasetKey


__all__ = ["BasePreprocessor", "PreProcessorPipeline"]


class BasePreprocessor:
    """One link of the preprocessor chain: ``data -> data`` (plain dicts)."""

    #: True → skipped by the inference-time pipeline (training-only stages).
    is_training_only: bool = False

    #: Dict keys this processor READS that must exist when it runs (produced
    #: by the dataset layer or an upstream processor). Declared so the
    #: pipeline can validate the chain composition at construction.
    REQUIRED_KEYS: tuple = ()

    #: Groups of ALTERNATIVE inputs: for every inner tuple at least ONE key must
    #: be available when the processor runs (any-of). Used by stages that accept
    #: two upstream shapes, e.g. ``multiview_image`` reads ``processed_images``
    #: (P2 geometry) or falls back to ``raw_images``.
    REQUIRED_ANY_KEYS: tuple = ()

    #: Dict keys this processor WRITES (advertised to downstream stages).
    PRODUCED_KEYS: tuple = ()
    # (constants for every key live in ``preprocessors/constant.py::DatasetKey``)

    #: Build/run mode, stamped by the registry and by ``process``. Processors
    #: that randomize (prompt segment shuffle / dropout, lane-change
    #: augmentation) must only do so when this is True.
    training: bool = True

    def process(self, data: dict) -> dict:
        raise NotImplementedError

    def __call__(self, data: dict) -> dict:
        return self.process(data)


class PreProcessorPipeline:
    """Ordered chain of preprocessors over a single ``dict``."""

    def __init__(self, preprocessors: Optional[List[BasePreprocessor]] = None):
        self.preprocessors: List[BasePreprocessor] = list(preprocessors or [])
        self._validate_chain()

    def _validate_chain(self) -> None:
        """Walk the chain accumulating known keys; every REQUIRED_KEYS entry
        must be available by the time its processor runs. Dataset-seeded keys
        (see :meth:`known_dataset_keys`) start the accumulator."""
        known: set = set(self.known_dataset_keys())
        for proc in self.preprocessors:
            missing = [key for key in proc.REQUIRED_KEYS if key not in known]
            if missing:
                names = [type(p).__name__ for p in self.preprocessors]
                raise ValueError(
                    f"Preprocessor chain error: {type(proc).__name__} requires "
                    f"key(s) {missing} that no upstream stage produces "
                    f"(chain: {names}); add/fix the producing stage or correct "
                    f"the declared REQUIRED_KEYS."
                )
            for group in getattr(proc, "REQUIRED_ANY_KEYS", ()):
                if not any(key in known for key in group):
                    names = [type(p).__name__ for p in self.preprocessors]
                    raise ValueError(
                        f"Preprocessor chain error: {type(proc).__name__} requires "
                        f"at least one of key(s) {list(group)} that no upstream "
                        f"stage produces (chain: {names}); add/fix the producing "
                        f"stage or correct the declared REQUIRED_ANY_KEYS."
                    )
            known.update(proc.PRODUCED_KEYS)

    @staticmethod
    def known_dataset_keys() -> tuple:
        """Keys the dataset layer seeds into the dict before the chain runs
        (index metadata + raw slots). Processors may declare any of these in
        ``REQUIRED_KEYS``; chain validation treats them as always available."""
        return (
            DatasetKey.SAMPLE_ID, DatasetKey.CLIP_URI, DatasetKey.ANCHOR_TIMESTAMP_US,
            DatasetKey.CAM_FRAME_OFFSETS, DatasetKey.SOURCE_NAME,
            DatasetKey.NAV_INSTRUCTION, DatasetKey.COT_TEXT, DatasetKey.SCENE_TAGS,
            DatasetKey.SAMPLE_WEIGHT, DatasetKey.CALIB, DatasetKey.VIDEO_MASK,
            DatasetKey.RAW_IMAGES, DatasetKey.RAW_EGO_HISTORY,
            DatasetKey.FRAME_TIMESTAMPS_NS, DatasetKey.RAW_GT_TRAJECTORY,
            DatasetKey.RAW_TRAJECTORY_VALID_MASK,
            # Optional index columns: absent rows seed ``None`` (the consuming
            # stage degrades), so they count as available for chain validation.
            DatasetKey.FSM_ACTION, DatasetKey.LANE_CHANGE_DIRECTION,
        )

    @classmethod
    def from_config(
        cls,
        cfg: PreprocessorChainConfig,
        *,
        training: bool = True,
    ) -> "PreProcessorPipeline":
        """Build the chain from config via the registry; ``training=False``
        drops ``is_training_only`` stages (inference path, spec §5 dual mode)."""
        from openwam.dataloader.preprocessors.registry import build_preprocessor_chain

        return cls(build_preprocessor_chain(cfg, training=training))

    def process(self, data: dict, *, training: bool = True) -> dict:
        for proc in self.preprocessors:
            if proc.is_training_only and not training:
                continue
            proc.training = training
            data = proc.process(data)
        return data

    def __call__(self, data: dict, **kwargs) -> dict:
        return self.process(data, **kwargs)

    def __len__(self) -> int:
        return len(self.preprocessors)
