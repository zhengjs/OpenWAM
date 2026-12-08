"""Dummy autonomous-driving dataset (Track B debug): synthetic index rows in
memory + the SAME on-disk clip layout as the real suite — no ``lance`` needed.

``DummyDrivingDataset`` mirrors :class:`~openwam.dataloader.dataset.driving.autodriving_dataset.AutoDrivingDataset`
field-for-field (sample_id / clip_uri / anchor / cam_frame_offsets / nav /
cot / scene_tags / sample_weight / raw_gt_trajectory + mask, then the same
preprocessor chain), but the "index" is synthesized deterministically over a
synthetic clip built by ``utils/synthetic_clip.build_synthetic_clip``. This is
the debugging twin of the real reader: everything downstream (collate, model
bridge, trainer) cannot tell them apart, while the data layer needs no lance
package and no real ingest. Use via registry type ``dummy_clip``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from openwam.contracts.config_schema import PreprocessorChainConfig
from openwam.contracts.data_contract import PipelineContext
from openwam.dataloader.dataset import BaseDataset
from openwam.dataloader.preprocessors import PreProcessorPipeline
from openwam.dataloader.utils.driving_stats import load_dataset_statistics
from openwam.dataloader.preprocessors.constant import DatasetKey

logger = logging.getLogger(__name__)

__all__ = ["DummyDrivingDataset"]


class DummyDrivingDataset(BaseDataset):
    """In-memory synthetic index over one generated clip (see module docstring).

    Args:
        dataset_dir:        storage root; auto-generates ``raw_clips/clipA`` +
                            ``dataset_statistics.json`` when missing.
        stats_path:         ``dataset_statistics.json`` (T_hist/T_pred/D_state/D_action).
        preprocessor_chain: chain config run per sample in ``__getitem__``.
        num_samples:        synthetic index rows (all pointing at the one clip,
                            anchors spread deterministically across the clip).
        scene_tags:         tag list stamped on every row (kept for config parity).
        name:               ``source_name`` stamped on every sample.
    """

    def __init__(
        self,
        dataset_dir: str,
        stats_path: str,
        preprocessor_chain: Optional[PreprocessorChainConfig] = None,
        num_samples: int = 4,
        scene_tags: Optional[Sequence[str]] = None,
        name: str = "dummy_clip",
    ):
        from openwam.dataloader.utils.synthetic_clip import build_synthetic_clip, write_dummy_stats

        self._name = name
        self._root = Path(dataset_dir)
        self._stats_path = str(stats_path)
        if not (self._root / "raw_clips").is_dir():
            logger.info("[dummy_clip] generating synthetic storage at %s", self._root)
            build_synthetic_clip(self._root)
        if not Path(self._stats_path).is_file():
            logger.info("[dummy_clip] generating dataset_statistics.json at %s", self._stats_path)
            if Path(self._stats_path).resolve().parent == self._root.resolve():
                write_dummy_stats(self._root)
            else:
                write_dummy_stats(Path(self._stats_path).parent)

        self._stats = load_dataset_statistics(stats_path)
        self._t_pred = self._stats["T_pred"]
        self._d_action = self._stats["D_action"]

        self._rows = self._synthesize_rows(int(num_samples), list(scene_tags or []))
        self._chain = (
            PreProcessorPipeline.from_config(preprocessor_chain) if preprocessor_chain else None
        )

    # -- index synthesis -----------------------------------------------------

    def _synthesize_rows(self, num_samples: int, scene_tags: List[str]) -> List[dict]:
        """Rows matching the real ingest schema (tools/ingest_lance.py:268),
        anchors spread over the clip with room for T_obs history and T_pred."""
        clip_uri = str(self._root / "raw_clips" / "clipA")
        # The synthetic clip's timeline: probe it once for the real PTS grid.
        from openwam.dataloader.utils.clip_reader import ClipHandle

        handle = ClipHandle(clip_uri)
        ts_ns = handle.frame_timestamps_ns("cam_front")
        t0_us = int(ts_ns[0]) // 1000
        step_us = int((ts_ns[1] - ts_ns[0]) // 1000)

        rows = []
        for i in range(num_samples):
            anchor_us = t0_us + step_us * (6 + 8 * i) + 500
            offsets = {cam: [6 + 8 * i + k for k in range(5)] for cam in ("cam_front", "cam_left", "cam_rear")}
            rows.append({
                "sample_id": f"dummy_{i:04d}",
                "clip_uri": clip_uri,
                "anchor_timestamp_us": anchor_us,
                "cam_frame_offsets": offsets,
                "nav_instruction": "go straight",
                "cot_text": "",
                "scene_tags": scene_tags,
                "sample_weight": 1.0,
                "gt_future_traj_ego": np.zeros((self._t_pred * self._d_action,), dtype=np.float32),
                "valid_mask": np.ones((self._t_pred,), dtype=np.int8),
            })
        return rows

    # -- BaseDataset ----------------------------------------------------------

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> PipelineContext:
        data = self._row_to_data(self._rows[int(idx)])
        if self._chain is not None:
            data = self._chain.process(data)
        return self._assemble_context(data)

    def _row_to_data(self, row: dict) -> dict:
        """Synthetic row → the chain's initial dict (same keys as the real
        Lance row; AutoDrivingDataset._row_to_data is the production twin)."""
        return {
            DatasetKey.SAMPLE_ID: row[DatasetKey.SAMPLE_ID],
            DatasetKey.CLIP_URI: row[DatasetKey.CLIP_URI],
            DatasetKey.ANCHOR_TIMESTAMP_US: row[DatasetKey.ANCHOR_TIMESTAMP_US],
            DatasetKey.CAM_FRAME_OFFSETS: dict(row[DatasetKey.CAM_FRAME_OFFSETS]),
            DatasetKey.SOURCE_NAME: self._name,
            DatasetKey.NAV_INSTRUCTION: row[DatasetKey.NAV_INSTRUCTION],
            DatasetKey.COT_TEXT: row[DatasetKey.COT_TEXT],
            DatasetKey.SCENE_TAGS: list(row[DatasetKey.SCENE_TAGS]),
            DatasetKey.SAMPLE_WEIGHT: float(row[DatasetKey.SAMPLE_WEIGHT]),
            DatasetKey.CALIB: json.loads((Path(row[DatasetKey.CLIP_URI]) / "calib.json").read_text(encoding="utf-8")),
            DatasetKey.RAW_GT_TRAJECTORY: np.asarray(row["gt_future_traj_ego"], dtype=np.float32).reshape(
                self._t_pred, self._d_action
            ),
            DatasetKey.RAW_TRAJECTORY_VALID_MASK: np.asarray(row["valid_mask"], dtype=np.int8),
        }

    @staticmethod
    def _assemble_context(data: dict) -> PipelineContext:
        """Chain output dict → the model-boundary contract (production twin:
        AutoDrivingDataset._assemble_context)."""
        return PipelineContext(
            sample_id=data[DatasetKey.SAMPLE_ID],
            source_name=data[DatasetKey.SOURCE_NAME],
            sample_weight=data.get(DatasetKey.SAMPLE_WEIGHT, 1.0),
            pixel_values=data.get(DatasetKey.PIXEL_VALUES),
            pixel_values_by_cam=data.get(DatasetKey.PIXEL_VALUES_BY_CAM),
            image_grid_thw=data.get(DatasetKey.IMAGE_GRID_THW),
            video_mask=data.get(DatasetKey.VIDEO_MASK),
            prompt=data.get(DatasetKey.PROMPT),
            input_ids=data.get(DatasetKey.INPUT_IDS),
            attention_mask=data.get(DatasetKey.ATTENTION_MASK),
            vlm_labels=data.get(DatasetKey.VLM_LABELS),
            ego_state_tensor=data.get(DatasetKey.EGO_STATE_TENSOR),
            ego_state_mask=data.get(DatasetKey.EGO_STATE_MASK),
            gt_trajectory_norm=data.get(DatasetKey.GT_TRAJECTORY_NORM),
            trajectory_mask=data.get(DatasetKey.TRAJECTORY_MASK),
        )

    @property
    def action_dim(self) -> int:
        return self._d_action

    @property
    def normalization_stats(self) -> Optional[dict]:
        return None

    @property
    def stats_path(self) -> str:
        return self._stats_path

    @property
    def names(self) -> List[str]:
        return [self._name]

    @classmethod
    def from_config(cls, config, split: str = "train") -> "DummyDrivingDataset":
        from openwam.dataloader.utils import get_cfg

        chain_cfg = None
        if get_cfg(config, "preprocessor_chain", None) is not None:
            chain_cfg = PreprocessorChainConfig(**dict(get_cfg(config, "preprocessor_chain")))
        return cls(
            dataset_dir=get_cfg(config, "dataset_dir"),
            stats_path=get_cfg(config, "stats_path"),
            preprocessor_chain=chain_cfg,
            num_samples=int(get_cfg(config, "num_samples", 4)),
            scene_tags=get_cfg(config, "scene_tags", None),
            name=get_cfg(config, "dataset_name", "dummy_clip"),
        )
