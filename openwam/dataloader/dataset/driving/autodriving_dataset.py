"""Autonomous-driving (Track B) dataset over Lance sample indices (spec_data_zh.md §4.4).

``AutoDrivingDataset`` is a map-style dataset: each ``__getitem__`` resolves one
Lance row into a ``PipelineContext`` (index block + optional metadata + raw
trajectory slots + calib), then runs the configured preprocessor chain
worker-side (decode → sync → ego_state → image → prompt). Output contexts go
straight to ``contracts.collate`` — or into the iter-based mixture
(``IterMixtureDataset`` passes ``PipelineContext`` through untouched; the
Lance row already carries ``source_name`` / ``sample_weight``).

``lance`` is imported lazily: this module loads on robot-only hosts that do
not install it (no driving configs in play there). For billion-row indices the
offline iter-based path (§6.2) loads only the rank's strided plan slice; this
in-memory filtered table is the per-suite baseline reader.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch

from openwam.contracts.config_schema import PreprocessorChainConfig
from openwam.contracts.data_contract import PipelineContext
from openwam.dataloader.dataset.base_dataset import BaseDataset
from openwam.dataloader.preprocessors import PreProcessorPipeline
from openwam.dataloader.utils.driving_stats import load_dataset_statistics
from openwam.dataloader.preprocessors.constant import DatasetKey

logger = logging.getLogger(__name__)

__all__ = ["AutoDrivingDataset"]

_PROJECT_COLS = [
    "sample_id",
    "clip_uri",
    "anchor_timestamp_us",
    "cam_frame_offsets",
    "nav_instruction",
    "cot_text",
    "scene_tags",
    "sample_weight",
    "gt_future_traj_ego",
    "valid_mask",
]

#: Columns only SOME indices carry (lane-change state machine, e2e P7). Projected
#: when present in the Lance schema; absent ones simply stay out of the chain dict
#: and the lane-change processor degrades to its NORMAL default.
_OPTIONAL_COLS = [
    DatasetKey.FSM_ACTION,
    DatasetKey.LANE_CHANGE_DIRECTION,
]


def _as_tensor(value):
    """Chain value → contract tensor; ``None`` stays ``None`` (stage absent)."""
    if value is None or isinstance(value, torch.Tensor):
        return value
    return torch.as_tensor(np.asarray(value))


@lru_cache(maxsize=64)
def _load_calib(clip_uri: str) -> str:
    """Per-process calib cache keyed by clip dir (spec §4.4); returns the JSON
    string so the cached value is immutable."""
    return (Path(clip_uri) / "calib.json").read_text(encoding="utf-8")


@lru_cache(maxsize=64)
def _load_metadata(clip_uri: str) -> Optional[str]:
    """Per-process optional metadata.json cache keyed by clip dir."""
    path = Path(clip_uri) / "metadata.json"
    return path.read_text(encoding="utf-8") if path.is_file() else None


class AutoDrivingDataset(BaseDataset):
    """One ``<dataset_name>.lance`` index; samples are Lance rows + raw clips.

    On-disk layout produced by ``utils/ingest.build_driving_index`` (one index
    row per (clip, anchor); heavy media stays in the clip dir, the index holds
    only per-sample lookup columns)::

        <dataset_dir>/                              # storage_root
        ├── lance_indices/
        │   └── <dataset_name>.lance                # this dataset's URI
        ├── dataset_statistics.json                 # {"mode", "ego_state"/"trajectory":
        │                                           #  {min,max,q01,q99,mean,std},
        │                                           #  "T_hist","D_state","T_pred","D_action"}
        └── raw_clips/
            └── <clip_id>/                          # each ``clip_uri`` row value points here
                ├── cams/
                │   ├── cam_front.mp4               # one H.264 mp4 per camera; frame PTS (ns)
                │   └── ...                         # IS the frame's exposure timestamp
                ├── topics/
                │   ├── ego_motion.parquet          # timestamp_ns + ego state columns (speed,
                │   │                               #  yaw_rate, yaw_quat, ...) concatenated
                │   │                               #  in schema order → ego state vector
                │   ├── localization.parquet        # timestamp_ns, x, y, yaw (world frame)
                │   └── navigation.parquet          # timestamp_ns, instruction[, cot_text]
                └── calib.json                      # {"cameras": {cam: {"intrinsics": 3x3,
                                                    #   "distortion": [k1,k2,p1,p2,k3],
                                                    #   "extrinsics": 4x4}}}

    One index row (fixed schema, spec_data_zh.md §4.3)::

        sample_id           "clipA_1700000000000000000"    # "<clip_id>_<anchor_ns>"
        clip_uri            "/abs/path/raw_clips/clipA"
        anchor_timestamp_us 170000000000000                # int64 microseconds
        cam_frame_offsets   {"cam_front": [12], "cam_rear": [12]}   # struct<cam: list<int64>>;
                            ONLY the current keyframe index per camera — the observation/
                            history window is derived downstream by
                            ``VideoDecodeProcessor.history_offsets``. Lance has no Map
                            type, so it is a fixed-camera-set struct; readers do
                            ``dict(row)`` and also tolerate the map form.
        nav_instruction     "merge onto the highway"       # "" when absent
        cot_text            "check mirrors..." | None
        scene_tags          ["urban"]
        sample_weight       1.0
        gt_future_traj_ego  [T_pred * 3] float32 — flattened [T_pred, 3] (dx, dy, dyaw)
                            in the anchor's ego frame
        valid_mask          [T_pred] int8 (0 = step beyond the localization horizon)

    Args:
        lance_uri:      Path to the ``.lance`` dataset (or ``dataset_dir`` +
                        ``dataset_name`` via ``from_config``).
        stats_path:     ``dataset_statistics.json`` (drives ``D_action``/``T_pred``).
        preprocessor_chain: chain config run per sample in ``__getitem__``.
        scene_tags:     keep rows whose ``scene_tags`` contain ANY of these.
        name:           ``source_name`` stamped on every sample.
    """

    def __init__(
        self,
        lance_uri: str,
        stats_path: str,
        preprocessor_chain: Optional[PreprocessorChainConfig] = None,
        scene_tags: Optional[Sequence[str]] = None,
        name: str = "lance_clip",
    ):
        import lance  # lazy: robot-only hosts never install it

        self._name = name
        self._stats_path = str(stats_path)
        self._lance_dataset = lance.dataset(lance_uri)
        schema_names = set(self._lance_dataset.schema.names)
        optional_cols = [col for col in _OPTIONAL_COLS if col in schema_names]
        self._table = self._lance_dataset.to_table(columns=_PROJECT_COLS + optional_cols)

        if scene_tags:
            wanted = set(scene_tags)

            def _keep(tags) -> bool:
                return bool(wanted.intersection(tags or []))

            mask = [_keep(t) for t in self._table.column("scene_tags").to_pylist()]
            if not any(mask):
                raise ValueError(f"AutoDrivingDataset({name}: scene_tags filter {sorted(wanted)} matches no rows")
            self._table = self._table.filter(np.asarray(mask))

        self._stats = load_dataset_statistics(stats_path)
        self._t_pred = self._stats["T_pred"]
        self._d_action = self._stats["D_action"]
        gt_width = len(self._table.column("gt_future_traj_ego")[0].as_py())
        if gt_width != self._t_pred * self._d_action:
            raise ValueError(
                f"AutoDrivingDataset({name}): gt_future_traj_ego width {gt_width} != "
                f"T_pred*D_action {self._t_pred}*{self._d_action} from {stats_path}"
            )
        self._chain = (
            PreProcessorPipeline.from_config(preprocessor_chain) if preprocessor_chain else None
        )

    def __len__(self) -> int:
        return self._table.num_rows

    def __getitem__(self, idx: int) -> PipelineContext:
        row = self._table.slice(int(idx), 1).to_pylist()[0]
        data = self._row_to_data(row)
        if self._chain is not None:
            data = self._chain.process(data)
        return self._assemble_context(data)

    def _row_to_data(self, row: dict) -> dict:
        """Lance row → the chain's initial dict (index keys + raw slots)."""
        return {
            DatasetKey.SAMPLE_ID: row[DatasetKey.SAMPLE_ID],
            DatasetKey.CLIP_URI: row[DatasetKey.CLIP_URI],
            DatasetKey.ANCHOR_TIMESTAMP_US: row[DatasetKey.ANCHOR_TIMESTAMP_US],
            DatasetKey.CAM_FRAME_OFFSETS: dict(row[DatasetKey.CAM_FRAME_OFFSETS] or {}),
            DatasetKey.SOURCE_NAME: self._name,
            DatasetKey.NAV_INSTRUCTION: row[DatasetKey.NAV_INSTRUCTION] or "",
            DatasetKey.COT_TEXT: row[DatasetKey.COT_TEXT],
            DatasetKey.SCENE_TAGS: list(row[DatasetKey.SCENE_TAGS] or []),
            DatasetKey.SAMPLE_WEIGHT: float(row[DatasetKey.SAMPLE_WEIGHT] or 1.0),
            DatasetKey.CALIB: json.loads(_load_calib(row[DatasetKey.CLIP_URI])),
            DatasetKey.CLIP_METADATA: (
                json.loads(meta_str) if (meta_str := _load_metadata(row[DatasetKey.CLIP_URI])) else None
            ),
            DatasetKey.RAW_GT_TRAJECTORY: np.asarray(row["gt_future_traj_ego"], dtype=np.float32).reshape(
                self._t_pred, self._d_action
            ),
            DatasetKey.RAW_TRAJECTORY_VALID_MASK: np.asarray(row["valid_mask"], dtype=np.int8),
            # Optional columns: None when the index does not carry them.
            DatasetKey.FSM_ACTION: row.get(DatasetKey.FSM_ACTION),
            DatasetKey.LANE_CHANGE_DIRECTION: row.get(DatasetKey.LANE_CHANGE_DIRECTION),
        }

    @staticmethod
    def _assemble_context(data: dict) -> PipelineContext:
        """Chain output dict → the model-boundary contract. Missing required
        processed keys are a hard error (never a silent None downstream)."""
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
            # e2e control channels (P3): physical units, absent without the stage.
            gt_future_alon=_as_tensor(data.get(DatasetKey.FUTURE_TRAJECTORY_ALON)),
            gt_future_dyaw=_as_tensor(data.get(DatasetKey.FUTURE_TRAJECTORY_DYAW)),
            gt_future_trajectory=_as_tensor(data.get(DatasetKey.FUTURE_TRAJECTORY)),
            gt_future_vxvy=_as_tensor(data.get(DatasetKey.FUTURE_TRAJECTORY_VXVY)),
            ego_current_state=_as_tensor(data.get(DatasetKey.EGO_CURRENT_STATE)),
            obstacles_3d=_as_tensor(data.get(DatasetKey.OBSTACLES_3D)),
            obstacles_mask=_as_tensor(data.get(DatasetKey.OBSTACLES_MASK)),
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
    def from_config(cls, config, split: str = "train") -> "AutoDrivingDataset":
        from openwam.dataloader.utils import get_cfg

        lance_uri = get_cfg(config, "lance_uri", None)
        if lance_uri is None:
            lance_uri = str(
                Path(get_cfg(config, "dataset_dir"))
                / "lance_indices"
                / f"{get_cfg(config, 'dataset_name')}.lance"
            )
        chain_cfg = None
        if get_cfg(config, "preprocessor_chain", None) is not None:
            chain_cfg = PreprocessorChainConfig(**dict(get_cfg(config, "preprocessor_chain")))
        return cls(
            lance_uri=lance_uri,
            stats_path=get_cfg(config, "stats_path"),
            preprocessor_chain=chain_cfg,
            scene_tags=get_cfg(config, "scene_tags", None),
            name=get_cfg(config, "dataset_name", "lance_clip"),
        )
