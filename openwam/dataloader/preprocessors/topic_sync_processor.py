"""Topic time synchronization: ego history interpolation at the decoded frame
timestamps (spec_data_zh.md §5, training-only).

Queries ``topics/ego_motion.parquet`` at ``frame_timestamps_ns`` — the window
``VideoDecodeProcessor`` decoded — samples the state columns, optionally
converts pose-like columns to rot6d via ``utils/poses.py``, and emits
``raw_ego_history`` ``[T_obs, D_state]``, one row per decoded frame.

Sampling fields:

- ``interp``: ``"nearest"`` (default, matches e2e canbus sync) | ``"linear"``.
  Plain columns follow it directly; rotation columns follow it too — nearest
  takes the closer row, linear runs the format's interpolator.
- ``rotation_columns``: ``{parquet column: format}``, formats from
  ``poses.ROTATION_INTERPOLATORS``.
- ``tolerance_us``: gate — if the nearest topic row is farther than this from
  a query time, the overflow policy decides (``None`` = no gate).
- ``overflow``: ``"nearest"`` (clamp to nearest row) | ``"zero_fill"`` (emit
  zeros for out-of-gate query times) | ``"error"`` (hard fail).
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from openwam.dataloader.preprocessors.base import BasePreprocessor
from openwam.dataloader.preprocessors.constant import DatasetKey
from openwam.dataloader.utils.clip_reader import ClipReader
from openwam.dataloader.utils.poses import (
    INTERP_MODES,
    ROTATION_INTERPOLATORS,
    interpolate_rows,
    quat_wxyz_to_rot6d,
    resolve_rotation_blocks,
)

__all__ = ["TopicSyncProcessor"]

_OVERFLOW_POLICIES = ("nearest", "zero_fill", "error")


def _interpolate_at(times_ns: np.ndarray, query_ns: np.ndarray, tolerance_us: Optional[int],
                    values: np.ndarray, rot_blocks: Sequence[Tuple[slice, Callable]],
                    overflow: str, interp: str,) -> np.ndarray:
    """Sample ``values`` (sorted by ``times_ns``) at ``query_ns`` -> ``[Q, D]``.

    Sampling and neighbour distances come from ``poses.interpolate_rows``; this
    only applies the tolerance gate and the overflow policy.
    """
    out, dist = interpolate_rows(times_ns, query_ns, values, interp=interp, rot_blocks=rot_blocks)

    if tolerance_us is not None:
        gate = int(tolerance_us) * 1000
        bad = dist > gate
        if bad.any():
            if overflow == "error":
                raise ValueError(
                    f"topic_sync: ego_motion gap {int(dist[bad].max()) // 1000}us exceeds "
                    f"tolerance {gate // 1000}us at {int(bad.sum())} query times"
                )
            if overflow == "zero_fill":
                out[bad] = 0.0
    return out


class TopicSyncProcessor(BasePreprocessor):
    is_training_only = True

    def __init__(
        self,
        tolerance_us: Optional[int] = None,
        overflow: str = "nearest",
        rot6d_source: Optional[str] = None,
        rot6d_source_format: str = "quat_wxyz",
        interp: str = "nearest",
        rotation_columns: Optional[Dict[str, str]] = None,
    ):
        if overflow not in _OVERFLOW_POLICIES:
            raise ValueError(f"topic_sync: unknown overflow={overflow!r}; expected {_OVERFLOW_POLICIES}")
        if interp not in INTERP_MODES:
            raise ValueError(f"topic_sync: unknown interp={interp!r}; expected {INTERP_MODES}")
        if rot6d_source is not None and rot6d_source_format != "quat_wxyz":
            raise ValueError(f"topic_sync: unsupported rot6d_source_format {rot6d_source_format!r}")
        columns = dict(rotation_columns or {})
        unknown = sorted({fmt for fmt in columns.values() if fmt not in ROTATION_INTERPOLATORS})
        if unknown:
            raise ValueError(
                f"topic_sync: unknown rotation format(s) {unknown}; "
                f"expected one of {sorted(ROTATION_INTERPOLATORS)}"
            )
        if rot6d_source is not None:
            columns.setdefault(rot6d_source, rot6d_source_format)
        self.tolerance_us = tolerance_us
        self.overflow = overflow
        # Column whose quat/6D representation is converted to rot6d (e.g. the
        # yaw quaternion block); None → passthrough float columns only.
        self.rot6d_source = rot6d_source
        self.rot6d_source_format = rot6d_source_format
        self.interp = interp
        self.rotation_columns = columns

    REQUIRED_KEYS = (DatasetKey.CLIP_URI, DatasetKey.FRAME_TIMESTAMPS_NS,)
    PRODUCED_KEYS = (DatasetKey.RAW_EGO_HISTORY,)

    def process(self, data: dict) -> dict:
        if data[DatasetKey.CLIP_URI] == "":
            raise ValueError("topic_sync: requires clip_uri (Lance index block)")
        query_ns = np.asarray(data[DatasetKey.FRAME_TIMESTAMPS_NS], dtype=np.int64).reshape(-1)
        if query_ns.size == 0:
            raise ValueError("topic_sync: empty frame_timestamps_ns (run VideoDecodeProcessor upstream)")
        if query_ns.size > 1 and not np.all(np.diff(query_ns) > 0):
            raise ValueError("topic_sync: frame_timestamps_ns must be strictly ascending")
        handle = ClipReader.instance().handle(data[DatasetKey.CLIP_URI])
        table = handle.ego_motion

        times_ns = np.asarray(table.column("timestamp_ns").to_pylist(), dtype=np.int64)
        order = np.argsort(times_ns)
        times_ns = times_ns[order]

        state_cols = [name for name in table.column_names if name != "timestamp_ns"]
        # Columns may be scalar (speed) or vector (quaternion); concatenate by width.
        widths: List[int] = []
        col_blocks = []
        for c in state_cols:
            arr = np.asarray(table.column(c).to_pylist(), dtype=np.float32)[order]
            if arr.ndim == 1:
                arr = arr[:, None]
            widths.append(arr.shape[1])
            col_blocks.append(arr)
        values = np.concatenate(col_blocks, axis=1)
        rot_blocks = resolve_rotation_blocks(state_cols, widths, self.rotation_columns)
        history = _interpolate_at(times_ns, query_ns, self.tolerance_us,
                                  values, rot_blocks,
                                  self.overflow, self.interp)

        if self.rot6d_source is not None:
            idx = state_cols.index(self.rot6d_source)
            start = sum(widths[:idx])
            width = widths[idx]
            block = quat_wxyz_to_rot6d(history[:, start : start + width])
            history = np.concatenate([history[:, :start], block, history[:, start + width :]], axis=1)

        data[DatasetKey.RAW_EGO_HISTORY] = history  # [T_obs, D_state]
        return data
