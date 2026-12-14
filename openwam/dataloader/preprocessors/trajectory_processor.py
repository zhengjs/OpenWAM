"""Runtime trajectory processor (e2e P3 ``TrajectoryProcessor``).

Builds every ego-trajectory supervision channel AT SAMPLE TIME from the clip's
``topics/localization.parquet`` (world poses) and ``topics/ego_motion.parquet``
(speed / yaw rate / optional acceleration), on a NOMINAL time grid anchored at
the sample timestamp:

    grid = [anchor - past_len*dt, ..., anchor, ..., anchor + future_len*dt]

Sampling policy mirrors e2e: **nearest-neighbour lookup + a
``timestamp_diff_threshold`` gate, never interpolation** — the aligner's job is
faithful sampling, and pose / yaw / speed / acceleration cannot be interpolated
consistently (yaw wraps, and interpolating position breaks the differential
consistency with speed).

The xy / yaw / validity channels reuse ``utils.ingest.gt_future_traj_ego``
verbatim, so the runtime trajectory is bit-compatible with the Lance
precomputed ``gt_future_traj_ego`` column (the parity baseline) and with
``dataset_statistics.json``'s ``trajectory`` block.

Channel semantics (e2e):
  * ``v_lon`` is a SPEED (magnitude), not a signed longitudinal component;
  * ``dyaw`` is the RAW yaw rate (passed through, because ``kappa * v`` cannot
    recover it at low speed where ``kappa = yaw_rate / max(1, |v|)`` is clamped);
  * ``FUTURE_TRAJECTORY_KAPPA`` is scaled by ``kappa_upsample_ratio`` (the e2e
    internal 1/10 storage convention); the 18-column smoothed block keeps the
    raw rad/m value;
  * ``SMOOTHED_EGO_FUTURE`` follows the e2e canE path: raw measurements with
    zero-filled ``dkappa`` / ``jerk`` (no C++ smoother is involved).

Stage-6 consistency check: ``(a_lon, dyaw)`` is rolled out with
``utils/kinematics.integrate_state`` — the same operator the model head uses at
inference — and compared against the GT xy at the configured horizons (FDE).
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import numpy as np

from openwam.dataloader.preprocessors.base import BasePreprocessor
from openwam.dataloader.preprocessors.constant import DatasetKey
from openwam.dataloader.utils.clip_reader import ClipReader
from openwam.dataloader.utils.driving_stats import load_dataset_statistics
from openwam.dataloader.utils.ingest import gt_future_traj_ego
from openwam.dataloader.utils.kinematics import integrate_state

logger = logging.getLogger(__name__)

__all__ = ["TrajectoryProcessor"]

_OVERFLOW_POLICIES = ("mask", "zero_fill", "nearest", "error")
_ACCEL_SOURCES = ("auto", "column", "diff")
_FDE_POLICIES = ("off", "warn", "drop")

# e2e SMOOTHED_EGO_FUTURE column order (18 columns).
_SMOOTHED_COLUMNS = (
    "x", "y", "l", "w", "theta", "vx", "vy", "ax", "ay",
    "kappa", "v_lon", "a_lon", "dkappa", "jerk",
    "d2front", "d2rear", "d2left", "d2right",
)


def _nearest_rows(times_ns: np.ndarray, query_ns: np.ndarray):
    """True nearest row per query → ``(indices, |distance| in ns)``."""
    if len(times_ns) == 1:
        idx = np.zeros(len(query_ns), dtype=np.int64)
    else:
        pos = np.clip(np.searchsorted(times_ns, query_ns), 1, len(times_ns) - 1)
        left, right = times_ns[pos - 1], times_ns[pos]
        idx = np.where((query_ns - left) <= (right - query_ns), pos - 1, pos)
    return idx, np.abs(times_ns[idx] - query_ns)


class TrajectoryProcessor(BasePreprocessor):
    """``clip_uri`` + ``anchor_timestamp_us`` → the e2e-aligned trajectory channels.

    Args:
        stats_path: ``dataset_statistics.json``; supplies ``T_pred`` (and is the
            horizon the Lance ``gt_future_traj_ego`` column was built with).
        future_len: horizon in steps; must match ``stats_path``'s ``T_pred`` when
            both are given. One of the two is required.
        past_len: number of PAST samples (excluding the current frame), so the
            grid holds ``past_len + 1 + future_len`` points and
            ``PAST_TRAJECTORY`` is ``[past_len + 1, 2]``. e2e's ``past_len=2``
            counts the current frame, i.e. the equivalent here is ``1``.
        dt_pred_us: nominal grid step in microseconds (must match ingest).
        timestamp_diff_threshold: gate in SECONDS (e2e: 0.1).
        overflow: policy for grid points whose nearest row is beyond the gate —
            ``mask`` (mark invalid + zero, default), ``zero_fill`` (zero the
            values, keep the horizon mask), ``nearest`` (keep the ingest-side
            lookup, no gating), ``error`` (drop the sample).
        speed_column / yaw_rate_column / accel_column: ``ego_motion.parquet``
            column names.
        accel_source: ``auto`` (column when present, else speed differencing),
            ``column`` (require the column), ``diff`` (always difference speed).
        kappa_upsample_ratio: e2e internal kappa scaling applied to
            ``FUTURE_TRAJECTORY_KAPPA``.
        vehicle_size: ``[length, width]`` for the smoothed block (default zeros).
        d2_corners: ``[front, rear, left, right]`` body-point distances.
        write_back_gt: overwrite the dataset-seeded ``raw_gt_trajectory`` /
            ``raw_trajectory_valid_mask`` with the runtime values.
        fde_check: ``off`` | ``warn`` | ``drop`` — consistency check between the
            rolled-out ``(a_lon, dyaw)`` and the GT xy.
        fde_horizons_s / fde_thresholds_m: FDE horizons and limits.
        use_trapezoidal_dyaw: rollout heading mode (e2e default is False).
    """

    is_training_only = True

    REQUIRED_KEYS = (DatasetKey.CLIP_URI, DatasetKey.ANCHOR_TIMESTAMP_US)
    PRODUCED_KEYS = (
        DatasetKey.TRAJECTORY_DT_S,
        DatasetKey.FUTURE_TRAJECTORY, DatasetKey.FUTURE_TRAJECTORY_YAW,
        DatasetKey.FUTURE_TRAJECTORY_VXVY, DatasetKey.FUTURE_TRAJECTORY_VLON,
        DatasetKey.FUTURE_TRAJECTORY_ALON, DatasetKey.FUTURE_TRAJECTORY_DYAW,
        DatasetKey.FUTURE_TRAJECTORY_KAPPA, DatasetKey.FUTURE_TRAJECTORY_AXAY,
        DatasetKey.PAST_TRAJECTORY,
        DatasetKey.LOCAL_TRAJECTORY, DatasetKey.LOCAL_TRAJECTORY_YAW,
        DatasetKey.LOCAL_TRAJECTORY_WJD, DatasetKey.LOCAL_TRAJECTORY_ALON,
        DatasetKey.LOCAL_TRAJECTORY_DYAW,
        DatasetKey.EGO_CURRENT_STATE, DatasetKey.SMOOTHED_EGO_FUTURE,
    )

    def __init__(
        self,
        stats_path: Optional[str] = None,
        future_len: Optional[int] = None,
        past_len: int = 1,
        dt_pred_us: int = 100_000,
        timestamp_diff_threshold: float = 0.1,
        overflow: str = "mask",
        speed_column: str = "speed",
        yaw_rate_column: str = "yaw_rate",
        accel_column: Optional[str] = None,
        accel_source: str = "auto",
        kappa_upsample_ratio: int = 10,
        vehicle_size: Optional[Sequence[float]] = None,
        d2_corners: Optional[Sequence[float]] = None,
        write_back_gt: bool = True,
        fde_check: str = "warn",
        fde_horizons_s: Sequence[float] = (3.0, 6.0),
        fde_thresholds_m: Sequence[float] = (3.0, 6.0),
        use_trapezoidal_dyaw: bool = False,
    ):
        if overflow not in _OVERFLOW_POLICIES:
            raise ValueError(f"trajectory: unknown overflow={overflow!r}; expected {_OVERFLOW_POLICIES}")
        if accel_source not in _ACCEL_SOURCES:
            raise ValueError(f"trajectory: unknown accel_source={accel_source!r}; expected {_ACCEL_SOURCES}")
        if fde_check not in _FDE_POLICIES:
            hint = (
                " (unquoted YAML off/on/yes/no parse as booleans — quote it: fde_check: \"off\")"
                if isinstance(fde_check, bool) else ""
            )
            raise ValueError(
                f"trajectory: unknown fde_check={fde_check!r}; expected {_FDE_POLICIES}{hint}"
            )
        if past_len < 0:
            raise ValueError(f"trajectory: past_len must be >= 0, got {past_len}")

        stats_future = None
        if stats_path is not None:
            stats_future = int(load_dataset_statistics(stats_path)["T_pred"])
        if future_len is None:
            future_len = stats_future
        elif stats_future is not None and int(future_len) != stats_future:
            raise ValueError(
                f"trajectory: future_len={future_len} does not match T_pred={stats_future} in {stats_path}"
            )
        if future_len is None:
            raise ValueError("trajectory: one of stats_path / future_len is required")
        if int(future_len) < 1:
            raise ValueError(f"trajectory: future_len must be >= 1, got {future_len}")

        self.future_len = int(future_len)
        self.past_len = int(past_len)
        self.dt_pred_us = int(dt_pred_us)
        self.gate_ns = int(round(float(timestamp_diff_threshold) * 1e9))
        self.overflow = overflow
        self.speed_column = speed_column
        self.yaw_rate_column = yaw_rate_column
        self.accel_column = accel_column
        self.accel_source = accel_source
        self.kappa_upsample_ratio = int(kappa_upsample_ratio)
        self.vehicle_size = [float(v) for v in (vehicle_size or (0.0, 0.0))]
        self.d2_corners = [float(v) for v in (d2_corners or (0.0, 0.0, 0.0, 0.0))]
        if len(self.vehicle_size) != 2 or len(self.d2_corners) != 4:
            raise ValueError("trajectory: vehicle_size must be [l, w] and d2_corners must be 4 values")
        self.write_back_gt = bool(write_back_gt)
        self.fde_check = fde_check
        self.fde_horizons_s = [float(h) for h in fde_horizons_s]
        self.fde_thresholds_m = [float(t) for t in fde_thresholds_m]
        self.use_trapezoidal_dyaw = bool(use_trapezoidal_dyaw)

    # ----- main ------------------------------------------------------------------

    def process(self, data: dict) -> dict:
        clip_uri = data[DatasetKey.CLIP_URI]
        anchor_us = data[DatasetKey.ANCHOR_TIMESTAMP_US]
        if clip_uri == "" or anchor_us is None:
            raise ValueError("trajectory: requires clip_uri + anchor_timestamp_us (Lance index block)")

        handle = ClipReader.instance().handle(clip_uri)
        anchor_ns = int(anchor_us) * 1000
        dt_ns = self.dt_pred_us * 1000
        dt_s = self.dt_pred_us / 1e6
        horizon = self.future_len
        cur = self.past_len  # grid index of the current frame

        loc = handle.localization
        if loc is None:
            logger.warning("trajectory: %s has no localization.parquet — emitting empty channels", clip_uri)
            return self._emit_degraded(data, dt_s)

        loc_ts, xy, yaw = self._sorted_localization(loc)
        ref_i = int(np.clip(np.searchsorted(loc_ts, anchor_ns), 0, len(loc_ts) - 1))

        # xy / yaw / horizon validity: the ingest math, reused verbatim so the
        # runtime channels stay bit-compatible with the Lance column.
        traj, valid = gt_future_traj_ego(loc_ts, xy, yaw, ref_i, anchor_ns, dt_ns, horizon)
        future_ts = anchor_ns + dt_ns * np.arange(1, horizon + 1, dtype=np.int64)
        matched = np.clip(np.searchsorted(loc_ts, future_ts), 0, len(loc_ts) - 1)
        loc_gated = self._apply_gate(np.abs(loc_ts[matched] - future_ts), valid, traj)
        valid = loc_gated[0]
        traj = loc_gated[1]

        past_xy, past_valid = self._past_trajectory(loc_ts, xy, yaw, ref_i, anchor_ns, dt_ns)
        past_xy = past_xy * past_valid[:, None]

        grid_ns = anchor_ns + dt_ns * np.arange(-self.past_len, horizon + 1, dtype=np.int64)
        v_grid, dyaw_grid, a_grid = self._kinematics(handle, grid_ns, dt_s)

        f_slice = slice(cur + 1, None)
        v_f, dyaw_f, a_f = v_grid[f_slice], dyaw_grid[f_slice], a_grid[f_slice]
        yaw_f = traj[:, 2].astype(np.float64)
        mask_f = valid.astype(np.float64)

        # Zero the sampled channels where the step is invalid (same hold-last /
        # zeroed semantics as ingest's beyond-horizon steps).
        v_f, dyaw_f, a_f = v_f * mask_f, dyaw_f * mask_f, a_f * mask_f
        kappa_raw = dyaw_f / np.maximum(1.0, np.abs(v_f))
        vxvy = np.stack([v_f * np.cos(yaw_f), v_f * np.sin(yaw_f)], axis=1)
        axay = self._differentiate(vxvy, a_f, yaw_f, dt_s)

        future_xy = traj[:, :2].astype(np.float64)
        data[DatasetKey.TRAJECTORY_DT_S] = float(dt_s)
        data[DatasetKey.FUTURE_TRAJECTORY] = future_xy.astype(np.float32)
        data[DatasetKey.FUTURE_TRAJECTORY_YAW] = yaw_f.reshape(-1, 1).astype(np.float32)
        data[DatasetKey.FUTURE_TRAJECTORY_VXVY] = vxvy.astype(np.float32)
        data[DatasetKey.FUTURE_TRAJECTORY_VLON] = v_f.reshape(-1, 1).astype(np.float32)
        data[DatasetKey.FUTURE_TRAJECTORY_ALON] = a_f.reshape(-1, 1).astype(np.float32)
        data[DatasetKey.FUTURE_TRAJECTORY_DYAW] = dyaw_f.reshape(-1, 1).astype(np.float32)
        data[DatasetKey.FUTURE_TRAJECTORY_KAPPA] = (kappa_raw * self.kappa_upsample_ratio).reshape(-1, 1).astype(np.float32)
        data[DatasetKey.FUTURE_TRAJECTORY_AXAY] = axay.astype(np.float32)
        data[DatasetKey.PAST_TRAJECTORY] = past_xy.astype(np.float32)

        v_cur, a_cur, dyaw_cur = float(v_grid[cur]), float(a_grid[cur]), float(dyaw_grid[cur])
        data[DatasetKey.LOCAL_TRAJECTORY] = np.zeros((1, 2), dtype=np.float32)
        data[DatasetKey.LOCAL_TRAJECTORY_YAW] = np.zeros((1, 1), dtype=np.float32)
        data[DatasetKey.LOCAL_TRAJECTORY_WJD] = np.array([[v_cur]], dtype=np.float32)
        data[DatasetKey.LOCAL_TRAJECTORY_ALON] = np.array([[a_cur]], dtype=np.float32)
        data[DatasetKey.LOCAL_TRAJECTORY_DYAW] = np.array([[dyaw_cur]], dtype=np.float32)
        current_state = np.array([0.0, 0.0, 0.0, v_cur, a_cur, dyaw_cur], dtype=np.float32)
        data[DatasetKey.EGO_CURRENT_STATE] = current_state

        data[DatasetKey.SMOOTHED_EGO_FUTURE] = self._smoothed_block(
            future_xy, yaw_f, vxvy, axay, kappa_raw, v_f, a_f, current_state
        )

        if self.write_back_gt:
            data[DatasetKey.RAW_GT_TRAJECTORY] = traj.astype(np.float32)
            data[DatasetKey.RAW_TRAJECTORY_VALID_MASK] = valid.astype(np.int8)

        self._consistency_check(data, a_f, dyaw_f, current_state, dt_s, future_xy, valid)
        return data

    # ----- localization ------------------------------------------------------------

    @staticmethod
    def _sorted_localization(table):
        ts = np.asarray(table.column("timestamp_ns").to_pylist(), dtype=np.int64)
        order = np.argsort(ts)
        ts = ts[order]
        xy = np.stack(
            [
                np.asarray(table.column("x").to_pylist(), dtype=np.float64)[order],
                np.asarray(table.column("y").to_pylist(), dtype=np.float64)[order],
            ],
            axis=1,
        )
        yaw = np.asarray(table.column("yaw").to_pylist(), dtype=np.float64)[order]
        return ts, xy, yaw

    def _apply_gate(self, dist_ns: np.ndarray, valid: np.ndarray, traj: np.ndarray):
        """Apply the ``timestamp_diff_threshold`` policy to the future steps."""
        if self.overflow == "nearest":
            return valid, traj
        bad = dist_ns > self.gate_ns
        if not bad.any():
            return valid, traj
        if self.overflow == "error":
            raise ValueError(
                f"trajectory: localization gap {int(dist_ns[bad].max()) / 1e9:.3f}s exceeds "
                f"timestamp_diff_threshold {self.gate_ns / 1e9:.3f}s at {int(bad.sum())} steps"
            )
        if self.overflow == "zero_fill":
            traj = traj.copy()
            traj[bad] = 0.0
            return valid, traj
        # "mask": invalid + zeroed, exactly like ingest's beyond-horizon steps.
        valid = valid.copy()
        valid[bad] = 0
        traj = traj * valid[:, None]
        return valid, traj

    def _past_trajectory(self, loc_ts, xy, yaw, ref_i: int, anchor_ns: int, dt_ns: int):
        """Past grid points (current frame included) in the anchor's ego frame."""
        ts = anchor_ns + dt_ns * np.arange(-self.past_len, 1, dtype=np.int64)
        j = np.clip(np.searchsorted(loc_ts, ts), 0, len(loc_ts) - 1)
        x0, y0, th0 = xy[ref_i, 0], xy[ref_i, 1], yaw[ref_i]
        dx, dy = xy[j, 0] - x0, xy[j, 1] - y0
        c, s = np.cos(th0), np.sin(th0)
        out = np.stack([c * dx + s * dy, -s * dx + c * dy], axis=1)
        valid = np.ones(len(ts), dtype=np.int8)
        if self.overflow != "nearest":
            bad = np.abs(loc_ts[j] - ts) > self.gate_ns
            if bad.any():
                if self.overflow == "error":
                    raise ValueError("trajectory: past localization gap exceeds timestamp_diff_threshold")
                valid[bad] = 0
        return out, valid

    # ----- ego_motion kinematics ---------------------------------------------------

    def _kinematics(self, handle, grid_ns: np.ndarray, dt_s: float):
        """``(speed, yaw_rate, a_lon)`` per grid point — nearest row, no interpolation."""
        table = handle.ego_motion
        ts = np.asarray(table.column("timestamp_ns").to_pylist(), dtype=np.int64)
        order = np.argsort(ts)
        ts = ts[order]
        idx, dist = _nearest_rows(ts, grid_ns)

        def column(name: str) -> np.ndarray:
            if name not in table.column_names:
                raise ValueError(
                    f"trajectory: ego_motion column {name!r} not in {table.column_names}"
                )
            return np.asarray(table.column(name).to_pylist(), dtype=np.float64)[order][idx]

        v = column(self.speed_column)
        dyaw = column(self.yaw_rate_column)

        has_accel_col = self.accel_column is not None and self.accel_column in table.column_names
        if self.accel_source == "column" and not has_accel_col:
            raise ValueError(
                f"trajectory: accel_source='column' but ego_motion has no column {self.accel_column!r}"
            )
        if self.accel_source == "diff" or not has_accel_col:
            a = np.zeros_like(v)
            if len(v) > 1:
                a[1:] = np.diff(v) / dt_s
                a[0] = a[1]
        else:
            a = column(self.accel_column)

        if self.overflow != "nearest":
            bad = dist > self.gate_ns
            if bad.any():
                if self.overflow == "error":
                    raise ValueError(
                        f"trajectory: ego_motion gap {int(dist[bad].max()) / 1e9:.3f}s exceeds "
                        f"timestamp_diff_threshold {self.gate_ns / 1e9:.3f}s"
                    )
                if self.overflow in ("zero_fill", "mask"):
                    v, dyaw, a = v.copy(), dyaw.copy(), a.copy()
                    v[bad] = 0.0
                    dyaw[bad] = 0.0
                    a[bad] = 0.0
        return v, dyaw, a

    @staticmethod
    def _differentiate(vxvy: np.ndarray, a_lon: np.ndarray, yaw: np.ndarray, dt_s: float) -> np.ndarray:
        """ax/ay from the vxvy channel (e2e: differenced vx/vy); step 0 uses a_lon."""
        axay = np.zeros_like(vxvy)
        if len(vxvy) > 1:
            axay[1:] = np.diff(vxvy, axis=0) / dt_s
        axay[0] = (a_lon[0] * np.cos(yaw[0]), a_lon[0] * np.sin(yaw[0]))
        return axay

    # ----- outputs -----------------------------------------------------------------

    def _smoothed_block(self, future_xy, yaw, vxvy, axay, kappa, v_lon, a_lon, current_state):
        """18-column e2e schema, current frame first (downstream uses ``[1:]``)."""
        rows = len(future_xy) + 1
        out = np.zeros((rows, len(_SMOOTHED_COLUMNS)), dtype=np.float32)
        out[1:, 0:2] = future_xy
        out[1:, 4] = yaw
        out[1:, 5:7] = vxvy
        out[1:, 7:9] = axay
        out[1:, 9] = kappa
        out[1:, 10] = v_lon
        out[1:, 11] = a_lon
        # dkappa / jerk stay zero-filled (canE path: no C++ smoother).
        out[:, 2] = self.vehicle_size[0]
        out[:, 3] = self.vehicle_size[1]
        out[:, 14:18] = np.asarray(self.d2_corners, dtype=np.float32)
        out[0, 10] = current_state[3]
        out[0, 11] = current_state[4]
        return out

    def _emit_degraded(self, data: dict, dt_s: float) -> dict:
        """No localization topic: constant shapes, everything invalid.

        The dataset-seeded ``raw_gt_trajectory`` / mask are left untouched so the
        Lance column still drives ``ego_state``.
        """
        horizon = self.future_len
        zeros_t = np.zeros((horizon, 1), dtype=np.float32)
        data[DatasetKey.TRAJECTORY_DT_S] = float(dt_s)
        data[DatasetKey.FUTURE_TRAJECTORY] = np.zeros((horizon, 2), dtype=np.float32)
        data[DatasetKey.FUTURE_TRAJECTORY_YAW] = zeros_t
        data[DatasetKey.FUTURE_TRAJECTORY_VXVY] = np.zeros((horizon, 2), dtype=np.float32)
        data[DatasetKey.FUTURE_TRAJECTORY_VLON] = zeros_t.copy()
        data[DatasetKey.FUTURE_TRAJECTORY_ALON] = zeros_t.copy()
        data[DatasetKey.FUTURE_TRAJECTORY_DYAW] = zeros_t.copy()
        data[DatasetKey.FUTURE_TRAJECTORY_KAPPA] = zeros_t.copy()
        data[DatasetKey.FUTURE_TRAJECTORY_AXAY] = np.zeros((horizon, 2), dtype=np.float32)
        data[DatasetKey.PAST_TRAJECTORY] = np.zeros((self.past_len + 1, 2), dtype=np.float32)
        data[DatasetKey.LOCAL_TRAJECTORY] = np.zeros((1, 2), dtype=np.float32)
        data[DatasetKey.LOCAL_TRAJECTORY_YAW] = np.zeros((1, 1), dtype=np.float32)
        data[DatasetKey.LOCAL_TRAJECTORY_WJD] = np.zeros((1, 1), dtype=np.float32)
        data[DatasetKey.LOCAL_TRAJECTORY_ALON] = np.zeros((1, 1), dtype=np.float32)
        data[DatasetKey.LOCAL_TRAJECTORY_DYAW] = np.zeros((1, 1), dtype=np.float32)
        data[DatasetKey.EGO_CURRENT_STATE] = np.zeros(6, dtype=np.float32)
        data[DatasetKey.SMOOTHED_EGO_FUTURE] = np.zeros(
            (horizon + 1, len(_SMOOTHED_COLUMNS)), dtype=np.float32
        )
        return data

    # ----- stage 6: control-quantity consistency ------------------------------------

    def _consistency_check(self, data, a_lon, dyaw, current_state, dt_s, future_xy, valid) -> None:
        """Roll ``(a_lon, dyaw)`` out and compare with the GT xy at each horizon."""
        if self.fde_check == "off" or not bool(np.all(valid)):
            return
        rolled = integrate_state(
            a_lon, dyaw, current_state, dt_s, use_trapezoidal_dyaw=self.use_trapezoidal_dyaw
        )
        errors: List[str] = []
        for horizon_s, threshold in zip(self.fde_horizons_s, self.fde_thresholds_m):
            step = int(round(horizon_s / dt_s))
            if step < 1 or step > len(future_xy):
                continue
            err = float(np.linalg.norm(rolled[step, :2] - future_xy[step - 1]))
            if err > threshold:
                errors.append(f"{horizon_s:g}s FDE {err:.3f}m > {threshold:g}m")
        if not errors:
            return
        message = (
            f"trajectory: consistency check failed for {data.get(DatasetKey.SAMPLE_ID, '?')}: "
            + "; ".join(errors)
        )
        if self.fde_check == "drop":
            raise ValueError(message)
        logger.warning(message)
