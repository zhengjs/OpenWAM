"""Unified ego-state & trajectory processor (all timestamps in microseconds ``us``).

Reads ``topics/ego_state.parquet`` ONCE per sample and produces:
1. History ego-state tensor ``ego_state_tensor`` ``[T_obs, 6]`` in the anchor's
   local ego frame (``[dx_ego, dy_ego, dyaw, speed, a_lon, yaw_rate]``);
2. Future trajectory & kinematics supervision (``gt_trajectory_norm``,
   ``trajectory_mask``, ``gt_future_alon``, ``gt_future_dyaw``,
   ``ego_current_state``, ``smoothed_ego_future``, etc.);
3. Configurable ``axay_diff_mode`` (``forward`` | ``trapezoidal`` | ``column``);
4. Deploy-side inverses (``denormalize_trajectory`` and ``state2str``) when
   ``stats_path`` is provided.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import numpy as np
import torch

from openwam.dataloader.preprocessors.base import BasePreprocessor
from openwam.utils.constant import DatasetKey
from openwam.dataloader.utils.clip_reader import ClipReader
from openwam.dataloader.utils.driving_stats import _MODE_TO_INTERNAL, load_dataset_statistics
from openwam.dataloader.utils.ingest import (
    TRAJ_OVERFLOW_POLICIES as _OVERFLOW_POLICIES,
    extract_local_ego_state,
    gt_future_traj_ego,
    nearest_rows,
)
from openwam.utils.kinematics import integrate_state
from openwam.dataloader.utils.normalization import apply_normalization

logger = logging.getLogger(__name__)

__all__ = ["TrajectoryProcessor"]

_ACCEL_SOURCES = ("auto", "column", "diff")
_AXAY_DIFF_MODES = ("forward", "trapezoidal", "column")
_FDE_POLICIES = ("off", "warn", "drop")

_SMOOTHED_COLUMNS = (
    "x", "y", "l", "w", "theta", "vx", "vy", "ax", "ay",
    "kappa", "v_lon", "a_lon", "dkappa", "jerk",
    "d2front", "d2rear", "d2left", "d2right",
)


def _fourier_expand(arr: np.ndarray, num_bands: int) -> np.ndarray:
    """Sin/cos Fourier embedding at geometric frequencies 2^k * pi (k < bands)."""
    feats = []
    for k in range(num_bands):
        scaled = arr * (np.pi * (2**k))
        feats.append(np.sin(scaled))
        feats.append(np.cos(scaled))
    return np.concatenate(feats, axis=-1)


class TrajectoryProcessor(BasePreprocessor):
    """Unified ego-state & trajectory processor for Track B driving clips."""

    is_training_only = False

    REQUIRED_KEYS = (DatasetKey.CLIP_URI, DatasetKey.ANCHOR_TIMESTAMP_US)
    PRODUCED_KEYS = (
        DatasetKey.EGO_STATE_TENSOR,
        DatasetKey.GT_TRAJECTORY_NORM,
        DatasetKey.TRAJECTORY_MASK,
        DatasetKey.TRAJECTORY_DT_S,
        DatasetKey.FUTURE_TRAJECTORY,
        DatasetKey.FUTURE_TRAJECTORY_YAW,
        DatasetKey.FUTURE_TRAJECTORY_VXVY,
        DatasetKey.FUTURE_TRAJECTORY_VLON,
        DatasetKey.FUTURE_TRAJECTORY_ALON,
        DatasetKey.FUTURE_TRAJECTORY_DYAW,
        DatasetKey.FUTURE_TRAJECTORY_KAPPA,
        DatasetKey.FUTURE_TRAJECTORY_AXAY,
        DatasetKey.PAST_TRAJECTORY,
        DatasetKey.LOCAL_TRAJECTORY,
        DatasetKey.LOCAL_TRAJECTORY_YAW,
        DatasetKey.LOCAL_TRAJECTORY_WJD,
        DatasetKey.LOCAL_TRAJECTORY_ALON,
        DatasetKey.LOCAL_TRAJECTORY_DYAW,
        DatasetKey.EGO_CURRENT_STATE,
        DatasetKey.SMOOTHED_EGO_FUTURE,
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
        accel_column: Optional[str] = "a_lon",
        accel_source: str = "auto",
        axay_diff_mode: str = "forward",
        kappa_upsample_ratio: int = 10,
        vehicle_size: Optional[Sequence[float]] = None,
        d2_corners: Optional[Sequence[float]] = None,
        write_back_gt: bool = True,
        fde_check: str = "warn",
        fde_horizons_s: Sequence[float] = (3.0, 6.0),
        fde_thresholds_m: Sequence[float] = (3.0, 6.0),
        use_trapezoidal_dyaw: bool = False,
        fourier_num_bands: int = 0,
        state_dim_names: Optional[List[str]] = None,
    ):
        if overflow not in _OVERFLOW_POLICIES:
            raise ValueError(f"trajectory: unknown overflow={overflow!r}; expected {_OVERFLOW_POLICIES}")
        if accel_source not in _ACCEL_SOURCES:
            raise ValueError(f"trajectory: unknown accel_source={accel_source!r}; expected {_ACCEL_SOURCES}")
        if axay_diff_mode not in _AXAY_DIFF_MODES:
            raise ValueError(f"trajectory: unknown axay_diff_mode={axay_diff_mode!r}; expected {_AXAY_DIFF_MODES}")
        if fde_check not in _FDE_POLICIES:
            hint = (
                " (unquoted YAML off/on/yes/no parse as booleans — quote it: fde_check: \"off\")"
                if isinstance(fde_check, bool) else ""
            )
            raise ValueError(
                f"trajectory: unknown fde_check={fde_check!r}; expected {_FDE_POLICIES}{hint}"
            )
        if int(dt_pred_us) <= 0 or int(past_len) < 0:
            raise ValueError("trajectory: dt_pred_us must be > 0 and past_len >= 0")

        self.stats = load_dataset_statistics(stats_path) if stats_path is not None else None
        self._internal_mode = _MODE_TO_INTERNAL[self.stats["mode"]] if self.stats is not None else None
        stats_horizon = self.stats["T_pred"] if self.stats is not None else None

        if future_len is not None and stats_horizon is not None and int(future_len) != int(stats_horizon):
            raise ValueError(
                f"trajectory: future_len={future_len} disagrees with stats T_pred={stats_horizon}"
            )
        resolved = future_len if future_len is not None else stats_horizon
        if resolved is None or int(resolved) <= 0:
            raise ValueError("trajectory: provide stats_path or a positive future_len")

        self.future_len = int(resolved)
        self.past_len = int(past_len)
        self.dt_pred_us = int(dt_pred_us)
        self.gate_us = int(round(float(timestamp_diff_threshold) * 1e6))
        self.overflow = overflow
        self.speed_column = speed_column
        self.yaw_rate_column = yaw_rate_column
        self.accel_column = accel_column
        self.accel_source = accel_source
        self.axay_diff_mode = axay_diff_mode
        self.kappa_upsample_ratio = int(kappa_upsample_ratio)
        self._vehicle_size_explicit = vehicle_size is not None
        self.vehicle_size = [float(v) for v in (vehicle_size or (0.0, 0.0))]
        self.d2_corners = [float(v) for v in (d2_corners or (0.0, 0.0, 0.0, 0.0))]
        if len(self.vehicle_size) != 2 or len(self.d2_corners) != 4:
            raise ValueError("trajectory: vehicle_size must be [l, w] and d2_corners must be 4 values")
        self.write_back_gt = bool(write_back_gt)
        self.fde_check = fde_check
        self.fde_horizons_s = [float(h) for h in fde_horizons_s]
        self.fde_thresholds_m = [float(t) for t in fde_thresholds_m]
        self.use_trapezoidal_dyaw = bool(use_trapezoidal_dyaw)
        self._fourier_num_bands = int(fourier_num_bands)
        self._state_dim_names = state_dim_names or ["dx_ego", "dy_ego", "dyaw", "speed", "a_lon", "yaw_rate"]

    # ----- main ------------------------------------------------------------------

    def process(self, data: dict) -> dict:
        clip_uri = data[DatasetKey.CLIP_URI]
        anchor_us = data[DatasetKey.ANCHOR_TIMESTAMP_US]
        if clip_uri == "" or anchor_us is None:
            raise ValueError("trajectory: requires clip_uri + anchor_timestamp_us (Lance index block)")

        anchor_i = int(anchor_us)
        dt_us = self.dt_pred_us
        dt_s = dt_us / 1e6
        horizon = self.future_len
        cur = self.past_len

        handle = ClipReader.instance().handle(clip_uri)
        table = handle.ego_state
        ts_us = np.asarray(table.column("timestamp_us").to_pylist(), dtype=np.int64)
        order = np.argsort(ts_us)
        ts_us = ts_us[order]

        x = np.asarray(table.column("x").to_pylist(), dtype=np.float64)[order]
        y = np.asarray(table.column("y").to_pylist(), dtype=np.float64)[order]
        yaw = np.asarray(table.column("yaw").to_pylist(), dtype=np.float64)[order]
        xy = np.stack([x, y], axis=1)

        def _col(name: str, fallback: Optional[np.ndarray] = None) -> np.ndarray:
            if name in table.column_names:
                return np.asarray(table.column(name).to_pylist(), dtype=np.float32)[order]
            if fallback is not None:
                return fallback
            raise ValueError(f"trajectory: ego_state column {name!r} not in {table.column_names}")

        speed_all = _col(self.speed_column)
        yaw_rate_all = _col(self.yaw_rate_column)
        has_accel_col = self.accel_column is not None and self.accel_column in table.column_names
        if self.accel_source == "column" and not has_accel_col:
            raise ValueError(
                f"trajectory: accel_source='column' but ego_state has no column {self.accel_column!r}"
            )
        if has_accel_col and self.accel_source != "diff":
            a_lon_all = _col(self.accel_column)
        else:
            dt_arr = np.maximum(np.diff(ts_us) / 1e6, 1e-4)
            a_lon_all = np.zeros_like(speed_all)
            if len(speed_all) > 1:
                a_lon_all[1:] = (np.diff(speed_all) / dt_arr).astype(np.float32)
                a_lon_all[0] = a_lon_all[1]

        # 1. History local ego_state at camera FRAME_TIMESTAMPS_US
        frame_ts = data.get(DatasetKey.FRAME_TIMESTAMPS_US)
        query_hist = (
            np.asarray(frame_ts, dtype=np.int64).reshape(-1)
            if frame_ts is not None
            else np.array([anchor_i], dtype=np.int64)
        )
        ego_hist_raw = extract_local_ego_state(
            ts_us, x, y, yaw, speed_all, a_lon_all, yaw_rate_all, query_hist, anchor_i
        )

        # 2. Future trajectory & past trajectory in anchor ego frame
        ref_i = int(nearest_rows(ts_us, np.array([anchor_i], dtype=np.int64))[0][0])
        traj, valid = gt_future_traj_ego(
            ts_us, xy, yaw, ref_i, anchor_i, dt_us, horizon, max_gap_us=self.gate_us, overflow=self.overflow
        )
        past_xy, past_valid = self._past_trajectory(ts_us, xy, yaw, ref_i, anchor_i, dt_us)
        past_xy = past_xy * past_valid[:, None]

        # 3. Kinematics on nominal future grid
        grid_us = anchor_i + dt_us * np.arange(-self.past_len, horizon + 1, dtype=np.int64)
        idx, dist = nearest_rows(ts_us, grid_us)
        v_grid = speed_all[idx].copy()
        dyaw_grid = yaw_rate_all[idx].copy()
        bad = dist > self.gate_us
        if self.overflow != "nearest" and bad.any():
            if self.overflow == "error":
                raise ValueError(
                    f"trajectory: ego_state gap {int(dist[bad].max()) / 1e6:.3f}s exceeds "
                    f"timestamp_diff_threshold {self.gate_us / 1e6:.3f}s"
                )
            if self.overflow in ("zero_fill", "mask"):
                v_grid[bad] = 0.0
                dyaw_grid[bad] = 0.0

        if self.accel_source == "diff" or not has_accel_col:
            a_grid = np.zeros_like(v_grid)
            if len(v_grid) > 1 and len(ts_us) > 0:
                # Linearly interpolate speed onto the uniform 0.1s grid before
                # differencing: when ego_state spacing is 100-200ms (e.g. spatial
                # sampling during deceleration), nearest_rows repeats indices and
                # np.diff(v_grid)/dt_s creates 0 <-> 2x sawtooth spikes.
                v_interp = np.interp(grid_us, ts_us, speed_all).astype(np.float32)
                a_grid[1:] = np.diff(v_interp) / dt_s
                a_grid[0] = a_grid[1]
                if self.overflow != "nearest":
                    # Differencing across a gap row would give a spurious jump.
                    a_grid[1:][bad[1:] | bad[:-1]] = 0.0
                    if bad[1]:
                        a_grid[0] = 0.0
        else:
            a_grid = a_lon_all[idx].copy()
            if self.overflow != "nearest":
                a_grid[bad] = 0.0

        f_slice = slice(cur + 1, None)
        v_f, dyaw_f, a_f = v_grid[f_slice], dyaw_grid[f_slice], a_grid[f_slice]
        yaw_f = traj[:, 2]
        mask_f = valid.astype(np.float32)

        v_f, dyaw_f, a_f = v_f * mask_f, dyaw_f * mask_f, a_f * mask_f
        kappa_raw = dyaw_f / np.maximum(np.float32(1.0), np.abs(v_f))
        vxvy = np.stack([v_f * np.cos(yaw_f), v_f * np.sin(yaw_f)], axis=1)

        if self.axay_diff_mode == "column" and "ax" in table.column_names and "ay" in table.column_names:
            ax_w = _col("ax")[idx[f_slice]]
            ay_w = _col("ay")[idx[f_slice]]
            th0 = yaw[ref_i]
            c0, s0 = np.cos(th0), np.sin(th0)
            axay = np.stack([c0 * ax_w + s0 * ay_w, -s0 * ax_w + c0 * ay_w], axis=1).astype(np.float32)
            axay = axay * mask_f[:, None]
        else:
            axay = self._differentiate(vxvy, a_f, yaw_f, dt_s, mode=self.axay_diff_mode)

        future_xy = traj[:, :2]
        data[DatasetKey.TRAJECTORY_DT_S] = float(dt_s)
        data[DatasetKey.FUTURE_TRAJECTORY] = future_xy
        data[DatasetKey.FUTURE_TRAJECTORY_YAW] = yaw_f.reshape(-1, 1)
        data[DatasetKey.FUTURE_TRAJECTORY_VXVY] = vxvy
        data[DatasetKey.FUTURE_TRAJECTORY_VLON] = v_f.reshape(-1, 1)
        data[DatasetKey.FUTURE_TRAJECTORY_ALON] = a_f.reshape(-1, 1)
        data[DatasetKey.FUTURE_TRAJECTORY_DYAW] = dyaw_f.reshape(-1, 1)
        data[DatasetKey.FUTURE_TRAJECTORY_KAPPA] = (kappa_raw * self.kappa_upsample_ratio).reshape(-1, 1)
        data[DatasetKey.FUTURE_TRAJECTORY_AXAY] = axay
        data[DatasetKey.PAST_TRAJECTORY] = past_xy.astype(np.float32)

        v_cur, a_cur, dyaw_cur = v_grid[cur], a_grid[cur], dyaw_grid[cur]
        data[DatasetKey.LOCAL_TRAJECTORY] = np.zeros((1, 2), dtype=np.float32)
        data[DatasetKey.LOCAL_TRAJECTORY_YAW] = np.zeros((1, 1), dtype=np.float32)
        data[DatasetKey.LOCAL_TRAJECTORY_WJD] = np.array([[v_cur]], dtype=np.float32)
        data[DatasetKey.LOCAL_TRAJECTORY_ALON] = np.array([[a_cur]], dtype=np.float32)
        data[DatasetKey.LOCAL_TRAJECTORY_DYAW] = np.array([[dyaw_cur]], dtype=np.float32)
        current_state = np.array([0.0, 0.0, 0.0, v_cur, a_cur, dyaw_cur], dtype=np.float32)
        data[DatasetKey.EGO_CURRENT_STATE] = current_state

        v_size = self.vehicle_size
        if not self._vehicle_size_explicit:
            vd = (data.get(DatasetKey.CALIB) or {}).get("vehicle_dimensions")
            if isinstance(vd, dict) and "length" in vd and "width" in vd:
                v_size = [float(vd["length"]), float(vd["width"])]
        data[DatasetKey.SMOOTHED_EGO_FUTURE] = self._smoothed_block(
            future_xy, yaw_f, vxvy, axay, kappa_raw, v_f, a_f, current_state, v_size
        )

        if self.write_back_gt:
            data[DatasetKey.RAW_GT_TRAJECTORY] = traj
            data[DatasetKey.RAW_TRAJECTORY_VALID_MASK] = valid

        self._consistency_check(data, a_f, dyaw_f, current_state, dt_s, future_xy, valid)

        # 4. Normalization -> ModelInputContext tensors
        if self.stats is not None:
            hist_norm = apply_normalization(ego_hist_raw, self.stats["ego_state"], self._internal_mode)
            if self._fourier_num_bands > 0:
                hist_norm = _fourier_expand(hist_norm, self._fourier_num_bands)
            data[DatasetKey.EGO_STATE_TENSOR] = torch.from_numpy(np.ascontiguousarray(hist_norm))

            gt_raw = data.pop(DatasetKey.RAW_GT_TRAJECTORY, traj)
            gt_norm = apply_normalization(
                np.asarray(gt_raw, dtype=np.float32), self.stats["trajectory"], self._internal_mode
            )
            data[DatasetKey.GT_TRAJECTORY_NORM] = torch.from_numpy(np.ascontiguousarray(gt_norm))

            mask_raw = data.pop(DatasetKey.RAW_TRAJECTORY_VALID_MASK, valid)
            data[DatasetKey.TRAJECTORY_MASK] = torch.as_tensor(np.asarray(mask_raw), dtype=torch.bool)
        else:
            data[DatasetKey.EGO_STATE_TENSOR] = torch.from_numpy(np.ascontiguousarray(ego_hist_raw))

        return data

    # ----- helpers -----------------------------------------------------------------

    def _past_trajectory(self, loc_ts_us, xy, yaw, ref_i: int, anchor_us: int, dt_us: int):
        """Past grid points (current frame included) in the anchor's ego frame."""
        ts = anchor_us + dt_us * np.arange(-self.past_len, 1, dtype=np.int64)
        j, gap = nearest_rows(loc_ts_us, ts)
        x0, y0, th0 = xy[ref_i, 0], xy[ref_i, 1], yaw[ref_i]
        dx, dy = xy[j, 0] - x0, xy[j, 1] - y0
        c, s = np.cos(th0), np.sin(th0)
        out = np.stack([c * dx + s * dy, -s * dx + c * dy], axis=1)
        valid = np.ones(len(ts), dtype=np.int8)
        if self.overflow != "nearest":
            bad = gap > self.gate_us
            if bad.any():
                if self.overflow == "error":
                    raise ValueError("trajectory: past ego_state gap exceeds timestamp_diff_threshold")
                valid[bad] = 0
        return out, valid

    @staticmethod
    def _differentiate(
        vxvy: np.ndarray, a_lon: np.ndarray, yaw: np.ndarray, dt_s: float, mode: str = "forward"
    ) -> np.ndarray:
        """Compute axay from vxvy via ``forward`` (/ dt) or ``trapezoidal`` (2/dt recursion)."""
        axay = np.zeros_like(vxvy, dtype=np.float32)
        if len(vxvy) == 0:
            return axay
        axay[0] = (a_lon[0] * np.cos(yaw[0]), a_lon[0] * np.sin(yaw[0]))
        if len(vxvy) == 1:
            return axay
        if mode == "trapezoidal":
            dv = np.diff(vxvy, axis=0)
            scale = np.float32(2.0 / dt_s)
            for k in range(1, len(vxvy)):
                axay[k] = scale * dv[k - 1] - axay[k - 1]
        else:
            axay[1:] = np.diff(vxvy, axis=0) / np.float32(dt_s)
        return axay

    def _smoothed_block(self, future_xy, yaw, vxvy, axay, kappa, v_lon, a_lon, current_state, vehicle_size=None):
        """18-column e2e schema, current frame first (downstream uses ``[1:]``)."""
        v_size = vehicle_size if vehicle_size is not None else self.vehicle_size
        rows = len(future_xy) + 1
        out = np.zeros((rows, len(_SMOOTHED_COLUMNS)), dtype=np.float32)
        out[1:, 0:2] = future_xy
        out[1:, 4] = yaw
        out[1:, 5:7] = vxvy
        out[1:, 7:9] = axay
        out[1:, 9] = kappa
        out[1:, 10] = v_lon
        out[1:, 11] = a_lon
        out[:, 2] = v_size[0]
        out[:, 3] = v_size[1]
        out[:, 14:18] = np.asarray(self.d2_corners, dtype=np.float32)
        out[0, 10] = current_state[3]
        out[0, 11] = current_state[4]
        return out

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

    # ----- deploy-side inverses -----------------------------------------------------

    def denormalize_trajectory(self, traj_norm: np.ndarray) -> np.ndarray:
        """Invert trajectory normalization: normalized ``[..., D_action]`` -> ego-rig meters."""
        if self.stats is None:
            raise RuntimeError("trajectory: denormalize_trajectory requires stats_path")
        stats = self.stats["trajectory"]
        mode = self.stats["mode"]
        if mode == "q99":
            scale = np.maximum(stats["q99"] - stats["q01"], 1e-6)
            return (traj_norm + 1.0) / 2.0 * scale + stats["q01"]
        if mode == "min_max":
            scale = np.maximum(stats["max"] - stats["min"], 1e-6)
            return (traj_norm + 1.0) / 2.0 * scale + stats["min"]
        return traj_norm * np.maximum(stats["std"], 1e-6) + stats["mean"]

    def state2str(self, ego_state: np.ndarray) -> str:
        """π0.5-style state readout for prompt building."""
        names = self._state_dim_names
        return ", ".join(
            f"{name}={val:.3f}" for name, val in zip(names, np.asarray(ego_state).reshape(-1))
        )
