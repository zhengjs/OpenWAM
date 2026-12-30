"""P3 runtime trajectory processor: e2e-aligned multi-channel supervision.

Covers the nominal time grid, the nearest-neighbour + ``timestamp_diff_threshold``
gate (never interpolation), the ego-frame rigid transform, the kinematic channel
semantics (v_lon speed magnitude, raw dyaw, kappa clamp + upsample ratio) and the
stage-6 ``(a_lon, dyaw)`` rollout consistency check.
"""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openwam.utils.constant import DatasetKey
from openwam.dataloader.preprocessors.trajectory_processor import TrajectoryProcessor
from openwam.dataloader.utils.ingest import gt_future_traj_ego

T0 = 1_000_000      # us (1 s)
DT_US = 100_000     # 0.1 s nominal step


def _write_clip(tmp_path, *, ts_us=None, x=None, y=None, yaw=None,
                speed=None, yaw_rate=None, accel=None, ax=None, ay=None):
    """Topics-only clip dir with unified ``topics/ego_state.parquet``."""
    clip = tmp_path / "clipA"
    (clip / "topics").mkdir(parents=True, exist_ok=True)
    n = len(ts_us)
    columns = {
        "timestamp_us": np.asarray(ts_us, dtype=np.int64).tolist(),
        "x": np.asarray(x, dtype=np.float64).tolist(),
        "y": np.asarray(y, dtype=np.float64).tolist(),
        "yaw": np.asarray(yaw, dtype=np.float64).tolist(),
        "speed": np.asarray(speed, dtype=np.float32).tolist(),
        "yaw_rate": np.asarray(yaw_rate, dtype=np.float32).tolist(),
    }
    if accel is not None:
        columns["accel_lon"] = np.asarray(accel, dtype=np.float32).tolist()
    else:
        columns["a_lon"] = np.zeros(n, dtype=np.float32).tolist()
    if ax is not None and ay is not None:
        columns["ax"] = np.asarray(ax, dtype=np.float32).tolist()
        columns["ay"] = np.asarray(ay, dtype=np.float32).tolist()
    pq.write_table(pa.table(columns), clip / "topics" / "ego_state.parquet")
    return str(clip)


def _straight_clip(tmp_path, *, yaw0=0.0, speed=2.0, yaw_rate=0.0, accel_slope=0.0,
                    loc_hz=100, seconds=6.0):
    """Straight world path at ``speed`` m/s along the ``yaw0`` heading."""
    ts_us = T0 + np.arange(0, int(seconds * loc_hz) + 1) * (1_000_000 // loc_hz)
    t = (ts_us - T0) / 1e6
    x = speed * t * np.cos(yaw0)
    y = speed * t * np.sin(yaw0)
    yaw = np.full(len(ts_us), yaw0)
    return _write_clip(
        tmp_path, ts_us=ts_us, x=x, y=y, yaw=yaw,
        speed=speed + accel_slope * t, yaw_rate=np.full(len(ts_us), yaw_rate),
    ), ts_us


def _data(clip, anchor_us, horizon=10, seed_gt=True):
    data = {
        DatasetKey.SAMPLE_ID: "s0",
        DatasetKey.CLIP_URI: clip,
        DatasetKey.ANCHOR_TIMESTAMP_US: int(anchor_us),
    }
    if seed_gt:
        data[DatasetKey.RAW_GT_TRAJECTORY] = np.full((horizon, 3), 7.0, dtype=np.float32)
        data[DatasetKey.RAW_TRAJECTORY_VALID_MASK] = np.ones(horizon, dtype=np.int8)
    return data


ANCHOR_US = T0 + 1_000_000  # 1 s into the clip


def test_channels_and_ego_frame_transform(tmp_path):
    clip, _ = _straight_clip(tmp_path, speed=2.0)
    proc = TrajectoryProcessor(future_len=10, past_len=1, dt_pred_us=DT_US, fde_check="off")
    out = proc.process(_data(clip, ANCHOR_US))

    # straight world motion at 2 m/s, heading 0 -> ego dx = 0.2 * k, dy = 0
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY][:, 0], 0.2 * np.arange(1, 11), atol=1e-5)
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY][:, 1], 0.0, atol=1e-6)
    assert out[DatasetKey.TRAJECTORY_DT_S] == pytest.approx(0.1)

    # v_lon is a SPEED magnitude; constant speed -> zero a_lon, zero dyaw/kappa
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_VLON], 2.0, atol=1e-5)
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_ALON], 0.0, atol=1e-5)
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_DYAW], 0.0, atol=1e-6)
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_KAPPA], 0.0, atol=1e-6)
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_VXVY][:, 0], 2.0, atol=1e-5)
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_VXVY][:, 1], 0.0, atol=1e-6)

    # current frame: ego-frame origin + integration initial condition
    np.testing.assert_allclose(out[DatasetKey.LOCAL_TRAJECTORY], 0.0, atol=1e-6)
    assert out[DatasetKey.LOCAL_TRAJECTORY_WJD].tolist() == [[pytest.approx(2.0)]]
    np.testing.assert_allclose(out[DatasetKey.EGO_CURRENT_STATE], [0, 0, 0, 2.0, 0, 0], atol=1e-5)

    # past grid = past_len + 1 points (current frame included)
    assert out[DatasetKey.PAST_TRAJECTORY].shape == (2, 2)
    np.testing.assert_allclose(out[DatasetKey.PAST_TRAJECTORY][0], [-0.2, 0.0], atol=1e-5)

    # 18-column e2e schema, current frame first, dkappa / jerk zero-filled
    smoothed = out[DatasetKey.SMOOTHED_EGO_FUTURE]
    assert smoothed.shape == (11, 18)
    np.testing.assert_allclose(smoothed[:, 12:14], 0.0)


def test_rotated_anchor_frame(tmp_path):
    """A world path along +y with yaw0 = pi/2 must land on the ego +x axis."""
    clip, _ = _straight_clip(tmp_path, yaw0=np.pi / 2, speed=2.0)
    proc = TrajectoryProcessor(future_len=5, dt_pred_us=DT_US, fde_check="off")
    out = proc.process(_data(clip, ANCHOR_US, horizon=5))
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY][:, 0], 0.2 * np.arange(1, 6), atol=1e-5)
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY][:, 1], 0.0, atol=1e-5)
    # relative yaw is zero -> vxvy stays on the ego x axis
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_VXVY][:, 0], 2.0, atol=1e-5)


def test_kinematic_channels_from_ego_state(tmp_path):
    clip, _ = _straight_clip(tmp_path, speed=2.0, yaw_rate=0.1, accel_slope=0.5)
    proc = TrajectoryProcessor(future_len=5, dt_pred_us=DT_US, fde_check="off",
                               accel_source="diff", kappa_upsample_ratio=10)
    out = proc.process(_data(clip, ANCHOR_US, horizon=5))

    # a_lon comes from differencing the SAMPLED speed
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_ALON], 0.5, atol=1e-4)
    # dyaw is the RAW yaw rate (never recovered from kappa * v)
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_DYAW], 0.1, atol=1e-6)
    # kappa = yaw_rate / max(1, |v|), stored with the e2e 1/10 upsample ratio
    v = out[DatasetKey.FUTURE_TRAJECTORY_VLON]
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_KAPPA],
                               10.0 * 0.1 / np.maximum(1.0, np.abs(v)), atol=1e-4)


def test_accel_column_preferred_when_present(tmp_path):
    ts_us = T0 + np.arange(0, 601) * 10_000
    t = (ts_us - T0) / 1e6
    clip = _write_clip(
        tmp_path, ts_us=ts_us, x=2.0 * t, y=np.zeros_like(t), yaw=np.zeros_like(t),
        speed=np.full(len(ts_us), 2.0), yaw_rate=np.zeros(len(ts_us)),
        accel=np.full(len(ts_us), 1.25),
    )
    proc = TrajectoryProcessor(future_len=3, dt_pred_us=DT_US, fde_check="off", accel_source="column",
                               accel_column="accel_lon")
    out = proc.process(_data(clip, ANCHOR_US, horizon=3))
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_ALON], 1.25, atol=1e-6)


def test_timestamp_gate_masks_far_steps(tmp_path):
    """1 Hz ego_state: the 0.1..0.5 s grid points are beyond the 0.05 s gate."""
    clip, loc_ts = _straight_clip(tmp_path, speed=2.0, loc_hz=1)
    proc = TrajectoryProcessor(
        future_len=5, dt_pred_us=DT_US, timestamp_diff_threshold=0.05, overflow="mask", fde_check="off"
    )
    out = proc.process(_data(clip, ANCHOR_US, horizon=5))
    mask = out[DatasetKey.RAW_TRAJECTORY_VALID_MASK]
    assert mask.sum() == 0  # every step is beyond the gate
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY], 0.0, atol=1e-6)


def test_gap_inside_horizon_masks_everything_after_it(tmp_path):
    """Rows resume after a 0.5 s ego_state gap: the later rows are a discontinuous
    jump (and a spurious a_lon), so the valid mask must be a prefix."""
    ts_us = T0 + np.concatenate([np.arange(0, 16) * 100_000, np.arange(20, 31) * 100_000])  # 0-1.5 s, 2.0-3.0 s
    speed = np.where(ts_us < T0 + 2_000_000, 2.0, 4.0).astype(np.float32)
    x = np.concatenate([np.cumsum(np.full(16, 0.2)), np.cumsum(np.full(11, 0.4)) + 3.2])
    clip = _write_clip(tmp_path, ts_us=ts_us, x=x, y=np.zeros(len(ts_us)), yaw=np.zeros(len(ts_us)),
                      speed=speed, yaw_rate=np.zeros(len(ts_us)))
    proc = TrajectoryProcessor(
        future_len=10, dt_pred_us=DT_US, timestamp_diff_threshold=0.05, overflow="mask", fde_check="off"
    )
    out = proc.process(_data(clip, ANCHOR_US, horizon=10))

    mask = out[DatasetKey.RAW_TRAJECTORY_VALID_MASK]
    assert mask.tolist() == [1] * 5 + [0] * 5  # 1.1..1.5 s only; 1.6 s is 0.1 s from any row
    np.testing.assert_allclose(out[DatasetKey.RAW_GT_TRAJECTORY][5:], 0.0, atol=1e-6)
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_ALON][:5], 0.0, atol=1e-5)
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_VLON][:5], 2.0, atol=1e-5)
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_ALON][5:], 0.0, atol=1e-6)


def test_coarse_ego_state_diff_accel_no_sawtooth(tmp_path):
    """When ego_state rows are ~180 ms apart (<= 100 ms from every 0.1 s grid point),
    accel_source='diff' must not produce 0 <-> 2x sawtooth spikes from repeated nearest_rows."""
    ts_us = T0 + np.arange(0, 3_000_001, 180_000, dtype=np.int64)  # ~5.56 Hz
    t = (ts_us - T0) / 1e6
    a_true = -2.0
    v0 = 10.0
    speed = (v0 + a_true * t).astype(np.float32)
    x = v0 * t + 0.5 * a_true * (t ** 2)
    clip = _write_clip(
        tmp_path,
        ts_us=ts_us,
        x=x,
        y=np.zeros(len(ts_us)),
        yaw=np.zeros(len(ts_us)),
        speed=speed,
        yaw_rate=np.zeros(len(ts_us)),
    )
    proc = TrajectoryProcessor(
        future_len=10,
        dt_pred_us=DT_US,
        timestamp_diff_threshold=0.1,
        overflow="mask",
        accel_source="diff",
        fde_check="off",
    )
    out = proc.process(_data(clip, ANCHOR_US, horizon=10))
    alon = out[DatasetKey.FUTURE_TRAJECTORY_ALON].reshape(-1)
    np.testing.assert_allclose(alon, a_true, atol=1e-4)


def test_overflow_error_policy_raises(tmp_path):
    clip, _ = _straight_clip(tmp_path, speed=2.0, loc_hz=1)
    proc = TrajectoryProcessor(future_len=5, dt_pred_us=DT_US, overflow="error", fde_check="off")
    with pytest.raises(ValueError, match="exceeds"):
        proc.process(_data(clip, ANCHOR_US, horizon=5))


def test_overflow_nearest_matches_ingest(tmp_path):
    """``nearest`` keeps the ingest-side lookup verbatim (no gating)."""
    clip, ts_us = _straight_clip(tmp_path, speed=2.0, loc_hz=1)
    proc = TrajectoryProcessor(future_len=5, dt_pred_us=DT_US, overflow="nearest", fde_check="off")
    out = proc.process(_data(clip, ANCHOR_US, horizon=5))
    xy = np.stack([2.0 * (ts_us - T0) / 1e6, np.zeros(len(ts_us))], axis=1)
    ref_i = int(np.clip(np.searchsorted(ts_us, ANCHOR_US), 0, len(ts_us) - 1))
    traj, _ = gt_future_traj_ego(ts_us, xy, np.zeros(len(ts_us)), ref_i, ANCHOR_US, DT_US, 5)
    np.testing.assert_allclose(out[DatasetKey.RAW_GT_TRAJECTORY], traj, atol=1e-6)


def test_write_back_is_bit_identical_to_ingest_gt(tmp_path):
    clip, ts_us = _straight_clip(tmp_path, speed=2.0, yaw0=0.3)
    proc = TrajectoryProcessor(future_len=8, dt_pred_us=DT_US, fde_check="off")
    out = proc.process(_data(clip, ANCHOR_US, horizon=8))

    t = (ts_us - T0) / 1e6
    xy = np.stack([2.0 * t * np.cos(0.3), 2.0 * t * np.sin(0.3)], axis=1)
    ref_i = int(np.clip(np.searchsorted(ts_us, ANCHOR_US), 0, len(ts_us) - 1))
    traj, valid = gt_future_traj_ego(ts_us, xy, np.full(len(ts_us), 0.3), ref_i,
                                      ANCHOR_US, DT_US, 8)
    assert np.array_equal(out[DatasetKey.RAW_GT_TRAJECTORY], traj)
    assert np.array_equal(out[DatasetKey.RAW_TRAJECTORY_VALID_MASK], valid)


def test_write_back_disabled_keeps_dataset_gt(tmp_path):
    clip, _ = _straight_clip(tmp_path)
    proc = TrajectoryProcessor(future_len=4, dt_pred_us=DT_US, fde_check="off", write_back_gt=False)
    out = proc.process(_data(clip, ANCHOR_US, horizon=4))
    np.testing.assert_allclose(out[DatasetKey.RAW_GT_TRAJECTORY], 7.0)


def test_axay_diff_modes_and_normalization(tmp_path):
    clip, _ = _straight_clip(tmp_path, speed=2.0, accel_slope=0.5)
    fwd = TrajectoryProcessor(future_len=5, dt_pred_us=DT_US, fde_check="off",
                              accel_source="diff", axay_diff_mode="forward").process(_data(clip, ANCHOR_US, horizon=5))
    trap = TrajectoryProcessor(future_len=5, dt_pred_us=DT_US, fde_check="off",
                               accel_source="diff", axay_diff_mode="trapezoidal").process(_data(clip, ANCHOR_US, horizon=5))
    np.testing.assert_allclose(fwd[DatasetKey.FUTURE_TRAJECTORY_AXAY][:, 0], 0.5, atol=1e-4)
    np.testing.assert_allclose(trap[DatasetKey.FUTURE_TRAJECTORY_AXAY][:, 0], 0.5, atol=1e-4)

    stats = tmp_path / "stats.json"
    stats.write_text(json.dumps({
        "mode": "q99", "T_hist": 1, "D_state": 6, "T_pred": 5, "D_action": 3,
        "ego_state": {"q01": [0.0] * 6, "q99": [10.0] * 6},
        "trajectory": {"q01": [-1.0] * 3, "q99": [1.0] * 3},
    }), encoding="utf-8")
    norm_proc = TrajectoryProcessor(stats_path=str(stats), dt_pred_us=DT_US, fde_check="off")
    out = norm_proc.process(_data(clip, ANCHOR_US, horizon=5))
    assert out[DatasetKey.EGO_STATE_TENSOR].shape == (1, 6)
    assert out[DatasetKey.GT_TRAJECTORY_NORM].shape == (5, 3)
    assert out[DatasetKey.TRAJECTORY_MASK].dtype.is_floating_point is False
    recovered = norm_proc.denormalize_trajectory(out[DatasetKey.GT_TRAJECTORY_NORM].numpy())
    assert recovered.shape == (5, 3)
    assert "speed=" in norm_proc.state2str(out[DatasetKey.EGO_STATE_TENSOR].numpy())


def test_fde_consistency_check_drops_inconsistent_sample(tmp_path):
    """ego_motion says standstill while localization moves -> rollout != GT xy."""
    clip = _inconsistent_clip(tmp_path)
    kwargs = dict(future_len=10, dt_pred_us=DT_US, fde_horizons_s=(0.5, 1.0),
                  fde_thresholds_m=(0.5, 1.0))
    with pytest.raises(ValueError, match="consistency check failed"):
        TrajectoryProcessor(fde_check="drop", **kwargs).process(_data(clip, ANCHOR_US))


def test_fde_consistency_check_warns(caplog, tmp_path):
    import logging

    clip = _inconsistent_clip(tmp_path)
    proc = TrajectoryProcessor(future_len=10, dt_pred_us=DT_US, fde_check="warn",
                               fde_horizons_s=(0.5, 1.0), fde_thresholds_m=(0.5, 1.0))
    logger_name = "openwam.dataloader.preprocessors.trajectory_processor"
    with caplog.at_level(logging.WARNING, logger=logger_name):
        proc.process(_data(clip, ANCHOR_US))
    assert any("consistency check failed" in record.getMessage() for record in caplog.records)


def _inconsistent_clip(tmp_path):
    """ego_state reports standstill while x moves at 8 m/s."""
    ts_us = T0 + np.arange(0, 601) * 10_000
    t = (ts_us - T0) / 1e6
    return _write_clip(
        tmp_path, ts_us=ts_us, x=8.0 * t, y=np.zeros_like(t), yaw=np.zeros_like(t),
        speed=np.zeros(len(ts_us)), yaw_rate=np.zeros(len(ts_us)),
    )


def test_fde_check_passes_for_consistent_sample(tmp_path):
    """ego_state speed matches position rate -> rollout reproduces xy."""
    ts_us = T0 + np.arange(0, 601) * 10_000
    t = (ts_us - T0) / 1e6
    clip = _write_clip(
        tmp_path, ts_us=ts_us, x=2.0 * t, y=np.zeros_like(t), yaw=np.zeros_like(t),
        speed=np.full(len(ts_us), 2.0), yaw_rate=np.zeros(len(ts_us)),
    )
    proc = TrajectoryProcessor(future_len=10, dt_pred_us=DT_US, fde_check="drop",
                               fde_horizons_s=(0.5, 1.0), fde_thresholds_m=(0.5, 1.0))
    proc.process(_data(clip, ANCHOR_US))  # must not raise


def test_requires_clip_and_anchor():
    proc = TrajectoryProcessor(future_len=3)
    with pytest.raises(ValueError, match="requires clip_uri"):
        proc.process({DatasetKey.CLIP_URI: "", DatasetKey.ANCHOR_TIMESTAMP_US: None})


def test_construction_validation(tmp_path):
    with pytest.raises(ValueError, match="provide stats_path or a positive future_len"):
        TrajectoryProcessor()
    with pytest.raises(ValueError, match="unknown overflow"):
        TrajectoryProcessor(future_len=3, overflow="nope")
    with pytest.raises(ValueError, match="unknown accel_source"):
        TrajectoryProcessor(future_len=3, accel_source="nope")
    with pytest.raises(ValueError, match="unknown fde_check"):
        TrajectoryProcessor(future_len=3, fde_check="nope")

    stats = tmp_path / "stats.json"
    stats.write_text(json.dumps({"mode": "min_max", "T_hist": 1, "D_state": 1,
                                 "T_pred": 5, "D_action": 3,
                                 "ego_state": {"min": [0.0], "max": [1.0]},
                                 "trajectory": {"min": [0.0] * 3, "max": [1.0] * 3}}),
                     encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees with stats T_pred"):
        TrajectoryProcessor(stats_path=str(stats), future_len=9)
