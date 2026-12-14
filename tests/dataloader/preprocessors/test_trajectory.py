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

from openwam.dataloader.preprocessors.constant import DatasetKey
from openwam.dataloader.preprocessors.trajectory_processor import TrajectoryProcessor
from openwam.dataloader.utils.ingest import gt_future_traj_ego

T0 = 1_000_000_000  # ns
DT_US = 100_000     # 0.1 s nominal step


def _write_clip(tmp_path, *, loc_ts=None, x=None, y=None, yaw=None,
                ego_ts=None, speed=None, yaw_rate=None, accel=None):
    """Topics-only clip dir (no video: the trajectory stage never decodes)."""
    clip = tmp_path / "clipA"
    (clip / "topics").mkdir(parents=True, exist_ok=True)
    if loc_ts is not None:
        pq.write_table(pa.table({
            "timestamp_ns": np.asarray(loc_ts, dtype=np.int64).tolist(),
            "x": np.asarray(x, dtype=np.float64).tolist(),
            "y": np.asarray(y, dtype=np.float64).tolist(),
            "yaw": np.asarray(yaw, dtype=np.float64).tolist(),
        }), clip / "topics" / "localization.parquet")
    columns = {
        "timestamp_ns": np.asarray(ego_ts, dtype=np.int64).tolist(),
        "speed": np.asarray(speed, dtype=np.float64).tolist(),
        "yaw_rate": np.asarray(yaw_rate, dtype=np.float64).tolist(),
    }
    if accel is not None:
        columns["accel_lon"] = np.asarray(accel, dtype=np.float64).tolist()
    pq.write_table(pa.table(columns), clip / "topics" / "ego_motion.parquet")
    return str(clip)


def _straight_clip(tmp_path, *, yaw0=0.0, speed=2.0, yaw_rate=0.0, accel_slope=0.0,
                    loc_hz=10, seconds=6.0):
    """Straight world path at ``speed`` m/s along the ``yaw0`` heading."""
    loc_ts = T0 + np.arange(0, int(seconds * loc_hz) + 1) * (1_000_000_000 // loc_hz)
    t = (loc_ts - T0) / 1e9
    x = speed * t * np.cos(yaw0)
    y = speed * t * np.sin(yaw0)
    yaw = np.full(len(loc_ts), yaw0)
    ego_ts = T0 + np.arange(0, int(seconds * 100) + 1) * 10_000_000  # 100 Hz
    te = (ego_ts - T0) / 1e9
    return _write_clip(
        tmp_path, loc_ts=loc_ts, x=x, y=y, yaw=yaw,
        ego_ts=ego_ts, speed=speed + accel_slope * te, yaw_rate=np.full(len(ego_ts), yaw_rate),
    ), loc_ts


def _data(clip, anchor_ns, horizon=10, seed_gt=True):
    data = {
        DatasetKey.SAMPLE_ID: "s0",
        DatasetKey.CLIP_URI: clip,
        DatasetKey.ANCHOR_TIMESTAMP_US: int(anchor_ns) // 1000,
    }
    if seed_gt:
        data[DatasetKey.RAW_GT_TRAJECTORY] = np.full((horizon, 3), 7.0, dtype=np.float32)
        data[DatasetKey.RAW_TRAJECTORY_VALID_MASK] = np.ones(horizon, dtype=np.int8)
    return data


ANCHOR_NS = T0 + 1_000_000_000  # 1 s into the clip


def test_channels_and_ego_frame_transform(tmp_path):
    clip, _ = _straight_clip(tmp_path, speed=2.0)
    proc = TrajectoryProcessor(future_len=10, past_len=1, dt_pred_us=DT_US, fde_check="off")
    out = proc.process(_data(clip, ANCHOR_NS))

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
    out = proc.process(_data(clip, ANCHOR_NS, horizon=5))
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY][:, 0], 0.2 * np.arange(1, 6), atol=1e-5)
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY][:, 1], 0.0, atol=1e-5)
    # relative yaw is zero -> vxvy stays on the ego x axis
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_VXVY][:, 0], 2.0, atol=1e-5)


def test_kinematic_channels_from_ego_motion(tmp_path):
    clip, _ = _straight_clip(tmp_path, speed=2.0, yaw_rate=0.1, accel_slope=0.5)
    proc = TrajectoryProcessor(future_len=5, dt_pred_us=DT_US, fde_check="off",
                               kappa_upsample_ratio=10)
    out = proc.process(_data(clip, ANCHOR_NS, horizon=5))

    # a_lon comes from differencing the SAMPLED speed (no accel column present)
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_ALON], 0.5, atol=1e-4)
    # dyaw is the RAW yaw rate (never recovered from kappa * v)
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_DYAW], 0.1, atol=1e-6)
    # kappa = yaw_rate / max(1, |v|), stored with the e2e 1/10 upsample ratio
    v = out[DatasetKey.FUTURE_TRAJECTORY_VLON]
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_KAPPA],
                               10.0 * 0.1 / np.maximum(1.0, np.abs(v)), atol=1e-4)


def test_accel_column_preferred_when_present(tmp_path):
    loc_ts = T0 + np.arange(0, 61) * 100_000_000
    t = (loc_ts - T0) / 1e9
    ego_ts = T0 + np.arange(0, 601) * 10_000_000
    clip = _write_clip(
        tmp_path, loc_ts=loc_ts, x=2.0 * t, y=np.zeros_like(t), yaw=np.zeros_like(t),
        ego_ts=ego_ts, speed=np.full(len(ego_ts), 2.0), yaw_rate=np.zeros(len(ego_ts)),
        accel=np.full(len(ego_ts), 1.25),
    )
    proc = TrajectoryProcessor(future_len=3, dt_pred_us=DT_US, fde_check="off", accel_source="column",
                               accel_column="accel_lon")
    out = proc.process(_data(clip, ANCHOR_NS, horizon=3))
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY_ALON], 1.25, atol=1e-6)


def test_timestamp_gate_masks_far_steps(tmp_path):
    """1 Hz localization: the 0.1 s grid points are far beyond the 0.1 s gate."""
    clip, loc_ts = _straight_clip(tmp_path, speed=2.0, loc_hz=1)
    proc = TrajectoryProcessor(future_len=5, dt_pred_us=DT_US, overflow="mask", fde_check="off")
    out = proc.process(_data(clip, ANCHOR_NS, horizon=5))
    mask = out[DatasetKey.RAW_TRAJECTORY_VALID_MASK]
    assert mask.sum() == 0  # every step is beyond the gate
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY], 0.0, atol=1e-6)


def test_overflow_error_policy_raises(tmp_path):
    clip, _ = _straight_clip(tmp_path, speed=2.0, loc_hz=1)
    proc = TrajectoryProcessor(future_len=5, dt_pred_us=DT_US, overflow="error", fde_check="off")
    with pytest.raises(ValueError, match="exceeds"):
        proc.process(_data(clip, ANCHOR_NS, horizon=5))


def test_overflow_nearest_matches_ingest(tmp_path):
    """``nearest`` keeps the ingest-side lookup verbatim (no gating)."""
    clip, loc_ts = _straight_clip(tmp_path, speed=2.0, loc_hz=1)
    proc = TrajectoryProcessor(future_len=5, dt_pred_us=DT_US, overflow="nearest", fde_check="off")
    out = proc.process(_data(clip, ANCHOR_NS, horizon=5))
    xy = np.stack([2.0 * (loc_ts - T0) / 1e9, np.zeros(len(loc_ts))], axis=1)
    ref_i = int(np.clip(np.searchsorted(loc_ts, ANCHOR_NS), 0, len(loc_ts) - 1))
    traj, _ = gt_future_traj_ego(loc_ts, xy, np.zeros(len(loc_ts)), ref_i, ANCHOR_NS, DT_US * 1000, 5)
    np.testing.assert_allclose(out[DatasetKey.RAW_GT_TRAJECTORY], traj, atol=1e-6)


def test_write_back_is_bit_identical_to_ingest_gt(tmp_path):
    clip, loc_ts = _straight_clip(tmp_path, speed=2.0, yaw0=0.3)
    proc = TrajectoryProcessor(future_len=8, dt_pred_us=DT_US, fde_check="off")
    out = proc.process(_data(clip, ANCHOR_NS, horizon=8))

    t = (loc_ts - T0) / 1e9
    xy = np.stack([2.0 * t * np.cos(0.3), 2.0 * t * np.sin(0.3)], axis=1)
    ref_i = int(np.clip(np.searchsorted(loc_ts, ANCHOR_NS), 0, len(loc_ts) - 1))
    traj, valid = gt_future_traj_ego(loc_ts, xy, np.full(len(loc_ts), 0.3), ref_i,
                                      ANCHOR_NS, DT_US * 1000, 8)
    assert np.array_equal(out[DatasetKey.RAW_GT_TRAJECTORY], traj)
    assert np.array_equal(out[DatasetKey.RAW_TRAJECTORY_VALID_MASK], valid)


def test_write_back_disabled_keeps_dataset_gt(tmp_path):
    clip, _ = _straight_clip(tmp_path)
    proc = TrajectoryProcessor(future_len=4, dt_pred_us=DT_US, fde_check="off", write_back_gt=False)
    out = proc.process(_data(clip, ANCHOR_NS, horizon=4))
    np.testing.assert_allclose(out[DatasetKey.RAW_GT_TRAJECTORY], 7.0)


def test_missing_localization_degrades(tmp_path):
    """No localization topic: constant shapes, dataset-seeded gt left untouched."""
    ego_ts = T0 + np.arange(0, 601) * 10_000_000
    clip = _write_clip(tmp_path, ego_ts=ego_ts, speed=np.full(len(ego_ts), 2.0),
                       yaw_rate=np.zeros(len(ego_ts)))
    proc = TrajectoryProcessor(future_len=6, dt_pred_us=DT_US, fde_check="off")
    out = proc.process(_data(clip, ANCHOR_NS, horizon=6))

    assert out[DatasetKey.FUTURE_TRAJECTORY].shape == (6, 2)
    assert out[DatasetKey.FUTURE_TRAJECTORY_ALON].shape == (6, 1)
    assert out[DatasetKey.SMOOTHED_EGO_FUTURE].shape == (7, 18)
    np.testing.assert_allclose(out[DatasetKey.FUTURE_TRAJECTORY], 0.0)
    np.testing.assert_allclose(out[DatasetKey.RAW_GT_TRAJECTORY], 7.0)  # untouched


def test_fde_consistency_check_drops_inconsistent_sample(tmp_path):
    """ego_motion says standstill while localization moves -> rollout != GT xy."""
    clip = _inconsistent_clip(tmp_path)
    kwargs = dict(future_len=10, dt_pred_us=DT_US, fde_horizons_s=(0.5, 1.0),
                  fde_thresholds_m=(0.5, 1.0))
    with pytest.raises(ValueError, match="consistency check failed"):
        TrajectoryProcessor(fde_check="drop", **kwargs).process(_data(clip, ANCHOR_NS))


def test_fde_consistency_check_warns(caplog, tmp_path):
    import logging

    clip = _inconsistent_clip(tmp_path)
    proc = TrajectoryProcessor(future_len=10, dt_pred_us=DT_US, fde_check="warn",
                               fde_horizons_s=(0.5, 1.0), fde_thresholds_m=(0.5, 1.0))
    logger_name = "openwam.dataloader.preprocessors.trajectory_processor"
    with caplog.at_level(logging.WARNING, logger=logger_name):
        proc.process(_data(clip, ANCHOR_NS))
    assert any("consistency check failed" in record.getMessage() for record in caplog.records)


def _inconsistent_clip(tmp_path):
    """ego_motion reports standstill while localization cruises at 8 m/s."""
    loc_ts = T0 + np.arange(0, 61) * 100_000_000
    t = (loc_ts - T0) / 1e9
    ego_ts = T0 + np.arange(0, 601) * 10_000_000
    return _write_clip(
        tmp_path, loc_ts=loc_ts, x=8.0 * t, y=np.zeros_like(t), yaw=np.zeros_like(t),
        ego_ts=ego_ts, speed=np.zeros(len(ego_ts)), yaw_rate=np.zeros(len(ego_ts)),
    )


def test_fde_check_passes_for_consistent_sample(tmp_path):
    """ego_motion speed matches the localization rate -> rollout reproduces xy."""
    loc_ts = T0 + np.arange(0, 61) * 100_000_000
    t = (loc_ts - T0) / 1e9
    ego_ts = T0 + np.arange(0, 601) * 10_000_000
    clip = _write_clip(
        tmp_path, loc_ts=loc_ts, x=2.0 * t, y=np.zeros_like(t), yaw=np.zeros_like(t),
        ego_ts=ego_ts, speed=np.full(len(ego_ts), 2.0), yaw_rate=np.zeros(len(ego_ts)),
    )
    proc = TrajectoryProcessor(future_len=10, dt_pred_us=DT_US, fde_check="drop",
                               fde_horizons_s=(0.5, 1.0), fde_thresholds_m=(0.5, 1.0))
    proc.process(_data(clip, ANCHOR_NS))  # must not raise


def test_requires_clip_and_anchor():
    proc = TrajectoryProcessor(future_len=3)
    with pytest.raises(ValueError, match="requires clip_uri"):
        proc.process({DatasetKey.CLIP_URI: "", DatasetKey.ANCHOR_TIMESTAMP_US: None})


def test_construction_validation(tmp_path):
    with pytest.raises(ValueError, match="one of stats_path / future_len"):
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
    with pytest.raises(ValueError, match="does not match T_pred"):
        TrajectoryProcessor(stats_path=str(stats), future_len=9)
