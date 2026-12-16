"""TopicSyncProcessor sampling: nearest / linear + rotation formats (poses.py)."""

import numpy as np
import pytest

from openwam.dataloader.preprocessors.constant import DatasetKey
from openwam.dataloader.preprocessors.topic_sync_processor import TopicSyncProcessor
from openwam.dataloader.utils.poses import (
    interpolate_rows,
    quat_wxyz_to_rot6d,
    resolve_rotation_blocks,
    slerp_wxyz,
)

TIMES = np.array([0, 10], dtype=np.int64)


def quat_z(angle):
    return np.array([[np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)]])


def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def pose_z(angle, x):
    matrix = np.eye(4)
    matrix[:3, :3] = rot_z(angle)
    matrix[0, 3] = x
    return matrix.reshape(1, 16)


def write_clip(root, columns):
    import pyarrow as pa
    import pyarrow.parquet as pq

    clip = root / "raw_clips" / "clipA"
    (clip / "topics").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"timestamp_ns": TIMES.tolist(), **{k: np.asarray(v).tolist() for k, v in columns.items()}}),
        clip / "topics" / "ego_motion.parquet",
    )
    return str(clip)


def run(clip_uri, query_ns, **kwargs):
    data = {
        DatasetKey.CLIP_URI: clip_uri,
        DatasetKey.FRAME_TIMESTAMPS_NS: np.asarray(query_ns, dtype=np.int64),
    }
    return TopicSyncProcessor(**kwargs).process(data)[DatasetKey.RAW_EGO_HISTORY]


def test_nearest_takes_the_closer_row_without_blending():
    values = np.array([[0.0], [10.0]], dtype=np.float32)
    query = np.array([3, 7], dtype=np.int64)
    nearest, dist = interpolate_rows(TIMES, query, values, interp="nearest")
    linear, _ = interpolate_rows(TIMES, query, values, interp="linear")
    assert nearest.reshape(-1).tolist() == [0.0, 10.0]
    assert linear.reshape(-1) == pytest.approx([3.0, 7.0])
    assert dist.tolist() == [3, 3]


def test_slerp_midpoint_and_shortest_arc():
    q0, q1 = quat_z(0.0), quat_z(np.pi / 2)
    assert np.allclose(slerp_wxyz(q0, q1, np.array([0.5])), quat_z(np.pi / 4), atol=1e-6)
    # q and -q are the same rotation: the negated end must not take the long arc
    assert np.allclose(slerp_wxyz(q0, -q1, np.array([0.5])), quat_z(np.pi / 4), atol=1e-6)


def test_rotmat_interpolation_stays_on_so3():
    values = np.concatenate([rot_z(0.0).reshape(1, 9), rot_z(np.pi / 2).reshape(1, 9)])
    blocks = resolve_rotation_blocks(["rot"], [9], {"rot": "rotmat"})
    out, _ = interpolate_rows(TIMES, np.array([5]), values, interp="linear", rot_blocks=blocks)
    out = out.reshape(3, 3)
    assert np.allclose(out.T @ out, np.eye(3), atol=1e-5)
    assert np.isclose(np.linalg.det(out), 1.0, atol=1e-5)
    assert np.allclose(out, rot_z(np.pi / 4), atol=1e-5)
    plain, _ = interpolate_rows(TIMES, np.array([5]), values, interp="linear")
    plain = plain.reshape(3, 3)
    assert not np.allclose(plain.T @ plain, np.eye(3), atol=1e-3)


def test_pose_matrix_keeps_translation_and_bottom_row():
    values = np.concatenate([pose_z(0.0, 0.0), pose_z(np.pi / 2, 4.0)])
    blocks = resolve_rotation_blocks(["pose"], [16], {"pose": "pose_matrix"})
    out, _ = interpolate_rows(TIMES, np.array([5]), values, interp="linear", rot_blocks=blocks)
    out = out.reshape(4, 4)
    assert np.allclose(out[:3, :3].T @ out[:3, :3], np.eye(3), atol=1e-5)
    assert np.isclose(np.linalg.det(out[:3, :3]), 1.0, atol=1e-5)
    assert np.allclose(out[:3, 3], [2.0, 0.0, 0.0], atol=1e-5)
    assert np.allclose(out[3], [0.0, 0.0, 0.0, 1.0])


def test_rotation_columns_follow_interp(tmp_path):
    clip = write_clip(tmp_path, {"rot": np.concatenate([rot_z(0.0).reshape(1, 9), rot_z(np.pi / 2).reshape(1, 9)])})
    nearest = run(clip, [5], rotation_columns={"rot": "rotmat"}).reshape(3, 3)
    linear = run(clip, [5], rotation_columns={"rot": "rotmat"}, interp="linear").reshape(3, 3)
    assert np.allclose(nearest, rot_z(0.0), atol=1e-6)  # no blending, no projection
    assert np.allclose(linear, rot_z(np.pi / 4), atol=1e-5)


def test_rot6d_source_converts_after_sampling(tmp_path):
    quats = np.concatenate([quat_z(0.0), quat_z(np.pi / 2)])
    clip = write_clip(tmp_path, {"speed": [0.0, 10.0], "quat": quats})
    out = run(clip, [5], rot6d_source="quat")  # nearest -> the closer (lo) row
    assert out.shape == (1, 7)
    assert np.allclose(out[0, 0], 0.0)
    assert np.allclose(out[0, 1:], quat_wxyz_to_rot6d(quat_z(0.0)), atol=1e-6)


def test_zero_fill_clears_rotation_block(tmp_path):
    clip = write_clip(tmp_path, {"quat": np.concatenate([quat_z(0.0), quat_z(np.pi / 2)])})
    out = run(clip, [5_000_000], tolerance_us=1, overflow="zero_fill",
              rotation_columns={"quat": "quat_wxyz"}, interp="linear")
    assert np.allclose(out, 0.0)


def test_unknown_interp_and_format_fail_fast():
    with pytest.raises(ValueError, match="unknown interp"):
        TopicSyncProcessor(interp="cubic")
    with pytest.raises(ValueError, match="unknown rotation format"):
        TopicSyncProcessor(rotation_columns={"rot": "quat_wxyz_w"})


def test_rotation_column_must_exist_with_matching_width(tmp_path):
    clip = write_clip(tmp_path, {"quat": np.concatenate([quat_z(0.0), quat_z(np.pi / 2)])})
    with pytest.raises(ValueError, match="not in topic columns"):
        run(clip, [5], rotation_columns={"nope": "quat_wxyz"})
    with pytest.raises(ValueError, match="expects width 9, got 4"):
        run(clip, [5], rotation_columns={"quat": "rotmat"})
