"""``tools/ingest_lance.py`` + ``utils.ingest.build_driving_index`` on a
synthetic 30s @ 10 Hz storage root.

The lance WRITE path needs the lance package (absent on robot-only hosts); the
dry-run / ``write_lance=False`` path covers anchor matching (the index now
stores ONE current keyframe per camera), ego-frame GT projection, instruction
folding, and ``dataset_statistics.json`` emission — everything except the final
``lance.write_dataset``.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.integration.conftest_driving import build_synthetic_clip

REPO_ROOT = Path(__file__).resolve().parents[2]

# 30s clip @ 10 Hz -> frame idx = t * 10; anchors at 3/10/17/24s (start 3s +
# stride 7s) land on frames 30/100/170/240 -> exactly 4 keyframe rows.
INGEST_ARGS = (
    "--anchor-start-us", "3000000", "--anchor-stride-us", "7000000",
    "--t-pred", "60", "--dt-pred-us", "100000", "--rot6d-source", "yaw_quat",
)
EXPECTED_FRAMES = [30, 100, 170, 240]


@pytest.fixture(scope="module")
def storage(tmp_path_factory):
    return build_synthetic_clip(tmp_path_factory.mktemp("ingest"))


def run_ingest(root, *extra):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "ingest_lance.py"),
         "--storage-root", str(root), "--dataset-name", "dsA",
         "--cams", "cam_front", *INGEST_ARGS, "--dry-run", *extra],
        capture_output=True, text=True, cwd=str(REPO_ROOT),
    )


def test_dry_run_writes_stats_and_reports_samples(storage):
    result = run_ingest(storage["root"])
    assert result.returncode == 0, result.stderr
    assert "[dry-run] 4 samples" in result.stdout  # 30s clip, anchors at 3/10/17/24s

    stats = json.loads((storage["root"] / "dataset_statistics.json").read_text())
    # speed + yaw_rate + rot6d(6) after the quat conversion
    assert stats["D_state"] == 8
    assert (stats["T_hist"], stats["T_pred"], stats["D_action"]) == (1, 60, 3)
    for key in ("min", "max", "q01", "q99", "mean", "std"):
        assert len(stats["ego_state"][key]) == 8
        assert len(stats["trajectory"][key]) == 3


def test_no_lance_write_in_dry_run(storage):
    run_ingest(storage["root"])
    # The dry-run dataset must not be materialized as a lance index.
    assert not (storage["root"] / "lance_indices" / "dsA.lance").exists()


def test_build_driving_index_stores_single_current_frame(storage):
    """``write_lance=False``: 4 rows, each storing ONE current keyframe index per
    camera, a full 60-step future trajectory, and an all-valid mask."""
    from openwam.dataloader.utils.ingest import build_driving_index

    result = build_driving_index(
        storage["root"], "dsB", ["cam_front"],
        anchor_start_us=3_000_000, anchor_stride_us=7_000_000,
        t_pred=60, dt_pred_us=100_000, rot6d_source="yaw_quat",
        write_lance=False,
    )
    rows = result["rows"]
    assert result["lance_uri"] is None
    assert len(rows) == 4
    assert [r["cam_frame_offsets"]["cam_front"][0] for r in rows] == EXPECTED_FRAMES
    for row in rows:
        assert len(row["cam_frame_offsets"]["cam_front"]) == 1  # current frame only
        assert len(row["gt_future_traj_ego"]) == 60 * 3
        assert len(row["valid_mask"]) == 60
        assert sum(row["valid_mask"]) == 60  # 30s localization covers the 6s future
    # Real projected trajectory is non-degenerate (straight cruise + slight wiggle).
    traj = rows[0]["gt_future_traj_ego"]
    assert max(abs(v) for v in traj) > 0.0


def test_build_driving_index_writes_lance(storage):
    lance = pytest.importorskip("lance", reason="driving extra (pylance) not installed")
    from openwam.dataloader.utils.ingest import build_driving_index

    result = build_driving_index(
        storage["root"], "dsC", ["cam_front"],
        anchor_start_us=3_000_000, anchor_stride_us=7_000_000,
        t_pred=60, dt_pred_us=100_000, rot6d_source="yaw_quat",
        write_lance=True,
    )
    uri = result["lance_uri"]
    assert uri is not None and Path(uri).exists()
    table = lance.dataset(uri).to_table()
    assert table.num_rows == 4
    row0 = table.slice(0, 1).to_pylist()[0]
    assert len(row0["cam_frame_offsets"]["cam_front"]) == 1
    assert len(row0["gt_future_traj_ego"]) == 180


def test_ingest_state_stats_match_topic_sync(storage):
    """ingest samples the ego state with the same rules as the runtime processor.

    Anchors are offset by 0.5ms so they fall BETWEEN ego_motion rows (1 kHz), which
    makes ``linear`` a real blend and not a row lookup.
    """
    from openwam.dataloader.preprocessors.constant import DatasetKey
    from openwam.dataloader.preprocessors.topic_sync_processor import TopicSyncProcessor
    from openwam.dataloader.utils.ingest import build_driving_index

    means = {}
    for interp in ("nearest", "linear"):
        result = build_driving_index(
            storage["root"], f"dsParity{interp}", ["cam_front"],
            anchor_start_us=3_000_500, anchor_stride_us=7_000_000,
            t_pred=60, dt_pred_us=100_000, rot6d_source="yaw_quat",
            interp=interp, write_lance=False,
        )
        anchors_ns = np.array([row["anchor_timestamp_us"] * 1000 for row in result["rows"]], dtype=np.int64)
        data = {DatasetKey.CLIP_URI: str(storage["clip"]), DatasetKey.FRAME_TIMESTAMPS_NS: anchors_ns}
        history = TopicSyncProcessor(rot6d_source="yaw_quat", interp=interp).process(data)[DatasetKey.RAW_EGO_HISTORY]
        means[interp] = np.asarray(result["stats"]["ego_state"]["mean"])
        assert np.allclose(history.mean(axis=0), means[interp], atol=1e-5)
    assert not np.allclose(means["nearest"], means["linear"])
