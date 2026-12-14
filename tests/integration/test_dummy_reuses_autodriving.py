"""``DummyDrivingDataset`` reuses the REAL ``AutoDrivingDataset`` production path.

The dummy is no longer a parallel implementation: it bootstraps a synthetic 30s
clip + a genuine Lance index (via the shared ``utils.ingest.build_driving_index``)
and then inherits the entire production read path. These tests assert that:

- the bootstrap writes a real ``.lance`` (4 keyframe rows) + real stats;
- the instance IS an ``AutoDrivingDataset``;
- ``__getitem__`` runs the inherited chain and yields a REAL (non-zero)
  projected future trajectory plus the 4-frame temporal window
  (current frame + ``{-3, -6, -9}``).
"""

import json

import numpy as np
import pytest

pytest.importorskip("lance", reason="driving extra (pylance) not installed")

from openwam.contracts.config_schema import PreprocessorChainConfig, ProcessorSpec
from openwam.dataloader.dataset.driving.autodriving_dataset import AutoDrivingDataset
from openwam.dataloader.dataset.driving.dummy_dataset import DummyDrivingDataset
from openwam.dataloader.utils.synthetic_clip import CAMERA_LAYOUT

DATASET_NAME = "dummy_driving_v0"


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("dummy_reuse")
    stats = root / "dataset_statistics.json"
    chain = PreprocessorChainConfig(chain=[
        ProcessorSpec(name="VideoDecodeProcessor", kwargs={"history_offsets": [-3, -6, -9]}),
        ProcessorSpec(name="TopicSyncProcessor", kwargs={"t_hist": 3, "stride_us": 50_000,
                                                 "rot6d_source": "yaw_quat"}),
        ProcessorSpec(name="EgoStateProcessor", kwargs={"stats_path": str(stats)}),
        ProcessorSpec(name="MultiViewImageProcessor", kwargs={"mode": "standard_tensor"}),
    ])
    ds = DummyDrivingDataset(
        dataset_dir=str(root), stats_path=str(stats), preprocessor_chain=chain,
        num_samples=4, name=DATASET_NAME, dataset_name=DATASET_NAME,
    )
    return root, stats, ds


def test_dummy_is_autodriving_subclass(setup):
    _, _, ds = setup
    assert isinstance(ds, AutoDrivingDataset)


def test_bootstrap_writes_real_lance_index_and_stats(setup):
    import lance

    root, stats, ds = setup
    lance_uri = root / "lance_indices" / f"{DATASET_NAME}.lance"
    assert lance_uri.is_dir() or lance_uri.exists()
    assert stats.is_file()

    table = lance.dataset(str(lance_uri)).to_table()
    assert table.num_rows == 4  # keyframes at t=3/10/17/24s
    offsets = table.column("cam_frame_offsets")[0].as_py()
    assert set(offsets.keys()) == set(CAMERA_LAYOUT)
    # The index stores ONE current keyframe index per camera (no baked window).
    assert all(len(v) == 1 for v in offsets.values())
    assert len(ds) == 4


def test_stats_are_real_and_consistent(setup):
    _, stats, ds = setup
    s = json.loads(stats.read_text())
    assert s["T_pred"] == 60 and s["D_action"] == 3 and s["D_state"] == 8
    assert ds.action_dim == 3
    # gt-width validation in AutoDrivingDataset.__init__ already passed; the
    # trajectory stats are genuinely computed (non-degenerate dx column).
    assert s["trajectory"]["max"][0] > s["trajectory"]["min"][0]


def test_getitem_runs_production_path_with_real_gt_and_4_frames(setup):
    _, _, ds = setup
    ctx = ds[0]

    # 4-frame temporal window (current + {-3,-6,-9}) per camera, standard_tensor.
    assert ctx.pixel_values_by_cam is not None
    assert set(ctx.pixel_values_by_cam.keys()) == set(CAMERA_LAYOUT)
    for tensor in ctx.pixel_values_by_cam.values():
        assert tensor.shape[0] == 4  # T = 1 + len(history_offsets)

    # ego history [t_hist=3, D_state=8] through the inherited topic_sync+ego_state.
    assert tuple(ctx.ego_state_tensor.shape) == (3, 8)

    # Real projected future trajectory [T_pred=60, D_action=3], fully valid and
    # NOT all-zero (genuine localization projection, unlike the old zero stub).
    assert tuple(ctx.gt_trajectory_norm.shape) == (60, 3)
    assert bool(ctx.trajectory_mask.all())
    assert float(np.abs(ctx.gt_trajectory_norm.numpy()).max()) > 0.0
