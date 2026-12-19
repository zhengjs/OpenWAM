"""Track B worker chain on a synthetic clip: decode → sync → ego_state → image
(spec_data_zh.md §5 end-to-end, CPU, no lance required)."""

import json

import numpy as np
import pytest
import torch

from openwam.contracts.config_schema import PreprocessorChainConfig, ProcessorSpec
from openwam.dataloader.utils.clip_reader import ClipReader
from openwam.dataloader.preprocessors import PreProcessorPipeline
from tests.integration.conftest_driving import build_synthetic_clip
from openwam.dataloader.preprocessors.constant import DatasetKey


@pytest.fixture(scope="module")
def storage(tmp_path_factory):
    return build_synthetic_clip(tmp_path_factory.mktemp("trackb_chain"))


def make_stats(storage, d_state=6):
    path = storage["root"] / "stats.json"
    path.write_text(json.dumps({
        "mode": "min_max",
        "ego_state": {"min": [-10.0] * d_state, "max": [10.0] * d_state},
        "trajectory": {"min": [-1.0] * 3, "max": [1.0] * 3},
        "T_hist": 3, "D_state": d_state, "T_pred": 3, "D_action": 3,
    }), encoding="utf-8")
    return str(path)


def make_data(storage):
    ts = storage["ts"]
    return {
        DatasetKey.SAMPLE_ID: "s0", "clip_uri": str(storage["clip"]),
        DatasetKey.ANCHOR_TIMESTAMP_US: int(ts[3]) + 500,
        DatasetKey.CAM_FRAME_OFFSETS: {"cam_front": [2, 3, 4, 5, 6, 7]}, "source_name": "ds",
        DatasetKey.RAW_GT_TRAJECTORY: np.zeros((3, 3), dtype=np.float32),
        DatasetKey.RAW_TRAJECTORY_VALID_MASK: np.ones(3, dtype=np.int8),
    }


def build_chain(storage):
    chain = PreprocessorChainConfig(chain=[
        ProcessorSpec(name="VideoDecodeProcessor"),
        ProcessorSpec(name="TrajectoryProcessor", kwargs={
            "stats_path": make_stats(storage),
            "fde_check": "off",
        }),
        ProcessorSpec(name="MultiViewImageProcessor", kwargs={"mode": "standard_tensor"}),
    ])
    return PreProcessorPipeline.from_config(chain)


def test_chain_produces_all_processed_slots(storage):
    out = build_chain(storage).process(make_data(storage))
    assert "raw_images" not in out  # consumed (popped)
    assert out[DatasetKey.PIXEL_VALUES_BY_CAM]["cam_front"].shape == (6, 3, 512, 1024)
    assert 0.0 <= float(out[DatasetKey.PIXEL_VALUES_BY_CAM]["cam_front"].max()) <= 1.0
    # Unified local ego_state: [dx_ego, dy_ego, dyaw, speed, a_lon, yaw_rate] -> (6, 6)
    assert out[DatasetKey.EGO_STATE_TENSOR].shape == (6, 6)
    assert out[DatasetKey.GT_TRAJECTORY_NORM].shape == (3, 3)
    assert out[DatasetKey.TRAJECTORY_MASK].tolist() == [True, True, True]
    # per-read-frame timestamps in us: T_obs entries, strictly ascending
    assert out[DatasetKey.FRAME_TIMESTAMPS_US].shape == (6,)
    assert (out[DatasetKey.FRAME_TIMESTAMPS_US][1:] > out[DatasetKey.FRAME_TIMESTAMPS_US][:-1]).all()


def test_ego_state_bounded_after_normalization(storage):
    out = build_chain(storage).process(make_data(storage))
    arr = out[DatasetKey.EGO_STATE_TENSOR].numpy()
    assert np.all(arr >= -1.0) and np.all(arr <= 1.0)


def test_tolerance_gate_error_policy(storage):
    chain = PreprocessorChainConfig(chain=[
        ProcessorSpec(name="TrajectoryProcessor", kwargs={
            "future_len": 3, "timestamp_diff_threshold": 1e-6, "overflow": "error", "fde_check": "off"}),
    ])
    data = make_data(storage)
    with pytest.raises(ValueError, match="exceeds"):
        PreProcessorPipeline.from_config(chain).process(data)


def test_clip_reader_lru_singleton(storage):
    assert ClipReader.instance() is ClipReader.instance()
    handle = ClipReader.instance().handle(str(storage["clip"]))
    again = ClipReader.instance().handle(str(storage["clip"]))
    assert handle is again
