"""EgoStateProcessor (spec_data_zh.md §5): normalization + Fourier + inverses."""

import numpy as np
import pytest
import torch

from openwam.dataloader.preprocessors.ego_state_processor import EgoStateProcessor
from openwam.dataloader.preprocessors.constant import DatasetKey


def make_data(hist, traj=None, mask=None):
    data = {DatasetKey.CLIP_URI: "c", "source_name": "d"}
    if hist is not None:
        data[DatasetKey.RAW_EGO_HISTORY] = hist
    if traj is not None:
        data[DatasetKey.RAW_GT_TRAJECTORY] = traj
    if mask is not None:
        data[DatasetKey.RAW_TRAJECTORY_VALID_MASK] = mask
    return data


def test_minmax_normalization_and_mask_promotion(stats_path):
    data = make_data(
        hist=np.array([[0.5, 0.5, 0.5, 0.5], [1.0, 1.0, 1.0, 1.0]], dtype=np.float32),
        traj=np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32),
        mask=np.array([1, 1, 0], dtype=np.int8),
    )
    proc = EgoStateProcessor(stats_path=stats_path())
    out = proc.process(data)
    # min_max: (x - 0)/(1-0)*2 - 1
    assert out[DatasetKey.EGO_STATE_TENSOR].shape == (2, 4)
    assert torch.allclose(out[DatasetKey.EGO_STATE_TENSOR][0], torch.full((4,), 0.0), atol=1e-6)
    assert torch.allclose(out[DatasetKey.EGO_STATE_TENSOR][1], torch.full((4,), 1.0), atol=1e-6)
    assert torch.allclose(out[DatasetKey.GT_TRAJECTORY_NORM][1], torch.full((3,), 1.0), atol=1e-6)
    assert out[DatasetKey.TRAJECTORY_MASK].dtype == torch.bool
    assert out[DatasetKey.TRAJECTORY_MASK].tolist() == [True, True, False]
    # raw slots consumed (popped)
    assert "raw_ego_history" not in out and "raw_gt_trajectory" not in out and "raw_trajectory_valid_mask" not in out


def test_fourier_expansion_width(stats_path):
    # raw 0.5 normalizes to 0 under min_max -> Fourier of exactly 0
    data = make_data(hist=np.full((2, 4), 0.5, dtype=np.float32))
    proc = EgoStateProcessor(stats_path=stats_path(), fourier_num_bands=2)
    out = proc.process(data)
    assert out[DatasetKey.EGO_STATE_TENSOR].shape == (2, 4 * 4)  # 2 bands x (sin, cos) blocks
    # x=0 -> every sin block is 0, every cos block is 1 (block order: s0 c0 s1 c1)
    for k in range(2):
        assert torch.allclose(out[DatasetKey.EGO_STATE_TENSOR][0, 4 * 2 * k:4 * 2 * k + 4], torch.zeros(4), atol=1e-6)
        assert torch.allclose(out[DatasetKey.EGO_STATE_TENSOR][0, 4 * (2 * k + 1):4 * (2 * k + 2)], torch.ones(4), atol=1e-6)


def test_denormalize_roundtrip_interior(stats_path):
    proc = EgoStateProcessor(stats_path=stats_path())
    normed = np.array([[0.0, 0.5, -0.5], [1.0, -1.0, 0.25]], dtype=np.float32)
    recovered = proc.denormalize_trajectory(normed)
    # interior points invert exactly through the affine map
    renormed = (recovered - (-1.0)) / 2.0 * 2.0 - 1.0
    assert np.allclose(renormed, normed, atol=1e-6)


def test_state2str_uses_configured_names(stats_path):
    proc = EgoStateProcessor(stats_path=stats_path(), state_dim_names=["speed", "yaw"])
    s = proc.state2str(np.array([[0.5, 0.25, 0.0, 0.0]], dtype=np.float32))
    assert s.startswith("speed=0.500, yaw=0.250")


def test_empty_data_passthrough(stats_path):
    proc = EgoStateProcessor(stats_path=stats_path())
    out = proc.process(make_data(None))
    assert "ego_state_tensor" not in out and "gt_trajectory_norm" not in out
