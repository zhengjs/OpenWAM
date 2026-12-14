"""MultiViewImageProcessor (spec_data_zh.md §5): the three visual layouts."""

import numpy as np
import pytest
import torch

from openwam.contracts.config_schema import PreprocessorChainConfig, ProcessorSpec
from openwam.dataloader.preprocessors import PreProcessorPipeline
from openwam.dataloader.preprocessors.constant import DatasetKey

T, H, W = 2, 60, 80
CAMS = ["cam_front", "cam_left", "cam_rear"]


def raw_images(seed=0):
    rng = np.random.default_rng(seed)
    return {cam: rng.integers(0, 256, (T, H, W, 3), dtype=np.uint8) for cam in CAMS}


def make_data(images):
    return {DatasetKey.SOURCE_NAME: "d", "raw_images": images}


def build(kwargs):
    return PreProcessorPipeline.from_config(PreprocessorChainConfig(
        chain=[ProcessorSpec(name="MultiViewImageProcessor", kwargs=kwargs)]))


def test_wam_canvas_layout():
    out = build({"mode": "wam_canvas", "camera_layout": CAMS, "canvas_size": [128, 160]}).process(
        make_data(raw_images()))
    assert out[DatasetKey.PIXEL_VALUES].shape == (T, 3, 128, 160)
    assert 0.0 <= float(out[DatasetKey.PIXEL_VALUES].min()) and float(out[DatasetKey.PIXEL_VALUES].max()) <= 1.0
    assert "raw_images" not in out  # consumed (popped)


def test_standard_tensor_preserves_resolution_with_resize():
    out = build({"mode": "standard_tensor",
                 "per_cam_resolution": {c: [32, 40] for c in CAMS}}).process(make_data(raw_images()))
    assert set(out[DatasetKey.PIXEL_VALUES_BY_CAM]) == set(CAMS)
    assert out[DatasetKey.PIXEL_VALUES_BY_CAM]["cam_front"].shape == (T, 3, 32, 40)


def test_qwen_vl_patch_pack_and_grid():
    out = build({"mode": "qwen_vl_patch"}).process(make_data(raw_images()))
    # 60x80 -> 56x84 (28-multiples) -> (4x6) patches per image x (T*3) images
    n_images = T * len(CAMS)
    assert out[DatasetKey.PIXEL_VALUES].shape == (24 * n_images, 588)
    assert out[DatasetKey.IMAGE_GRID_THW].shape == (n_images, 3)
    assert (out[DatasetKey.IMAGE_GRID_THW] == torch.tensor([[1, 4, 6]] * n_images)).all()


def test_unknown_mode_and_missing_canvas_args():
    with pytest.raises(ValueError, match="unknown mode"):
        build({"mode": "video_wall"})
    with pytest.raises(ValueError, match="camera_layout"):
        build({"mode": "wam_canvas"})


def test_empty_raw_images_is_error():
    with pytest.raises(KeyError):
        build({"mode": "standard_tensor"}).process({DatasetKey.SOURCE_NAME: "d"})


# ------------------------------------------- P2 any-of upstream + normalize ----


def test_processed_images_win_over_raw_images():
    """P2 geometry output (if the stage ran) takes precedence over the decode."""
    processed = {cam: np.full((T, H, W, 3), 7, dtype=np.uint8) for cam in CAMS}
    data = make_data(raw_images())
    data[DatasetKey.PROCESSED_IMAGES] = processed

    out = build({"mode": "standard_tensor"}).process(data)
    tensor = out[DatasetKey.PIXEL_VALUES_BY_CAM]["cam_front"]
    assert torch.allclose(tensor, torch.full_like(tensor, 7 / 255.0))
    assert DatasetKey.PROCESSED_IMAGES not in out and "raw_images" not in out  # both popped


def test_either_upstream_alone_is_accepted():
    processed = {cam: np.zeros((T, H, W, 3), dtype=np.uint8) for cam in CAMS}
    only_processed = build({"mode": "standard_tensor"}).process(
        {DatasetKey.SOURCE_NAME: "d", DatasetKey.PROCESSED_IMAGES: processed})
    assert only_processed[DatasetKey.PIXEL_VALUES_BY_CAM]["cam_front"].shape == (T, 3, H, W)
    only_raw = build({"mode": "standard_tensor"}).process(make_data(raw_images()))
    assert only_raw[DatasetKey.PIXEL_VALUES_BY_CAM]["cam_front"].shape == (T, 3, H, W)


def test_normalize_uses_e2e_0_255_units():
    """With ``normalize`` the e2e convention applies: mean/std in 0-255 units,
    so NO /255 — ``mean=0, std=255`` reproduces the legacy path exactly."""
    images = raw_images()
    legacy = build({"mode": "standard_tensor"}).process(make_data(images))
    same = build({"mode": "standard_tensor",
                  "normalize": {"mean": [0.0] * 3, "std": [255.0] * 3}}).process(make_data(images))
    assert torch.allclose(legacy[DatasetKey.PIXEL_VALUES_BY_CAM]["cam_front"],
                          same[DatasetKey.PIXEL_VALUES_BY_CAM]["cam_front"])

    shifted = build({"mode": "standard_tensor",
                     "normalize": {"mean": [127.5] * 3, "std": [127.5] * 3}}).process(make_data(images))
    tensor = shifted[DatasetKey.PIXEL_VALUES_BY_CAM]["cam_front"]
    assert tensor.min() >= -1.0 - 1e-6 and tensor.max() <= 1.0 + 1e-6  # 0..255 -> -1..1
    assert not torch.allclose(tensor, legacy[DatasetKey.PIXEL_VALUES_BY_CAM]["cam_front"])


def test_normalize_applies_to_every_layout():
    norm = {"mean": [10.0, 20.0, 30.0], "std": [2.0, 4.0, 8.0]}
    canvas = build({"mode": "wam_canvas", "camera_layout": CAMS, "canvas_size": [32, 40],
                    "normalize": norm}).process(make_data(raw_images()))
    assert float(canvas[DatasetKey.PIXEL_VALUES].abs().max()) > 1.0  # not a /255 range

    packed = build({"mode": "qwen_vl_patch", "normalize": norm}).process(make_data(raw_images()))
    assert float(packed[DatasetKey.PIXEL_VALUES].abs().max()) > 1.0


def test_normalize_argument_validation():
    with pytest.raises(ValueError, match="normalize requires"):
        build({"mode": "standard_tensor", "normalize": {"mean": [0.0] * 3}})
    with pytest.raises(ValueError, match="3-element"):
        build({"mode": "standard_tensor", "normalize": {"mean": [0.0, 0.0], "std": [1.0, 1.0]}})
