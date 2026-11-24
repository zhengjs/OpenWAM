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
        chain=[ProcessorSpec(name="multiview_image", kwargs=kwargs)]))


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
