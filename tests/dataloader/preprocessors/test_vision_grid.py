"""P6 vision grid processor: per-camera ViT grid + post-merge token count."""

import numpy as np
import pytest
import torch

from openwam.dataloader.preprocessors.constant import DatasetKey
from openwam.dataloader.preprocessors.vision_grid_processor import VisionGridProcessor


def test_token_len_from_processed_images():
    proc = VisionGridProcessor(patch_size=16, temporal_patch_size=2, merge_size=2)
    out = proc.process({
        DatasetKey.PROCESSED_IMAGES: {"cam_front": np.zeros((4, 64, 128, 3), dtype=np.uint8)}
    })
    # grid_t = 4 // 2 = 2, grid_h = 64 // 16 = 4, grid_w = 128 // 16 = 8
    assert out[DatasetKey.IMAGE_GRID_THW_BY_CAM]["cam_front"].tolist() == [2, 4, 8]
    # 2 * 4 * 8 patches merged 2x2 -> 16 tokens
    assert out[DatasetKey.IMAGE_TOKEN_LEN_BY_CAM]["cam_front"] == 16


def test_reads_layout_tensors_after_multiview():
    proc = VisionGridProcessor(patch_size=16, temporal_patch_size=2, merge_size=2)
    out = proc.process({
        DatasetKey.PIXEL_VALUES_BY_CAM: {"cam_rear": torch.zeros(2, 3, 32, 64)}
    })
    assert out[DatasetKey.IMAGE_GRID_THW_BY_CAM]["cam_rear"].tolist() == [1, 2, 4]
    assert out[DatasetKey.IMAGE_TOKEN_LEN_BY_CAM]["cam_rear"] == 2


def test_wam_canvas_single_entry():
    proc = VisionGridProcessor(patch_size=16, temporal_patch_size=2, merge_size=2)
    out = proc.process({DatasetKey.PIXEL_VALUES: torch.zeros(4, 3, 96, 128)})
    assert out[DatasetKey.IMAGE_GRID_THW_BY_CAM]["canvas"].tolist() == [2, 6, 8]
    assert out[DatasetKey.IMAGE_TOKEN_LEN_BY_CAM]["canvas"] == 24


def test_non_multiple_resolution_is_error():
    proc = VisionGridProcessor(patch_size=16)
    with pytest.raises(ValueError, match="not a multiple of patch_size"):
        proc.process({DatasetKey.PROCESSED_IMAGES: {"cam_front": np.zeros((2, 30, 32, 3), np.uint8)}})


def test_missing_image_representation_is_error():
    with pytest.raises(ValueError, match="no image representation"):
        VisionGridProcessor().process({})


def test_invalid_sizes_rejected_at_construction():
    with pytest.raises(ValueError, match="must be >= 1"):
        VisionGridProcessor(patch_size=0)
