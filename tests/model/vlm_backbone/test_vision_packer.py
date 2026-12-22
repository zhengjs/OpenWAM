"""Unit tests for camera-major paired multi-view vision packing."""

from __future__ import annotations

import pytest
import torch

from openwam.dataloader.preprocessors.vision_grid_processor import VisionGridProcessor
from openwam.model.vlm_backbone.vision_packer import pack_multiview_frames

CAM_RESOLUTIONS = {
    "cam_front": (128, 256),
    "cam_front_tele": (128, 224),
    "cam_front_left": (96, 128),
    "cam_front_right": (96, 128),
    "cam_rear_left": (64, 96),
    "cam_rear_right": (64, 96),
    "cam_rear": (32, 64),
}


def _make_by_cam(batch_size: int = 2, t_len: int = 4) -> dict[str, torch.Tensor]:
    return {cam: torch.rand(batch_size, t_len, 3, h, w) for cam, (h, w) in CAM_RESOLUTIONS.items()}


def test_camera_major_pair_matches_vision_grid_processor():
    by_cam = _make_by_cam(batch_size=2, t_len=4)
    vis = pack_multiview_frames(
        pixel_values_by_cam=by_cam,
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
    )
    assert vis.grid_thw.shape == (14, 3)
    assert torch.all(vis.grid_thw[:, 0] == 2)
    assert [s.cam_name for s in vis.per_sample_slots[0]] == list(CAM_RESOLUTIONS.keys())
    # 64 + 56 + 24 + 24 + 12 + 12 + 4 = 196 merged tokens per sample
    assert sum(s.merged_tokens for s in vis.per_sample_slots[0]) == 196
    assert vis.pixel_values.shape[1] == 3 * 2 * 16 * 16

    grid_proc = VisionGridProcessor(patch_size=16, temporal_patch_size=2, merge_size=2)
    proc_out = grid_proc.process({"pixel_values_by_cam": {cam: t[0] for cam, t in by_cam.items()}})
    for slot in vis.per_sample_slots[0]:
        assert slot.merged_tokens == proc_out["image_token_len_by_cam"][slot.cam_name]
        assert tuple(proc_out["image_grid_thw_by_cam"][slot.cam_name].tolist()) == (
            slot.grid_t,
            slot.grid_h,
            slot.grid_w,
        )


def test_pair_mode_separates_consecutive_frame_pairs():
    frames = torch.zeros(1, 4, 3, 32, 64)
    frames[:, 0] = 0.2
    frames[:, 1] = 0.4
    frames[:, 2] = 0.6
    frames[:, 3] = 0.8
    vis = pack_multiview_frames(
        pixel_values_by_cam={"cam_rear": frames},
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=(0.0, 0.0, 0.0),
        image_std=(1.0, 1.0, 1.0),
    )
    assert vis.grid_thw.tolist() == [[2, 2, 4]]
    assert torch.isclose(vis.pixel_values[:8].min(), torch.tensor(0.2))
    assert torch.isclose(vis.pixel_values[:8].max(), torch.tensor(0.4))
    assert torch.isclose(vis.pixel_values[8:].min(), torch.tensor(0.6))
    assert torch.isclose(vis.pixel_values[8:].max(), torch.tensor(0.8))


@pytest.mark.parametrize("t_len,expected_gt", [(1, 1), (3, 2), (4, 2)])
def test_pair_mode_pads_odd_frames(t_len: int, expected_gt: int):
    vis = pack_multiview_frames(
        pixel_values_by_cam={"cam_rear": torch.rand(1, t_len, 3, 32, 64)},
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
    )
    assert int(vis.grid_thw[0, 0].item()) == expected_gt
