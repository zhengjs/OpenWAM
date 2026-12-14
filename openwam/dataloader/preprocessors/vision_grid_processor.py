"""Vision grid processor (e2e P6 ``TuringAftVisionProcessor``).

Computes the ViT grid parameters per camera from the tensor shapes already in
the chain and emits ``image_grid_thw_by_cam`` / ``image_token_len_by_cam``:

    grid_t = max(1, T // temporal_patch_size)
    grid_h = H // patch_size,  grid_w = W // patch_size
    token_len = grid_t * grid_h * grid_w // merge_size**2   (post-merge tokens)

The keys deliberately avoid ``image_grid_thw``: that contract key is mutually
exclusive with ``pixel_values_by_cam`` in collate, while these two stay
chain-internal metadata (the data side never patchifies — merging is model-side).

Nothing is consumed here, so the processor works either BEFORE the layout stage
(reading ``processed_images`` / ``raw_images``) or AFTER it (reading
``pixel_values_by_cam`` / ``pixel_values``).
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

from openwam.dataloader.preprocessors.base import BasePreprocessor
from openwam.dataloader.preprocessors.constant import DatasetKey

__all__ = ["VisionGridProcessor"]


class VisionGridProcessor(BasePreprocessor):
    """Image tensor shapes → per-camera ViT grid + post-merge token count.

    Args:
        patch_size: ViT patch edge in pixels.
        temporal_patch_size: frames folded into one temporal patch.
        merge_size: spatial merge factor applied to the patch grid.
    """

    # Any upstream shape source is acceptable (see module docstring); the group
    # documents the alternatives even though ``raw_images`` is dataset-seeded.
    REQUIRED_KEYS = ()
    REQUIRED_ANY_KEYS = (
        (
            DatasetKey.PROCESSED_IMAGES,
            DatasetKey.RAW_IMAGES,
            DatasetKey.PIXEL_VALUES_BY_CAM,
            DatasetKey.PIXEL_VALUES,
        ),
    )
    PRODUCED_KEYS = (DatasetKey.IMAGE_GRID_THW_BY_CAM, DatasetKey.IMAGE_TOKEN_LEN_BY_CAM,)

    def __init__(self, patch_size: int = 16, temporal_patch_size: int = 2, merge_size: int = 2):
        self.patch_size = int(patch_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.merge_size = int(merge_size)
        if min(self.patch_size, self.temporal_patch_size, self.merge_size) < 1:
            raise ValueError("vision_grid: patch_size / temporal_patch_size / merge_size must be >= 1")

    def process(self, data: dict) -> dict:
        shapes = self._shapes(data)
        grids: Dict[str, torch.Tensor] = {}
        token_lens: Dict[str, int] = {}
        for cam, (frames, height, width) in shapes.items():
            if height % self.patch_size or width % self.patch_size:
                raise ValueError(
                    f"vision_grid: camera {cam!r} is {width}x{height}, not a multiple of "
                    f"patch_size {self.patch_size}"
                )
            grid_t = max(1, frames // self.temporal_patch_size)
            grid_h, grid_w = height // self.patch_size, width // self.patch_size
            grids[cam] = torch.tensor([grid_t, grid_h, grid_w], dtype=torch.long)
            token_lens[cam] = int(grid_t * grid_h * grid_w // (self.merge_size**2))
        data[DatasetKey.IMAGE_GRID_THW_BY_CAM] = grids
        data[DatasetKey.IMAGE_TOKEN_LEN_BY_CAM] = token_lens
        return data

    # ----- shape discovery --------------------------------------------------------

    def _shapes(self, data: dict) -> Dict[str, Tuple[int, int, int]]:
        """``{cam: (T, H, W)}`` from whichever image representation is present."""
        for key in (DatasetKey.PROCESSED_IMAGES, DatasetKey.RAW_IMAGES):
            images = data.get(key)
            if images:
                return {cam: (int(f.shape[0]), int(f.shape[1]), int(f.shape[2])) for cam, f in images.items()}

        by_cam = data.get(DatasetKey.PIXEL_VALUES_BY_CAM)
        if by_cam:
            # {cam: [T, C, H, W]}
            return {cam: (int(t.shape[0]), int(t.shape[2]), int(t.shape[3])) for cam, t in by_cam.items()}

        pixel_values = data.get(DatasetKey.PIXEL_VALUES)
        if pixel_values is not None:
            if len(pixel_values.shape) == 4:  # wam_canvas [T, C, H, W]
                return {"canvas": (int(pixel_values.shape[0]), int(pixel_values.shape[2]), int(pixel_values.shape[3]))}
            grids = data.get(DatasetKey.IMAGE_GRID_THW)
            if grids is not None:  # qwen_vl_patch: recover pixel dims from the grid
                return {
                    f"image_{i}": (int(g[0]), int(g[1]) * self.patch_size, int(g[2]) * self.patch_size)
                    for i, g in enumerate(grids)
                }

        raise ValueError(
            "vision_grid: no image representation in the chain dict — expected one of "
            f"{[DatasetKey.PROCESSED_IMAGES, DatasetKey.RAW_IMAGES, DatasetKey.PIXEL_VALUES_BY_CAM, DatasetKey.PIXEL_VALUES]}"
        )
