"""3D obstacle box preprocessor for Track B clips (optional).

Reads ``topics/obstacles.parquet`` via ``ClipReader`` at ``anchor_timestamp_us``
and emits fixed-shape padded 3D bounding boxes ``[max_obstacles, 10]``
(``center_x, center_y, center_z, size_x, size_y, size_z, qw, qx, qy, qz``)
plus a boolean validity mask ``[max_obstacles]``. When ``topics/obstacles.parquet``
is absent (e.g. synthetic clips), degrades cleanly to zeros + all-False mask.
"""

from __future__ import annotations

from typing import List

import numpy as np

from openwam.dataloader.preprocessors.base import BasePreprocessor
from openwam.dataloader.preprocessors.constant import DatasetKey
from openwam.dataloader.utils.clip_reader import ClipReader

__all__ = ["ObstacleProcessor"]


class ObstacleProcessor(BasePreprocessor):
    """``clip_uri`` + ``anchor_timestamp_us`` -> ``obstacles_3d`` / ``obstacles_mask``."""

    is_training_only = True

    REQUIRED_KEYS = (DatasetKey.CLIP_URI, DatasetKey.ANCHOR_TIMESTAMP_US)
    PRODUCED_KEYS = (
        DatasetKey.OBSTACLES_3D,
        DatasetKey.OBSTACLES_MASK,
        DatasetKey.OBSTACLE_CLASSES,
    )

    def __init__(self, max_obstacles: int = 64, tolerance_us: int = 100_000):
        self.max_obstacles = max(1, int(max_obstacles))
        self.tolerance_ns = int(tolerance_us) * 1000

    def process(self, data: dict) -> dict:
        clip_uri = data[DatasetKey.CLIP_URI]
        anchor_us = data[DatasetKey.ANCHOR_TIMESTAMP_US]
        if clip_uri == "" or anchor_us is None:
            raise ValueError("obstacle: requires clip_uri + anchor_timestamp_us")

        boxes = np.zeros((self.max_obstacles, 10), dtype=np.float32)
        mask = np.zeros((self.max_obstacles,), dtype=bool)
        classes: List[str] = [""] * self.max_obstacles

        handle = ClipReader.instance().handle(clip_uri)
        table = handle.obstacles
        if table is None or table.num_rows == 0:
            data[DatasetKey.OBSTACLES_3D] = boxes
            data[DatasetKey.OBSTACLES_MASK] = mask
            data[DatasetKey.OBSTACLE_CLASSES] = classes
            return data

        ts_ns = np.asarray(table.column("timestamp_ns").to_pylist(), dtype=np.int64)
        anchor_ns = int(anchor_us) * 1000
        unique_ts = np.unique(ts_ns)
        idx = int(np.argmin(np.abs(unique_ts - anchor_ns)))
        nearest_ts = int(unique_ts[idx])
        if abs(nearest_ts - anchor_ns) > self.tolerance_ns:
            data[DatasetKey.OBSTACLES_3D] = boxes
            data[DatasetKey.OBSTACLES_MASK] = mask
            data[DatasetKey.OBSTACLE_CLASSES] = classes
            return data

        sel = np.nonzero(ts_ns == nearest_ts)[0]
        cx = np.asarray(table.column("center_x").to_pylist(), dtype=np.float32)[sel]
        cy = np.asarray(table.column("center_y").to_pylist(), dtype=np.float32)[sel]
        cz = np.asarray(table.column("center_z").to_pylist(), dtype=np.float32)[sel]
        sx = np.asarray(table.column("size_x").to_pylist(), dtype=np.float32)[sel]
        sy = np.asarray(table.column("size_y").to_pylist(), dtype=np.float32)[sel]
        sz = np.asarray(table.column("size_z").to_pylist(), dtype=np.float32)[sel]
        qw = np.asarray(table.column("orientation_w").to_pylist(), dtype=np.float32)[sel]
        qx = np.asarray(table.column("orientation_x").to_pylist(), dtype=np.float32)[sel]
        qy = np.asarray(table.column("orientation_y").to_pylist(), dtype=np.float32)[sel]
        qz = np.asarray(table.column("orientation_z").to_pylist(), dtype=np.float32)[sel]
        cls_col = table.column("label_class").to_pylist()

        # Sort nearest-first by planar distance to ego rig.
        dist2 = cx * cx + cy * cy
        order = np.argsort(dist2)[: self.max_obstacles]
        n = len(order)
        boxes[:n] = np.stack(
            [
                cx[order], cy[order], cz[order],
                sx[order], sy[order], sz[order],
                qw[order], qx[order], qy[order], qz[order],
            ],
            axis=1,
        )
        mask[:n] = True
        for i, j in enumerate(order):
            classes[i] = str(cls_col[int(sel[j])])

        data[DatasetKey.OBSTACLES_3D] = boxes
        data[DatasetKey.OBSTACLES_MASK] = mask
        data[DatasetKey.OBSTACLE_CLASSES] = classes
        return data
