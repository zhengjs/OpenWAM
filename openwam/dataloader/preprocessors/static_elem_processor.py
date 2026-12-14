"""Static-element processor (e2e P8 ``StaticElemProcessor``).

Track B carries no ``OnlineLocalMapTopic``, so this stage runs the e2e
degradation: a SHAPE-CONSTANT block of empty lane-line features with the
validity mask set. Keeping the shape fixed is what lets the downstream prompt /
collate path stay identical whether or not a map source exists.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from openwam.dataloader.preprocessors.base import BasePreprocessor
from openwam.dataloader.preprocessors.constant import DatasetKey

__all__ = ["StaticElemProcessor"]


class StaticElemProcessor(BasePreprocessor):
    """→ ``static_elem`` ``{"lane_lines", "lane_lines_mask"}`` (constant shape).

    Args:
        num_lane_lines: lane-line slots kept in the block.
        num_lane_points: points per lane line (e2e: 20).
        skip_laneline_features: e2e config flag; when True no detailed features
            are derived (the block stays zero-filled).
        source_key: optional chain-dict key holding pre-parsed lane lines
            (``[[[x, y], ...], ...]`` in the ego frame); absent on Track B.
    """

    REQUIRED_KEYS = ()
    PRODUCED_KEYS = (DatasetKey.STATIC_ELEM,)

    def __init__(
        self,
        num_lane_lines: int = 4,
        num_lane_points: int = 20,
        skip_laneline_features: bool = True,
        source_key: Optional[str] = None,
    ):
        self.num_lane_lines = int(num_lane_lines)
        self.num_lane_points = int(num_lane_points)
        self.skip_laneline_features = bool(skip_laneline_features)
        self.source_key = source_key
        if self.num_lane_lines < 1 or self.num_lane_points < 1:
            raise ValueError("static_elem: num_lane_lines / num_lane_points must be >= 1")

    def process(self, data: dict) -> dict:
        lines = np.zeros((self.num_lane_lines, self.num_lane_points, 2), dtype=np.float32)
        mask = np.ones(self.num_lane_lines, dtype=bool)  # True = padding / invalid

        source = data.get(self.source_key) if self.source_key else None
        if source is not None and not self.skip_laneline_features:
            parsed = np.asarray(source, dtype=np.float32)
            parsed = parsed.reshape(-1, self.num_lane_points, 2)
            used = min(self.num_lane_lines, len(parsed))
            if used:
                lines[:used] = parsed[:used]
                mask[:used] = False

        data[DatasetKey.STATIC_ELEM] = {"lane_lines": lines, "lane_lines_mask": mask}
        return data
