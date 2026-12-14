"""Navigation geometry processor (e2e P5 ``V2NavigationProcessor``).

Produces the three NUMERIC navigation channels the prompt injects as number
lists: the dense centre-line points (``v2_navigation``), the fork nodes
(``v2_stubs``) and the speed-limit triple.

Track B carries no V2 navigation message, so the default path is the e2e
degradation: empty arrays with the validity masks SET (True = invalid) and an
empty speed-limit sentence — shapes stay constant so batches never break. An
optional ``source_key`` lets a chain dict carry a pre-parsed source
(``{"points": [[x, y], ...], "stubs": [[offset, turn_angle, is_main, x, y], ...],
"speed_limit_kph": float}``, already expressed in the ego frame); everything is
wrapped in try/except so a malformed source degrades instead of dropping the
sample.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from openwam.dataloader.preprocessors.base import BasePreprocessor
from openwam.dataloader.preprocessors.constant import DatasetKey

logger = logging.getLogger(__name__)

__all__ = ["NavigationGeometryProcessor"]

_KMH_TO_MPS = 1.0 / 3.6


class NavigationGeometryProcessor(BasePreprocessor):
    """Optional V2 navigation source → numeric channels (+ constant degradation).

    Args:
        num_points: centre-line points kept (e2e: 20, ~4 m spacing).
        max_used_stubs: fork-node slots (e2e: 3, padded).
        speed_limit_upper_bound: limits above this (km/h) are treated as invalid.
        source_key: chain-dict key holding a pre-parsed navigation source; when
            absent (Track B) every channel degrades.
    """

    REQUIRED_KEYS = ()
    PRODUCED_KEYS = (
        DatasetKey.V2_NAVIGATION, DatasetKey.V2_NAVIGATION_MASK,
        DatasetKey.V2_STUBS, DatasetKey.V2_STUBS_MASK,
        DatasetKey.SPEED_LIMIT, DatasetKey.SPEED_LIMIT_MASK, DatasetKey.SPEED_LIMIT_STR,
    )

    def __init__(
        self,
        num_points: int = 20,
        max_used_stubs: int = 3,
        speed_limit_upper_bound: float = 150.0,
        source_key: Optional[str] = None,
    ):
        self.num_points = int(num_points)
        self.max_used_stubs = int(max_used_stubs)
        self.speed_limit_upper_bound = float(speed_limit_upper_bound)
        self.source_key = source_key
        if self.num_points < 1 or self.max_used_stubs < 1:
            raise ValueError("navigation_geometry: num_points / max_used_stubs must be >= 1")

    def process(self, data: dict) -> dict:
        source = data.get(self.source_key) if self.source_key else None
        if source is None:
            return self._degrade(data)
        try:
            return self._from_source(data, source)
        except Exception as exc:  # e2e wraps the whole processor in try/except
            logger.warning("navigation_geometry: source parsing failed (%s) — degrading", exc)
            return self._degrade(data)

    # ----- paths -------------------------------------------------------------------

    def _from_source(self, data: dict, source) -> dict:
        points = np.asarray(source.get("points", []), dtype=np.float32).reshape(-1, 2)
        nav = np.zeros((self.num_points, 2), dtype=np.float32)
        nav_mask = np.ones(self.num_points, dtype=bool)
        used = min(self.num_points, len(points))
        if used:
            nav[:used] = points[:used]
            nav_mask[:used] = False

        stubs = np.asarray(source.get("stubs", []), dtype=np.float32).reshape(-1, 5)
        stub_slots = np.zeros((self.max_used_stubs, 5), dtype=np.float32)
        stub_mask = np.ones(self.max_used_stubs, dtype=bool)
        used_stubs = min(self.max_used_stubs, len(stubs))
        if used_stubs:
            stub_slots[:used_stubs] = stubs[:used_stubs]
            stub_mask[:used_stubs] = False

        limit_kph = source.get("speed_limit_kph")
        if limit_kph is None or float(limit_kph) > self.speed_limit_upper_bound:
            limit_mps, limit_mask, limit_str = 0.0, True, ""
        else:
            limit_mps = float(limit_kph) * _KMH_TO_MPS
            limit_mask = False
            limit_str = (
                f"The speed limit on this road is currently {limit_mps:.2f} m/s. "
                "Please adhere to the speed limit."
            )

        data[DatasetKey.V2_NAVIGATION] = nav
        data[DatasetKey.V2_NAVIGATION_MASK] = nav_mask
        data[DatasetKey.V2_STUBS] = stub_slots
        data[DatasetKey.V2_STUBS_MASK] = stub_mask
        data[DatasetKey.SPEED_LIMIT] = float(limit_mps)
        data[DatasetKey.SPEED_LIMIT_MASK] = bool(limit_mask)
        data[DatasetKey.SPEED_LIMIT_STR] = limit_str
        return data

    def _degrade(self, data: dict) -> dict:
        """No V2 message: constant shapes, masks set (True = invalid), empty STR."""
        data[DatasetKey.V2_NAVIGATION] = np.zeros((self.num_points, 2), dtype=np.float32)
        data[DatasetKey.V2_NAVIGATION_MASK] = np.ones(self.num_points, dtype=bool)
        data[DatasetKey.V2_STUBS] = np.zeros((self.max_used_stubs, 5), dtype=np.float32)
        data[DatasetKey.V2_STUBS_MASK] = np.ones(self.max_used_stubs, dtype=bool)
        data[DatasetKey.SPEED_LIMIT] = 0.0
        data[DatasetKey.SPEED_LIMIT_MASK] = True
        data[DatasetKey.SPEED_LIMIT_STR] = ""
        return data
