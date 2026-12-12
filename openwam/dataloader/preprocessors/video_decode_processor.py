"""Multi-camera video decoder: clip_uri + cam_frame_offsets → raw frames
(spec_data_zh.md §5, training-only).

Runs inside DataLoader workers (decode is the expensive stage and must not
leak into deployment). Produces (dict keys):

- ``raw_images``: ``{cam: [T, H, W, 3] uint8}`` (camera-native resolution)
- ``frame_timestamps_ns``: PTS-derived per-frame timestamps of the first
  camera in ``camera_order`` (sync reference for ``TopicTimeSynchronizer``)

The Lance index stores ONE current keyframe index per camera; ``history_offsets``
(a config list such as ``[-3, -6, -9]``) expands it to the temporal window the
model consumes (current frame at offset 0 plus the history), decoded ascending
(= time order) so ``T = 1 + len(history_offsets)``. Leaving it empty decodes the
stored offsets verbatim (backward compatible with full-window indices).

Color jitter (training-only, time-consistent: factors sampled ONCE per sample,
applied across all frames of all cameras) moved here from
``utils/video_augment.py`` — decode-stage jitter moved to the decode processor.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image, ImageEnhance

from openwam.dataloader.utils.clip_reader import ClipReader
from openwam.dataloader.preprocessors.base import BasePreprocessor
from openwam.dataloader.preprocessors.constant import DatasetKey

__all__ = ["MultiCamVideoDecoder"]


class MultiCamVideoDecoder(BasePreprocessor):
    is_training_only = True
    REQUIRED_KEYS = (DatasetKey.CLIP_URI, DatasetKey.CAM_FRAME_OFFSETS,)
    PRODUCED_KEYS = (DatasetKey.RAW_IMAGES, DatasetKey.FRAME_TIMESTAMPS_NS,)

    def __init__(
        self,
        color_jitter: Optional[Dict[str, float]] = None,
        lru_size: int = 4,
        history_offsets: Optional[Sequence[int]] = None,
    ):
        self._jitter = dict(color_jitter) if color_jitter else None
        self._lru_size = lru_size
        # Relative frame offsets decoded around each stored (current) keyframe
        # index. ``None``/``[]`` -> decode the stored offsets verbatim (backward
        # compatible with indices that already carry a full observation window).
        # e.g. ``[-3, -6, -9]`` -> decode ``[cur-9, cur-6, cur-3, cur]`` (the
        # current frame at offset 0 is always included); ascending = time order.
        self._history_offsets: List[int] = [int(o) for o in history_offsets] if history_offsets else []

    def _expand_offsets(self, offsets) -> List[int]:
        """Stored keyframe index/indices -> ascending unique decode indices.

        With no ``history_offsets`` this is the stored set verbatim (backward
        compatible). Otherwise each stored index is treated as the CURRENT frame
        and expanded to ``{cur + off for off in [0, *history_offsets]}`` so the
        decoder pulls the temporal window the model consumes.
        """
        cur = [int(o) for o in offsets]
        if not self._history_offsets:
            return sorted(set(cur))
        expanded = set()
        for c in cur:
            expanded.add(c)  # current frame (offset 0)
            for off in self._history_offsets:
                expanded.add(c + off)
        return sorted(expanded)

    def process(self, data: dict) -> dict:
        if not data[DatasetKey.CAM_FRAME_OFFSETS] or data[DatasetKey.CLIP_URI] == "":
            raise ValueError("multicam_decode: requires clip_uri + cam_frame_offsets (Lance index block)")
        reader = ClipReader.instance(lru_size=self._lru_size)
        handle = reader.handle(data[DatasetKey.CLIP_URI])

        factors = None
        if self._jitter:
            factors = tuple(
                1.0 + random.uniform(-self._jitter.get(k, 0.0), self._jitter.get(k, 0.0))
                for k in ("brightness", "contrast", "saturation")
            )

        raw_images: Dict[str, np.ndarray] = {}
        for cam, offsets in data[DatasetKey.CAM_FRAME_OFFSETS].items():
            idxs = self._expand_offsets(offsets)
            frames = handle.read_frames(cam, idxs)  # list of HWC uint8
            if factors is not None:
                frames = [self._jitter_frame(f, factors) for f in frames]
            raw_images[cam] = np.stack(frames, axis=0)

        data[DatasetKey.RAW_IMAGES] = raw_images
        # Per-read-frame PTS aligned with the EXPANDED index set (contract: [T]).
        ref_cam = next(iter(data[DatasetKey.CAM_FRAME_OFFSETS]))
        ref_idxs = self._expand_offsets(data[DatasetKey.CAM_FRAME_OFFSETS][ref_cam])
        all_pts = handle.frame_timestamps_ns(ref_cam)
        data[DatasetKey.FRAME_TIMESTAMPS_NS] = all_pts[ref_idxs]
        return data

    @staticmethod
    def _jitter_frame(frame: np.ndarray, factors) -> np.ndarray:
        img = Image.fromarray(frame)
        b, c, s = factors
        img = ImageEnhance.Brightness(img).enhance(b)
        img = ImageEnhance.Contrast(img).enhance(c)
        img = ImageEnhance.Color(img).enhance(s)
        return np.asarray(img, dtype=np.uint8)
