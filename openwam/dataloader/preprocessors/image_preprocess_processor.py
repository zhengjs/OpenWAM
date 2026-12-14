"""Image geometry processor (e2e P2 ``DataPreProcessor``).

Pure geometry over the decoded frames: optional per-camera undistortion (cv2,
optional dependency), optional crop ``{cam: [x0, y0, x1, y1]}`` and optional
resize ``{cam: [H, W]}`` (PIL bilinear). Emits uint8 ``[T, H, W, 3]`` per camera
and deliberately does NOT normalize: pixel scaling stays in the layout stage
(``multiview_image``) so the existing ``/255`` path is untouched.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from openwam.dataloader.preprocessors.base import BasePreprocessor
from openwam.dataloader.preprocessors.constant import DatasetKey

logger = logging.getLogger(__name__)

__all__ = ["ImagePreprocessProcessor"]


class ImagePreprocessProcessor(BasePreprocessor):
    """``raw_images`` (+ ``calib``) → ``processed_images`` (uint8, same layout).

    Args:
        undistort: run ``cv2.undistort`` with ``calib["cameras"][cam]
            ["intrinsics"]`` (+ optional ``distortion``). Skipped with a warning
            when cv2 is unavailable or the camera has no intrinsics.
        crop: ``{cam: [x0, y0, x1, y1]}`` pixel box applied before resize.
        per_cam_resolution: ``{cam: [H, W]}`` bilinear resize target.
    """

    REQUIRED_KEYS = (DatasetKey.RAW_IMAGES,)
    PRODUCED_KEYS = (DatasetKey.PROCESSED_IMAGES,)

    def __init__(
        self,
        undistort: bool = False,
        crop: Optional[Dict[str, List[int]]] = None,
        per_cam_resolution: Optional[Dict[str, List[int]]] = None,
    ):
        self.undistort = bool(undistort)
        self.crop = {cam: [int(v) for v in box] for cam, box in (crop or {}).items()}
        self.per_cam_resolution = {
            cam: (int(size[0]), int(size[1])) for cam, size in (per_cam_resolution or {}).items()
        }
        self._cv2 = None
        if self.undistort:
            try:
                import cv2  # optional dependency: only needed for undistortion

                self._cv2 = cv2
            except ImportError:
                logger.warning("image_preprocess: cv2 unavailable — undistort disabled")

    def process(self, data: dict) -> dict:
        raw_images = data.pop(DatasetKey.RAW_IMAGES)
        calib = data.get(DatasetKey.CALIB) or {}
        cameras = calib.get("cameras", {}) if isinstance(calib, dict) else {}

        processed: Dict[str, np.ndarray] = {}
        for cam, frames in raw_images.items():
            out = np.asarray(frames, dtype=np.uint8)
            if self.undistort and self._cv2 is not None:
                out = self._undistort(cam, out, cameras.get(cam))
            box = self.crop.get(cam)
            if box is not None:
                out = self._crop(cam, out, box)
            target = self.per_cam_resolution.get(cam)
            if target is not None:
                out = self._resize(out, target)
            processed[cam] = out
        data[DatasetKey.PROCESSED_IMAGES] = processed
        return data

    # ----- geometry helpers ------------------------------------------------------

    def _undistort(self, cam: str, frames: np.ndarray, camera: Optional[dict]) -> np.ndarray:
        if not camera or "intrinsics" not in camera:
            logger.warning("image_preprocess: camera %r has no intrinsics — undistort skipped", cam)
            return frames
        k = np.asarray(camera["intrinsics"], dtype=np.float64)
        dist = np.asarray(camera.get("distortion", [0.0] * 5), dtype=np.float64).reshape(-1)
        return np.stack([self._cv2.undistort(frame, k, dist) for frame in frames], axis=0)

    @staticmethod
    def _crop(cam: str, frames: np.ndarray, box: List[int]) -> np.ndarray:
        x0, y0, x1, y1 = box
        height, width = frames.shape[1:3]
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(
                f"image_preprocess: crop {box} for camera {cam!r} is outside the "
                f"{width}x{height} frame"
            )
        return np.ascontiguousarray(frames[:, y0:y1, x0:x1])

    @staticmethod
    def _resize(frames: np.ndarray, target) -> np.ndarray:
        th, tw = target
        if frames.shape[1] == th and frames.shape[2] == tw:
            return frames
        return np.stack(
            [np.asarray(Image.fromarray(f).resize((tw, th), Image.BILINEAR)) for f in frames],
            axis=0,
        )
