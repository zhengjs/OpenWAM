"""Image pixel pre-processing over the decoded frames (e2e P2 ``DataPreProcessor``).

Geometry: optional per-camera undistortion (cv2, optional dependency), optional
crop ``{cam: [x0, y0, x1, y1]}`` and optional resize ``{cam: [H, W]}`` (PIL
bilinear). Augmentation: optional training-only color jitter, reusing
``utils/video_augment.py::VideoColorJitter`` (factors sampled ONCE per sample,
shared by every camera and frame). Emits uint8 ``[T, H, W, 3]`` per camera and
deliberately does NOT normalize: pixel scaling stays in the layout stage
(``multiview_image``) so the existing ``/255`` path is untouched.

``calib`` is kept in sync with the emitted pixels: undistortion zeroes the
distortion coefficients, crop shifts the principal point, resize scales focal
lengths and principal point. Extrinsics (camera -> ego-rig) are image-space
independent and stay untouched.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from openwam.dataloader.preprocessors.base import BasePreprocessor
from openwam.dataloader.preprocessors.constant import DatasetKey
from openwam.dataloader.utils.video_augment import VideoColorJitter, color_jitter_enabled

logger = logging.getLogger(__name__)

__all__ = ["ImagePreprocessProcessor"]


def _intrinsics(cam: str, camera: Optional[dict]) -> Optional[np.ndarray]:
    """``camera["intrinsics"]`` as a writable 3x3 array, or None when unusable."""
    if not camera or "intrinsics" not in camera:
        return None
    k = np.asarray(camera["intrinsics"], dtype=np.float64)
    if k.shape != (3, 3):
        logger.warning(
            "image_preprocess: camera %r intrinsics have shape %s, expected 3x3 — calib left as is",
            cam,
            k.shape,
        )
        return None
    return k.copy()


def _shift_principal_point(cam: str, camera: Optional[dict], dx: int, dy: int) -> Optional[dict]:
    """Crop offset ``(dx, dy)`` pixels: the principal point moves with the image."""
    k = _intrinsics(cam, camera)
    if k is None:
        return camera
    k[0, 2] -= dx
    k[1, 2] -= dy
    return {**camera, "intrinsics": k.tolist()}


def _scale_intrinsics(cam: str, camera: Optional[dict], src_hw, dst_hw) -> Optional[dict]:
    """Resize ``src_hw`` -> ``dst_hw``: focal lengths and principal point scale with it."""
    k = _intrinsics(cam, camera)
    if k is None:
        return camera
    sy, sx = dst_hw[0] / src_hw[0], dst_hw[1] / src_hw[1]
    if (sx, sy) == (1.0, 1.0):
        return camera
    k[0, :] *= sx  # fx, skew, cx
    k[1, :] *= sy  # fy, skew, cy
    return {**camera, "intrinsics": k.tolist()}


class ImagePreprocessProcessor(BasePreprocessor):
    """``raw_images`` (+ ``calib``) → ``processed_images`` (uint8, same layout).

    Args:
        undistort: run ``cv2.undistort`` with ``calib["cameras"][cam]
            ["intrinsics"]`` (+ optional ``distortion``). Skipped with a warning
            when cv2 is unavailable or the camera has no intrinsics.
        crop: ``{cam: [x0, y0, x1, y1]}`` pixel box applied before resize.
        per_cam_resolution: ``{cam: [H, W]}`` bilinear resize target.
        color_jitter: ``{brightness, contrast, saturation, hue}`` strengths; any
            set value enables the training-only jitter (applied AFTER geometry, so
            it runs on the downscaled frames, one factor sample for all
            cameras/frames). ``None``/``{}`` disables it.

    ``calib`` is written back so it describes the emitted pixels: undistortion
    zeroes ``distortion`` (the rectified view is pinhole), crop shifts the
    principal point, resize scales ``fx``/``fy``/``cx``/``cy``. Extrinsics are
    untouched. Cameras without a usable 3x3 ``intrinsics`` keep their entry as is.
    """

    REQUIRED_KEYS = (DatasetKey.RAW_IMAGES,)
    PRODUCED_KEYS = (DatasetKey.PROCESSED_IMAGES,)

    def __init__(
        self,
        undistort: bool = False,
        crop: Optional[Dict[str, List[int]]] = None,
        per_cam_resolution: Optional[Dict[str, List[int]]] = None,
        color_jitter: Optional[Dict[str, float]] = None,
    ):
        self.undistort = bool(undistort)
        self.crop = {cam: [int(v) for v in box] for cam, box in (crop or {}).items()}
        self.per_cam_resolution = {
            cam: (int(size[0]), int(size[1])) for cam, size in (per_cam_resolution or {}).items()
        }
        self._color_jitter = None
        if color_jitter_enabled(color_jitter):
            self._color_jitter = VideoColorJitter(
                brightness=float(color_jitter.get("brightness", 0.2)),
                contrast=float(color_jitter.get("contrast", 0.2)),
                saturation=float(color_jitter.get("saturation", 0.2)),
                hue=float(color_jitter.get("hue", 0.0)),
            )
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
        updated: Dict[str, dict] = {}
        for cam, frames in raw_images.items():
            out = np.asarray(frames, dtype=np.uint8)
            camera = cameras.get(cam)
            if self.undistort and self._cv2 is not None:
                out, camera = self._undistort(cam, out, camera)
            box = self.crop.get(cam)
            if box is not None:
                out = self._crop(cam, out, box)
                camera = _shift_principal_point(cam, camera, box[0], box[1])
            target = self.per_cam_resolution.get(cam)
            if target is not None:
                source_hw = out.shape[1:3]
                out = self._resize(out, target)
                camera = _scale_intrinsics(cam, camera, source_hw, out.shape[1:3])
            processed[cam] = out
            if camera is not None:
                updated[cam] = camera
        # Jitter last: the enhancement cost scales with pixel count, so it runs on
        # the geometry output instead of the full-resolution decode.
        if self._color_jitter is not None and self.training:
            processed = self._jitter(processed)
        data[DatasetKey.PROCESSED_IMAGES] = processed
        if updated:
            # calib must describe the pixels just emitted (new grid / pinhole view).
            data[DatasetKey.CALIB] = {**calib, "cameras": {**cameras, **updated}}
        return data

    # ----- helpers ---------------------------------------------------------------

    def _jitter(self, images: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """One factor sample for the whole sample: all cameras and frames share it."""
        cams = list(images)
        video = [Image.fromarray(np.asarray(frame, dtype=np.uint8)) for cam in cams for frame in images[cam]]
        jittered = self._color_jitter.apply({"video": video})["video"]
        out: Dict[str, np.ndarray] = {}
        start = 0
        for cam in cams:
            count = len(images[cam])
            out[cam] = np.stack([np.asarray(p, dtype=np.uint8) for p in jittered[start : start + count]], axis=0)
            start += count
        return out

    def _undistort(self, cam: str, frames: np.ndarray, camera: Optional[dict]):
        """Rectify with ``cv2.undistort``, keeping ``intrinsics`` as the new camera
        matrix, and return ``(frames, camera)`` with the coefficients zeroed.

        Missing / malformed intrinsics degrade to a no-op (warn, keep the sample).
        """
        k = _intrinsics(cam, camera)
        if k is None:
            if not camera or "intrinsics" not in camera:
                logger.warning("image_preprocess: camera %r has no intrinsics — undistort skipped", cam)
            return frames, camera
        dist = np.asarray(camera.get("distortion", [0.0] * 5), dtype=np.float64).reshape(-1)
        out = np.stack([self._cv2.undistort(frame, k, dist) for frame in frames], axis=0)
        return out, {**camera, "distortion": [0.0] * len(dist)}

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
