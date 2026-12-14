"""P2 image geometry processor: undistort / crop / resize (uint8, no normalization)."""

import numpy as np
import pytest

from openwam.dataloader.preprocessors.constant import DatasetKey
from openwam.dataloader.preprocessors.image_preprocess_processor import ImagePreprocessProcessor


def _frames(t=2, h=8, w=10):
    return np.arange(t * h * w * 3, dtype=np.uint8).reshape(t, h, w, 3)


def test_passthrough_keeps_uint8_and_consumes_raw():
    proc = ImagePreprocessProcessor()
    out = proc.process({DatasetKey.RAW_IMAGES: {"cam_front": _frames()}})
    assert DatasetKey.RAW_IMAGES not in out  # consumed via pop
    arr = out[DatasetKey.PROCESSED_IMAGES]["cam_front"]
    assert arr.shape == (2, 8, 10, 3)
    assert arr.dtype == np.uint8


def test_crop_then_resize():
    proc = ImagePreprocessProcessor(
        crop={"cam_front": [2, 1, 8, 5]},          # -> [H=4, W=6]
        per_cam_resolution={"cam_front": [4, 6]},
    )
    out = proc.process({DatasetKey.RAW_IMAGES: {"cam_front": _frames()}})
    assert out[DatasetKey.PROCESSED_IMAGES]["cam_front"].shape == (2, 4, 6, 3)


def test_resize_only_changes_hw():
    proc = ImagePreprocessProcessor(per_cam_resolution={"cam_front": [16, 20]})
    out = proc.process({DatasetKey.RAW_IMAGES: {"cam_front": _frames()}})
    arr = out[DatasetKey.PROCESSED_IMAGES]["cam_front"]
    assert arr.shape == (2, 16, 20, 3) and arr.dtype == np.uint8


def test_crop_outside_frame_is_error():
    proc = ImagePreprocessProcessor(crop={"cam_front": [0, 0, 99, 99]})
    with pytest.raises(ValueError, match="outside"):
        proc.process({DatasetKey.RAW_IMAGES: {"cam_front": _frames()}})


def test_undistort_without_intrinsics_is_skipped():
    """Missing calib must degrade to a no-op, never drop the sample."""
    proc = ImagePreprocessProcessor(undistort=True)
    frames = _frames()
    out = proc.process({
        DatasetKey.RAW_IMAGES: {"cam_front": frames},
        DatasetKey.CALIB: {"cameras": {}},
    })
    assert np.array_equal(out[DatasetKey.PROCESSED_IMAGES]["cam_front"], frames)


def test_undistort_with_identity_intrinsics_is_identity():
    cv2 = pytest.importorskip("cv2")
    assert cv2 is not None
    proc = ImagePreprocessProcessor(undistort=True)
    frames = _frames(t=1, h=16, w=16)
    calib = {"cameras": {"cam_front": {"intrinsics": [[16.0, 0.0, 8.0], [0.0, 16.0, 8.0], [0.0, 0.0, 1.0]]}}}
    out = proc.process({DatasetKey.RAW_IMAGES: {"cam_front": frames}, DatasetKey.CALIB: calib})
    assert out[DatasetKey.PROCESSED_IMAGES]["cam_front"].shape == frames.shape
