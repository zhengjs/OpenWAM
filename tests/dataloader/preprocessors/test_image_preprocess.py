"""P2 image geometry processor: undistort / crop / resize (uint8, no normalization)."""

import copy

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
    assert DatasetKey.CALIB not in out  # no calib in -> none invented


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
    assert out[DatasetKey.CALIB] == {"cameras": {}}  # calib left untouched


def test_undistort_with_identity_intrinsics_is_identity():
    pytest.importorskip("cv2")
    proc = ImagePreprocessProcessor(undistort=True)
    frames = _frames(t=1, h=16, w=16)
    calib = {"cameras": {"cam_front": {"intrinsics": [[16.0, 0.0, 8.0], [0.0, 16.0, 8.0], [0.0, 0.0, 1.0]]}}}
    out = proc.process({DatasetKey.RAW_IMAGES: {"cam_front": frames}, DatasetKey.CALIB: calib})
    assert out[DatasetKey.PROCESSED_IMAGES]["cam_front"].shape == frames.shape


def test_calib_tracks_undistort_crop_and_resize():
    """One example covers the whole calib contract.

    Undistort zeroes the coefficients (rectified = pinhole), crop shifts the
    principal point, resize scales fx/fy/cx/cy; extrinsics and the other calib
    keys survive, unusable intrinsics degrade to "left as is", jitter is
    photometric so it must not move calib, and the caller's dict is never
    mutated in place.
    """
    pytest.importorskip("cv2")
    calib = {
        "meta": "keep",
        "cameras": {
            "cam_front": {
                "intrinsics": [[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]],
                "distortion": [0.1, 0.02, 0.0, 0.0, 0.0],
                "extrinsics": np.eye(4).tolist(),
            },
            # Malformed intrinsics: this entry must come back exactly as it was.
            "cam_rear": {"intrinsics": [[10.0, 0.0, 5.0]]},
        },
    }
    original = copy.deepcopy(calib)
    proc = ImagePreprocessProcessor(
        undistort=True,
        crop={"cam_front": [10, 5, 60, 45]},                            # -> [H=40, W=50]
        per_cam_resolution={"cam_front": [20, 25], "cam_rear": [4, 5]},  # sx = sy = 0.5
        color_jitter={"brightness": 0.2},
    )
    out = proc.process({
        DatasetKey.RAW_IMAGES: {
            "cam_front": np.zeros((1, 80, 100, 3), np.uint8),
            "cam_rear": np.zeros((1, 8, 10, 3), np.uint8),
        },
        DatasetKey.CALIB: calib,
    })

    assert out[DatasetKey.PROCESSED_IMAGES]["cam_front"].shape == (1, 20, 25, 3)
    cameras = out[DatasetKey.CALIB]["cameras"]
    # crop (10, 5): cx 50 -> 40, cy 40 -> 35; resize 40x50 -> 20x25: everything x0.5
    assert cameras["cam_front"]["intrinsics"] == [[50.0, 0.0, 20.0], [0.0, 50.0, 17.5], [0.0, 0.0, 1.0]]
    assert cameras["cam_front"]["distortion"] == [0.0] * 5
    assert cameras["cam_front"]["extrinsics"] == np.eye(4).tolist()
    assert cameras["cam_rear"] == {"intrinsics": [[10.0, 0.0, 5.0]]}
    assert out[DatasetKey.CALIB]["meta"] == "keep"
    assert calib == original
