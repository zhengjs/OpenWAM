"""P5 navigation geometry processor: constant degradation + optional V2 source."""

import numpy as np
import pytest

from openwam.dataloader.preprocessors.constant import DatasetKey
from openwam.dataloader.preprocessors.navigation_geometry_processor import NavigationGeometryProcessor


def test_default_degradation_is_shape_constant():
    out = NavigationGeometryProcessor(num_points=20, max_used_stubs=3).process({})

    assert out[DatasetKey.V2_NAVIGATION].shape == (20, 2)
    assert out[DatasetKey.V2_NAVIGATION_MASK].shape == (20,)
    assert bool(out[DatasetKey.V2_NAVIGATION_MASK].all())  # True = invalid
    assert out[DatasetKey.V2_STUBS].shape == (3, 5)
    assert bool(out[DatasetKey.V2_STUBS_MASK].all())
    assert out[DatasetKey.SPEED_LIMIT] == 0.0
    assert out[DatasetKey.SPEED_LIMIT_MASK] is True
    assert out[DatasetKey.SPEED_LIMIT_STR] == ""


def test_source_key_fills_channels():
    source = {
        "points": [[1.0, 2.0], [3.0, 4.0]],
        "stubs": [[10.0, 0.5, 1.0, 20.0, 30.0]],
        "speed_limit_kph": 36.0,
    }
    proc = NavigationGeometryProcessor(num_points=4, max_used_stubs=2, source_key="nav_src")
    out = proc.process({"nav_src": source})

    np.testing.assert_allclose(out[DatasetKey.V2_NAVIGATION][:2], [[1.0, 2.0], [3.0, 4.0]])
    assert out[DatasetKey.V2_NAVIGATION_MASK].tolist() == [False, False, True, True]
    assert out[DatasetKey.V2_STUBS_MASK].tolist() == [False, True]
    assert out[DatasetKey.SPEED_LIMIT] == pytest.approx(10.0)  # 36 km/h -> 10 m/s
    assert out[DatasetKey.SPEED_LIMIT_MASK] is False
    assert "10.00 m/s" in out[DatasetKey.SPEED_LIMIT_STR]


def test_out_of_range_speed_limit_is_invalid():
    proc = NavigationGeometryProcessor(source_key="nav_src")
    out = proc.process({"nav_src": {"speed_limit_kph": 999.0}})
    assert out[DatasetKey.SPEED_LIMIT_MASK] is True
    assert out[DatasetKey.SPEED_LIMIT_STR] == ""


def test_malformed_source_degrades_instead_of_raising():
    """e2e wraps the whole processor in try/except: a bad source must not drop the sample."""
    proc = NavigationGeometryProcessor(num_points=5, max_used_stubs=2, source_key="nav_src")
    out = proc.process({"nav_src": {"points": "not-a-list"}})
    assert out[DatasetKey.V2_NAVIGATION].shape == (5, 2)
    assert bool(out[DatasetKey.V2_NAVIGATION_MASK].all())


def test_construction_validation():
    with pytest.raises(ValueError, match="must be >= 1"):
        NavigationGeometryProcessor(num_points=0)
