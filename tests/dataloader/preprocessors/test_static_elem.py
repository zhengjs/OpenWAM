"""P8 static-element processor: shape-constant empty lane-line block."""

import numpy as np
import pytest

from openwam.dataloader.preprocessors.constant import DatasetKey
from openwam.dataloader.preprocessors.static_elem_processor import StaticElemProcessor


def test_default_block_is_empty_and_masked():
    out = StaticElemProcessor(num_lane_lines=4, num_lane_points=20).process({})
    block = out[DatasetKey.STATIC_ELEM]
    assert block["lane_lines"].shape == (4, 20, 2)
    assert block["lane_lines_mask"].tolist() == [True, True, True, True]  # True = padding
    np.testing.assert_allclose(block["lane_lines"], 0.0)


def test_source_fills_slots_and_clears_mask():
    lines = [[[float(i), float(j)] for j in range(20)] for i in range(2)]
    proc = StaticElemProcessor(num_lane_lines=3, num_lane_points=20, source_key="map_src",
                               skip_laneline_features=False)
    block = proc.process({"map_src": lines})[DatasetKey.STATIC_ELEM]
    assert block["lane_lines_mask"].tolist() == [False, False, True]
    np.testing.assert_allclose(block["lane_lines"][0, 0], [0.0, 0.0])
    np.testing.assert_allclose(block["lane_lines"][1, 3], [1.0, 3.0])


def test_skip_laneline_features_keeps_zeros():
    proc = StaticElemProcessor(source_key="map_src", skip_laneline_features=True)
    block = proc.process({"map_src": [[[1.0, 1.0]] * 20]})[DatasetKey.STATIC_ELEM]
    np.testing.assert_allclose(block["lane_lines"], 0.0)
    assert bool(block["lane_lines_mask"].all())


def test_construction_validation():
    with pytest.raises(ValueError, match="must be >= 1"):
        StaticElemProcessor(num_lane_lines=0)
