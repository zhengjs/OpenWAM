"""P7 lane-change processor: default state, four prompt states, ALC/NLC flip."""

import numpy as np

from openwam.dataloader.preprocessors.constant import DatasetKey
from openwam.dataloader.preprocessors.lane_change_processor import LaneChangeProcessor


def test_missing_columns_degrade_to_normal():
    out = LaneChangeProcessor().process({})
    assert out[DatasetKey.FSM_ACTION] == "NORMAL"
    assert out[DatasetKey.LANE_CHANGE_DIRECTION] == "STRAIGHT"
    assert out[DatasetKey.LANE_CHANGE_STR] == ""
    assert out[DatasetKey.LANE_CHANGE_TYPE] == ""
    assert out[DatasetKey.LANE_CHANGE_REMAINING_SECONDS] == -1
    assert out[DatasetKey.MASK_NAVIGATION].tolist() == [False]
    assert out[DatasetKey.MASK_NAVIGATION].dtype == np.bool_


def test_initiate_state():
    out = LaneChangeProcessor().process({
        DatasetKey.FSM_ACTION: "READY", DatasetKey.LANE_CHANGE_DIRECTION: "LEFT",
    })
    assert out[DatasetKey.LANE_CHANGE_STR].startswith("Lane change instructions: ")
    assert "to the left" in out[DatasetKey.LANE_CHANGE_STR]
    assert out[DatasetKey.LANE_CHANGE_TYPE] == "ALC"
    assert out[DatasetKey.MASK_NAVIGATION].tolist() == [True]


def test_continue_state():
    out = LaneChangeProcessor().process({
        DatasetKey.FSM_ACTION: "EXECUTE_TO_COMPLETE", DatasetKey.LANE_CHANGE_DIRECTION: "RIGHT",
    })
    assert "Continue changing lanes to the right" in out[DatasetKey.LANE_CHANGE_STR]


def test_cancel_uses_the_correction_direction():
    out = LaneChangeProcessor().process({
        DatasetKey.FSM_ACTION: "CANCEL", DatasetKey.LANE_CHANGE_DIRECTION: "LEFT",
    })
    assert "Canceling right lane change" in out[DatasetKey.LANE_CHANGE_STR]


def test_numeric_enums_are_accepted():
    out = LaneChangeProcessor().process({
        DatasetKey.FSM_ACTION: 2, DatasetKey.LANE_CHANGE_DIRECTION: 1,  # EXECUTE / LEFT
    })
    assert out[DatasetKey.FSM_ACTION] == "EXECUTE"
    assert out[DatasetKey.LANE_CHANGE_DIRECTION] == "LEFT"
    assert out[DatasetKey.LANE_CHANGE_TYPE] == "ALC"


def test_normal_state_with_direction_resets_to_defaults():
    out = LaneChangeProcessor().process({
        DatasetKey.FSM_ACTION: "NORMAL", DatasetKey.LANE_CHANGE_DIRECTION: "LEFT",
    })
    assert out[DatasetKey.LANE_CHANGE_STR] == ""
    assert out[DatasetKey.FSM_ACTION] == "NORMAL"
    assert out[DatasetKey.LANE_CHANGE_DIRECTION] == "STRAIGHT"
    assert out[DatasetKey.MASK_NAVIGATION].tolist() == [False]


def test_unknown_state_degrades():
    out = LaneChangeProcessor().process({
        DatasetKey.FSM_ACTION: "WHATEVER", DatasetKey.LANE_CHANGE_DIRECTION: "LEFT",
    })
    assert out[DatasetKey.LANE_CHANGE_STR] == ""
    assert out[DatasetKey.FSM_ACTION] == "NORMAL"


def test_navigation_mask_augmentation_flips_alc_to_nlc():
    proc = LaneChangeProcessor(navigation_mask_rate=1.0)
    data = {DatasetKey.FSM_ACTION: "EXECUTE", DatasetKey.LANE_CHANGE_DIRECTION: "LEFT"}

    proc.training = True
    out = proc.process(dict(data))
    assert out[DatasetKey.LANE_CHANGE_TYPE] == "NLC"
    assert out[DatasetKey.MASK_NAVIGATION].tolist() == [False]

    proc.training = False  # augmentation is training-only
    out = proc.process(dict(data))
    assert out[DatasetKey.LANE_CHANGE_TYPE] == "ALC"
    assert out[DatasetKey.MASK_NAVIGATION].tolist() == [True]
