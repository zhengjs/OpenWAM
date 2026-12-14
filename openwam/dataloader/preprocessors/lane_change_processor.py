"""Lane-change processor (e2e P7 ``LaneChangeProcessor``).

Turns the driver-initiated lane-change state machine into a prompt instruction
and masks navigation while a lane change is active (lane change and navigation
are mutually exclusive signals).

Inputs are OPTIONAL Lance columns (``fsm_action`` / ``lane_change_direction``);
Track B indices usually carry neither, so the default path writes the e2e
no-change values: ``NORMAL`` / ``STRAIGHT`` / empty string /
``REMAINING_SECONDS = -1`` with the navigation mask cleared.

Training augmentation (``navigation_mask_rate``): an ALC sample is flipped to
NLC with the navigation mask cleared, so the model cannot memorise
"lane change ⇒ ignore navigation".

The produced ``mask_navigation`` is consumed downstream by the prompt stages
(P9/P10), which drop the navigation segment and the navigation-image hint when
any slot is set — the same text/image modal-elimination link e2e wires between
P7 and the navigation image.
"""

from __future__ import annotations

import random

import numpy as np

from openwam.dataloader.preprocessors.base import BasePreprocessor
from openwam.dataloader.preprocessors.constant import DatasetKey

__all__ = ["LaneChangeProcessor"]

# e2e native enum values (READY=1 / EXECUTE=2 / EXECUTE_TO_COMPLETE=3 / CANCEL=4,
# LEFT=1 / RIGHT=2) and their string forms.
_FSM_STATES = {
    "NORMAL": "NORMAL", "READY": "READY", "EXECUTE": "EXECUTE",
    "EXECUTE_TO_COMPLETE": "EXECUTE_TO_COMPLETE", "CANCEL": "CANCEL",
    0: "NORMAL", 1: "READY", 2: "EXECUTE", 3: "EXECUTE_TO_COMPLETE", 4: "CANCEL",
}
_DIRECTIONS = {"STRAIGHT": "STRAIGHT", "LEFT": "LEFT", "RIGHT": "RIGHT", 0: "STRAIGHT", 1: "LEFT", 2: "RIGHT"}
_DIRECTION_WORD = {"LEFT": "left", "RIGHT": "right"}
_OPPOSITE = {"LEFT": "right", "RIGHT": "left"}

_INITIATE = (
    "Driver initiated a lane change to the {direction}. Move smoothly into the adjacent "
    "{direction} lane only, never cross more than one lane."
)
_CONTINUE = "Continue changing lanes to the {direction}. Stay smooth and enter only the next {direction} lane."
_CANCEL = (
    "Canceling {direction} lane change. Return to the center of the current lane and "
    "continue straight ahead."
)
_PREFIX = "Lane change instructions: "


class LaneChangeProcessor(BasePreprocessor):
    """Optional ``fsm_action`` / ``lane_change_direction`` → lane-change prompt.

    Args:
        navigation_mask_rate: training-time probability of flipping an ALC sample
            to NLC (navigation mask cleared).
    """

    REQUIRED_KEYS = ()
    PRODUCED_KEYS = (
        DatasetKey.LANE_CHANGE_STR, DatasetKey.LANE_CHANGE_TYPE,
        DatasetKey.LANE_CHANGE_REMAINING_SECONDS, DatasetKey.MASK_NAVIGATION,
    )

    def __init__(self, navigation_mask_rate: float = 0.0):
        self.navigation_mask_rate = float(navigation_mask_rate)

    def process(self, data: dict) -> dict:
        state = self._normalize(data.get(DatasetKey.FSM_ACTION), _FSM_STATES, "NORMAL")
        direction = self._normalize(data.get(DatasetKey.LANE_CHANGE_DIRECTION), _DIRECTIONS, "STRAIGHT")

        instruction = self._generate_prompt(state, direction)
        mask = np.zeros(1, dtype=bool)  # slot 0 == MASK_NAVIGATION_FOR_ALC
        lane_change_type = ""
        if instruction:
            lane_change_type = "ALC"
            mask[0] = True
            if self.training and random.random() < self.navigation_mask_rate:
                lane_change_type = "NLC"
                mask[0] = False
        else:
            # Invalid / non-lane-change combination: reset to the e2e defaults.
            state, direction = "NORMAL", "STRAIGHT"

        data[DatasetKey.FSM_ACTION] = state
        data[DatasetKey.LANE_CHANGE_DIRECTION] = direction
        data[DatasetKey.LANE_CHANGE_STR] = instruction
        data[DatasetKey.LANE_CHANGE_TYPE] = lane_change_type
        data[DatasetKey.LANE_CHANGE_REMAINING_SECONDS] = -1
        data[DatasetKey.MASK_NAVIGATION] = mask
        return data

    # ----- helpers -----------------------------------------------------------------

    @staticmethod
    def _normalize(value, table: dict, default: str) -> str:
        if value is None:
            return default
        key = value.upper() if isinstance(value, str) else value
        return table.get(key, default)

    @staticmethod
    def _generate_prompt(state: str, direction: str) -> str:
        """e2e ``_generate_lane_change_prompt`` (CANCEL uses the CORRECTION direction)."""
        if direction not in _DIRECTION_WORD:
            return ""
        if state in ("READY", "EXECUTE"):
            body = _INITIATE.format(direction=_DIRECTION_WORD[direction])
        elif state == "EXECUTE_TO_COMPLETE":
            body = _CONTINUE.format(direction=_DIRECTION_WORD[direction])
        elif state == "CANCEL":
            body = _CANCEL.format(direction=_OPPOSITE[direction])
        else:
            return ""
        return f"{_PREFIX}{body}\n"
