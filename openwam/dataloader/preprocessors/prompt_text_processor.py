"""Prompt text processor (e2e P10 ``TextProcessor``).

Second half of the two-stage prompt build: P9 emits a PLACEHOLDER TEMPLATE, this
stage fills every placeholder with the values the earlier processors produced and
then either leaves the raw string (WAM path, ``tokenizer=None``) or tokenizes it
(VLA path → ``input_ids`` / ``attention_mask`` / ``vlm_labels``).

Filled placeholders:
  * ``<lane_change>``               ← ``lane_change_str`` (P7)
  * ``<navi_img_str>``              ← ``navi_img_str`` (P4)
  * ``<v_x>`` / ``<v_y>``           ← current speed projected on the ego axes (P3)
  * ``<v2_navigation_speed_limit>`` ← ``speed_limit_str`` (P5)
  * ``<local_trajectory_axxys>``    ← current acceleration projected on the ego axes (P3)
  * ``<v2_navigation>``             ← valid centre-line points as a number list (P5)
  * ``<v2_stubs>``                  ← valid fork nodes, turn angle expanded to
    ``cos`` / ``sin`` (P5)
  * ``<clean_v2_path>``             ← ``nav_text_str`` (P4)
  * remaining conditional instructions ← ``conditional_texts`` (default: empty)

``mask_navigation`` (P7) blanks every navigation-derived placeholder (text / image
slots become empty, geometry slots become empty lists), so a lane change removes
the navigation content from the prompt without changing its structure. Missing
channels degrade to a constant string / empty list — the prompt shape never
depends on which topics exist.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch

from openwam.dataloader.preprocessors.base import BasePreprocessor
from openwam.dataloader.preprocessors.constant import DatasetKey

__all__ = ["PromptTextProcessor"]

_LABEL_IGNORE = -100

#: Conditional-instruction placeholders P9 emits besides ``<lane_change>``.
DEFAULT_CONDITIONAL_PLACEHOLDERS = (
    "<unwanted_lane_instruction>", "<red_traffic_light>", "<start_instruction>",
    "<clc_instruction>", "<cngp_instruction>", "<hard_brake>", "<pullover_instruction>",
)


class PromptTextProcessor(BasePreprocessor):
    """``prompt_template`` + chain values → ``prompt`` or token ids.

    Args:
        tokenizer: HF-style tokenizer (``tokenizer(text)[DatasetKey.INPUT_IDS]``).
            ``None`` keeps the WAM raw-string path.
        float_precision: decimals used when rendering numbers into the prompt.
        conditional_texts: ``{placeholder: text}`` for the conditional-instruction
            slots; anything not given renders as an empty string.
        fill_trajectory: replace ``<traj_start>`` / ``<traj_end>`` with the numeric
            future trajectory instead of leaving the model-side markers.
        max_length: truncate the token sequence (and its labels) to this length.
    """

    REQUIRED_KEYS = (DatasetKey.PROMPT_TEMPLATE,)
    PRODUCED_KEYS = (
        DatasetKey.PROMPT, DatasetKey.INPUT_IDS, DatasetKey.ATTENTION_MASK, DatasetKey.VLM_LABELS,
    )

    def __init__(
        self,
        tokenizer=None,
        float_precision: int = 2,
        conditional_texts: Optional[Dict[str, str]] = None,
        fill_trajectory: bool = False,
        max_length: Optional[int] = None,
    ):
        self.tokenizer = tokenizer
        self.float_precision = int(float_precision)
        self.conditional_texts = {
            key: str(value) for key, value in (conditional_texts or {}).items()
        }
        self.fill_trajectory = bool(fill_trajectory)
        self.max_length = int(max_length) if max_length else None

    # ----- main ------------------------------------------------------------------

    def process(self, data: dict) -> dict:
        prompt = self._fill(data)
        if self.tokenizer is None:
            # WAM path: the assembled string is encoded model-side.
            data[DatasetKey.PROMPT] = prompt
            return data

        encoded = self.tokenizer(prompt)
        input_ids = torch.as_tensor(encoded[DatasetKey.INPUT_IDS], dtype=torch.long)
        labels = input_ids.clone()

        cot_text = data.get(DatasetKey.COT_TEXT)
        if cot_text:
            cot_ids = torch.as_tensor(
                self.tokenizer(" " + cot_text)[DatasetKey.INPUT_IDS], dtype=torch.long
            )
            labels = torch.cat([labels, cot_ids], dim=0)
            input_ids = torch.cat([input_ids, cot_ids], dim=0)
            labels[: len(encoded[DatasetKey.INPUT_IDS])] = _LABEL_IGNORE  # supervise CoT only

        if self.max_length is not None:
            input_ids = input_ids[: self.max_length]
            labels = labels[: self.max_length]

        data[DatasetKey.PROMPT] = None  # token path replaces the raw-string path
        data[DatasetKey.INPUT_IDS] = input_ids
        data[DatasetKey.ATTENTION_MASK] = torch.ones_like(input_ids)
        data[DatasetKey.VLM_LABELS] = labels
        return data

    # ----- placeholder filling ---------------------------------------------------

    def _fill(self, data: dict) -> str:
        text = data[DatasetKey.PROMPT_TEMPLATE]
        nav_masked = bool(np.any(np.asarray(data.get(DatasetKey.MASK_NAVIGATION, False))))

        speed, yaw = self._current_speed_yaw(data)
        accel = self._scalar(data.get(DatasetKey.LOCAL_TRAJECTORY_ALON))
        replacements = {
            "<lane_change>": data.get(DatasetKey.LANE_CHANGE_STR, "") or "",
            "<navi_img_str>": "" if nav_masked else (data.get(DatasetKey.NAVI_IMG_STR, "") or ""),
            "<v_x>": self._num(speed * np.cos(yaw)),
            "<v_y>": self._num(speed * np.sin(yaw)),
            "<v2_navigation_speed_limit>": (
                "" if nav_masked else (data.get(DatasetKey.SPEED_LIMIT_STR, "") or "")
            ),
            "<local_trajectory_axxys>": (
                f"[{self._num(accel * np.cos(yaw))}, {self._num(accel * np.sin(yaw))}]"
            ),
            "<v2_navigation>": "[]" if nav_masked else self._navigation_points(data),
            "<v2_stubs>": "[]" if nav_masked else self._stubs(data),
            "<clean_v2_path>": "" if nav_masked else (data.get(DatasetKey.NAV_TEXT_STR, "") or ""),
        }
        for placeholder in DEFAULT_CONDITIONAL_PLACEHOLDERS:
            replacements.setdefault(placeholder, self.conditional_texts.get(placeholder, ""))
        for placeholder, value in self.conditional_texts.items():
            replacements[placeholder] = value
        if self.fill_trajectory:
            replacements["<traj_start>"] = self._trajectory_text(data)
            replacements["<traj_end>"] = ""

        for placeholder, value in replacements.items():
            if placeholder in text:
                text = text.replace(placeholder, value)
        return text

    # ----- value rendering -------------------------------------------------------

    @staticmethod
    def _scalar(value) -> float:
        if value is None:
            return 0.0
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        return float(arr[0]) if arr.size else 0.0

    def _current_speed_yaw(self, data: dict):
        """``(v, yaw)`` of the current frame; falls back to ``ego_current_state``."""
        speed = data.get(DatasetKey.LOCAL_TRAJECTORY_WJD)
        yaw = data.get(DatasetKey.LOCAL_TRAJECTORY_YAW)
        state = data.get(DatasetKey.EGO_CURRENT_STATE)
        if speed is None and state is not None:
            speed = np.asarray(state, dtype=np.float64).reshape(-1)[3]
        if yaw is None and state is not None:
            yaw = np.asarray(state, dtype=np.float64).reshape(-1)[2]
        return self._scalar(speed), self._scalar(yaw)

    def _num(self, value: float) -> str:
        rounded = round(float(value), self.float_precision)
        if rounded == 0:
            rounded = 0.0  # never render "-0.00"
        return f"{rounded:.{self.float_precision}f}"

    def _rows(self, values, mask, width: int) -> List[List[float]]:
        arr = np.asarray(values, dtype=np.float64).reshape(-1, width) if values is not None else None
        if arr is None or arr.size == 0:
            return []
        keep = np.ones(len(arr), dtype=bool)
        if mask is not None:
            keep = ~np.asarray(mask, dtype=bool).reshape(-1)[: len(arr)]
        return arr[keep].tolist()

    def _navigation_points(self, data: dict) -> str:
        rows = self._rows(
            data.get(DatasetKey.V2_NAVIGATION), data.get(DatasetKey.V2_NAVIGATION_MASK), 2
        )
        if not rows:
            return "[]"
        return "[" + ", ".join(f"[{self._num(r[0])}, {self._num(r[1])}]" for r in rows) + "]"

    def _stubs(self, data: dict) -> str:
        """Fork nodes → ``[offset, cos(turn), sin(turn), x, y]`` (e2e prompt format)."""
        rows = self._rows(data.get(DatasetKey.V2_STUBS), data.get(DatasetKey.V2_STUBS_MASK), 5)
        if not rows:
            return "[]"
        parts = []
        for offset, turn_angle, _is_main, x, y in rows:
            parts.append(
                f"[{self._num(offset)}, {self._num(np.cos(turn_angle))}, "
                f"{self._num(np.sin(turn_angle))}, {self._num(x)}, {self._num(y)}]"
            )
        return "[" + ", ".join(parts) + "]"

    def _trajectory_text(self, data: dict) -> str:
        future = data.get(DatasetKey.FUTURE_TRAJECTORY)
        if future is None:
            return ""
        arr = np.asarray(future, dtype=np.float64).reshape(-1, 2)
        return "[" + ", ".join(f"[{self._num(r[0])}, {self._num(r[1])}]" for r in arr) + "]"
