"""Prompt template processor (e2e P9 ``Qwen2VLPromptProcessorV3``).

Assembles the VLM prompt as a PLACEHOLDER TEMPLATE — every value is filled in
later by the text processor (P10). The skeleton follows e2e:

    system (fixed head)
      → shuffleable segments: camera / navigation image / ego status /
        navigation / conditional instructions
      → suggestion (fixed tail, usually dropped)
      → memory token (fixed)
      → assistant (fixed tail, carries <traj_start><traj_end>)

Training-time randomness (never applied outside training): the shuffleable
segments are shuffled, and every segment carries its own drop rate, so the model
learns to reason from whatever channels survive instead of hard-depending on one.

When ``mask_navigation`` is set (lane change active) the navigation text and the
navigation-image hint are dropped together — the e2e modal-elimination link
between P7 and the navigation channels.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional

import numpy as np

from openwam.dataloader.preprocessors.base import BasePreprocessor
from openwam.dataloader.preprocessors.constant import DatasetKey

__all__ = ["PromptTemplateProcessor"]

SYSTEM_TEXT = (
    "<im_start>system\nYou are a helpful assistant.<im_end>\n"
    "<im_start>user\nSuppose you are a self-driving car.\n"
)
SUGGESTION_TEXT = (
    "Pay close attention to the surrounding environment, drive defensively and "
    "minimize the risk of scratches.\n"
)
MEMORY_TEXT = (
    "Please summarize current frame in the memory token: <temporal_new_token>. "
    "The history frames are encoded in a memory bank: <temporal_memory_token>."
)
EGO_STATUS_TEXT = (
    'In your coordinate system, "x-axis = longitudinal direction", '
    '"y-axis = lateral direction". Current speed: V_x = <v_x> m/s, V_y = <v_y> m/s. '
    "<v2_navigation_speed_limit>"
)
EGO_ACC_TEXT = "Your current acceleration at x, y axes are <local_trajectory_axxys> m/s^2."
V2_PATH_TEXT = "The navigation points are <v2_navigation>."
V2_STUB_TEXT = (
    'The navigation waypoints with a format of "[offset (m), turn angle in cos, '
    'turn angle in sin, x (m), y (m)]" are <v2_stubs>.'
)
DEFAULT_CONDITIONAL = (
    "<lane_change>", "<unwanted_lane_instruction>", "<red_traffic_light>",
    "<start_instruction>", "<clc_instruction>", "<cngp_instruction>",
    "<hard_brake>", "<pullover_instruction>",
)


class PromptTemplateProcessor(BasePreprocessor):
    """Chain outputs → ``prompt_template`` (placeholder skeleton).

    Args:
        enable_random_shuffle: shuffle the shuffleable segments during training.
        drop_rate: default per-segment drop probability (training only).
        segment_drop_rates: per-segment overrides (``camera`` / ``navi_image`` /
            ``ego_status`` / ``navigation`` / ``conditional``).
        suggestion_drop_rate: suggestion segment drop probability (e2e default
            1.0, i.e. normally absent).
        use_v2_path: include the dense navigation-points sentence.
        use_v2_stub: include the fork-node sentence (PUBLIC sources only).
        clean_v2_source: ``PUBLIC`` | ``EXNGP``; EXNGP embeds its waypoints in
            the instruction text instead of a separate stub sentence.
        use_current_acc: append the current-acceleration sentence.
        camera_keys: fallback camera order when no image representation is in
            the chain dict.
        num_past_frames / frame_interval_s: camera sentence wording.
        future_horizon_s / prediction_interval_s: assistant sentence wording.
        conditional_instructions: placeholder list for the conditional segment.
    """

    REQUIRED_KEYS = ()
    PRODUCED_KEYS = (DatasetKey.PROMPT_TEMPLATE,)

    def __init__(
        self,
        enable_random_shuffle: bool = True,
        drop_rate: float = 0.0,
        segment_drop_rates: Optional[Dict[str, float]] = None,
        suggestion_drop_rate: float = 1.0,
        use_v2_path: bool = True,
        use_v2_stub: bool = True,
        clean_v2_source: str = "PUBLIC",
        use_current_acc: bool = False,
        camera_keys: Optional[List[str]] = None,
        num_past_frames: Optional[int] = None,
        frame_interval_s: float = 0.25,
        future_horizon_s: float = 6.0,
        prediction_interval_s: float = 0.25,
        conditional_instructions: Optional[List[str]] = None,
    ):
        self.enable_random_shuffle = bool(enable_random_shuffle)
        self.drop_rate = float(drop_rate)
        self.segment_drop_rates = {k: float(v) for k, v in (segment_drop_rates or {}).items()}
        self.suggestion_drop_rate = float(suggestion_drop_rate)
        self.use_v2_path = bool(use_v2_path)
        self.use_v2_stub = bool(use_v2_stub)
        self.clean_v2_source = str(clean_v2_source).upper()
        self.use_current_acc = bool(use_current_acc)
        self.camera_keys = list(camera_keys) if camera_keys else []
        self.num_past_frames = num_past_frames
        self.frame_interval_s = float(frame_interval_s)
        self.future_horizon_s = float(future_horizon_s)
        self.prediction_interval_s = float(prediction_interval_s)
        self.conditional_instructions = list(
            conditional_instructions if conditional_instructions is not None else DEFAULT_CONDITIONAL
        )

    # ----- assembly ----------------------------------------------------------------

    def process(self, data: dict) -> dict:
        nav_masked = bool(np.any(np.asarray(data.get(DatasetKey.MASK_NAVIGATION, False))))

        segments = [
            ("camera", self._camera_segment(data)),
            ("navi_image", "" if nav_masked else "<navi_img_str>"),
            ("ego_status", self._ego_status_segment()),
            ("navigation", "" if nav_masked else self._navigation_segment()),
            ("conditional", " ".join(self.conditional_instructions)),
        ]
        if self.training and self.enable_random_shuffle:
            random.shuffle(segments)

        kept: List[str] = []
        for name, text in segments:
            if not text:
                continue
            rate = self.segment_drop_rates.get(name, self.drop_rate)
            if self.training and random.random() < rate:
                continue
            kept.append(text)

        suggestion = ""
        if not (self.training and random.random() < self.suggestion_drop_rate):
            suggestion = SUGGESTION_TEXT

        assistant = (
            f"Please predict the future {self.future_horizon_s:g} seconds accelerations with "
            f"intervals of {self.prediction_interval_s:g} seconds.<im_end>\n"
            "<im_start>assistant\n<traj_start><traj_end>"
        )
        parts = [SYSTEM_TEXT, *kept, suggestion, MEMORY_TEXT, assistant]
        data[DatasetKey.PROMPT_TEMPLATE] = "".join(
            part if part.endswith(("\n", " ")) else part + " " for part in parts if part
        )
        return data

    # ----- segments ----------------------------------------------------------------

    def _camera_keys(self, data: dict) -> List[str]:
        for key in (
            DatasetKey.IMAGE_TOKEN_LEN_BY_CAM,
            DatasetKey.PIXEL_VALUES_BY_CAM,
            DatasetKey.PROCESSED_IMAGES,
            DatasetKey.RAW_IMAGES,
        ):
            value = data.get(key)
            if value:
                return list(value.keys())
        return list(self.camera_keys)

    def _num_frames(self, data: dict) -> int:
        if self.num_past_frames is not None:
            return int(self.num_past_frames)
        by_cam = data.get(DatasetKey.PIXEL_VALUES_BY_CAM)
        if by_cam:
            return int(next(iter(by_cam.values())).shape[0])
        for key in (DatasetKey.PROCESSED_IMAGES, DatasetKey.RAW_IMAGES):
            images = data.get(key)
            if images:
                return int(next(iter(images.values())).shape[0])
        canvas = data.get(DatasetKey.PIXEL_VALUES)
        if canvas is not None and len(canvas.shape) == 4:
            return int(canvas.shape[0])
        return 1

    def _camera_segment(self, data: dict) -> str:
        cams = self._camera_keys(data)
        if not cams:
            return ""
        token_lens = data.get(DatasetKey.IMAGE_TOKEN_LEN_BY_CAM) or {}
        parts = [
            f"Your past {self._num_frames(data)} frame multi-view images with intervals of "
            f"{self.frame_interval_s:g} seconds."
        ]
        for i, cam in enumerate(cams):
            token_len = token_lens.get(cam)
            marker = f"<CAM_{i}:{int(token_len)}>" if token_len is not None else f"<CAM_{i}>"
            # e2e markers read ``<cam_front_start>``; camera ids here already carry
            # the ``cam_`` prefix, so the tag stem drops it instead of doubling it.
            stem = cam[4:] if cam.startswith("cam_") else cam
            parts.append(
                f"The {cam} camera infos are <cam_{stem}_start><vision_start>"
                f"[{marker}<vision_end>]<cam_{stem}_end>."
            )
        return " ".join(parts)

    def _ego_status_segment(self) -> str:
        return EGO_STATUS_TEXT + (" " + EGO_ACC_TEXT if self.use_current_acc else "")

    def _navigation_segment(self) -> str:
        parts: List[str] = []
        if self.use_v2_path:
            parts.append(V2_PATH_TEXT)
        if self.use_v2_stub and self.clean_v2_source == "PUBLIC":
            parts.append(V2_STUB_TEXT)
        parts.append("<clean_v2_path>")
        return " ".join(parts)
