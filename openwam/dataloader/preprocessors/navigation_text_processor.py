"""Navigation text processor (e2e P4 ``CleanV2PathProcessor``).

Runtime fold of ``topics/navigation.parquet`` at the sample anchor into the
in-force English instruction (+ chain-of-thought target), plus the navigation
screenshot channel.

Track B has no navigation-panel screenshot source, so the image channel is a
CONSTANT empty placeholder with the e2e empty-image prompt hint — the tensor
shape never changes, which is what keeps batches stackable when the topic is
missing, masked, or dropped by ``navi_image_dropout_ratio``.

Fallback text (e2e): ``Navigation instructions: continue to reach the next road
segment.`` — the prompt structure stays constant when navigation is absent.
"""

from __future__ import annotations

import logging
import random
from typing import List, Optional

import numpy as np

from openwam.dataloader.preprocessors.base import BasePreprocessor
from openwam.dataloader.preprocessors.constant import DatasetKey
from openwam.dataloader.utils.clip_reader import ClipReader
from openwam.dataloader.utils.ingest import nearest_instruction

logger = logging.getLogger(__name__)

__all__ = ["NavigationTextProcessor"]

FALLBACK_NAV_TEXT = "Navigation instructions: continue to reach the next road segment."
EMPTY_IMAGE_STR = "<EMPTY_IMAGE_START><NAVI_IMG><EMPTY_IMAGE_END>"


class NavigationTextProcessor(BasePreprocessor):
    """``clip_uri`` + ``anchor_timestamp_us`` → ``nav_text_str`` / ``navi_image``.

    Args:
        fallback_text: written when no instruction is in force at the anchor.
        instruction_template: wraps a raw instruction phrase into the e2e
            sentence form. Instructions that already read as a navigation
            sentence are passed through unchanged.
        navi_image_size: ``[H, W]`` of the constant empty placeholder.
        use_navi_image: emit the image channel at all.
        navi_image_dropout_ratio: training-time probability of dropping the
            image channel from the prompt (the placeholder tensor stays).
        prefer_runtime_topic: read the parquet topic instead of trusting the
            Lance-folded ``nav_instruction`` / ``cot_text`` columns.
    """

    is_training_only = True

    REQUIRED_KEYS = (DatasetKey.CLIP_URI, DatasetKey.ANCHOR_TIMESTAMP_US)
    PRODUCED_KEYS = (DatasetKey.NAV_TEXT_STR, DatasetKey.NAVI_IMAGE, DatasetKey.NAVI_IMG_STR,)

    def __init__(
        self,
        fallback_text: str = FALLBACK_NAV_TEXT,
        instruction_template: str = "Navigation instructions: {instruction}.",
        navi_image_size: Optional[List[int]] = None,
        use_navi_image: bool = True,
        navi_image_dropout_ratio: float = 0.0,
        prefer_runtime_topic: bool = True,
    ):
        self.fallback_text = fallback_text
        self.instruction_template = instruction_template
        self.navi_image_size = tuple(int(v) for v in (navi_image_size or (128, 256)))
        if len(self.navi_image_size) != 2:
            raise ValueError("navigation_text: navi_image_size must be [H, W]")
        self.use_navi_image = bool(use_navi_image)
        self.navi_image_dropout_ratio = float(navi_image_dropout_ratio)
        self.prefer_runtime_topic = bool(prefer_runtime_topic)

    def process(self, data: dict) -> dict:
        clip_uri = data[DatasetKey.CLIP_URI]
        anchor_us = data[DatasetKey.ANCHOR_TIMESTAMP_US]
        if clip_uri == "" or anchor_us is None:
            raise ValueError("navigation_text: requires clip_uri + anchor_timestamp_us (Lance index block)")

        instruction = data.get(DatasetKey.NAV_INSTRUCTION, "") or ""
        if self.prefer_runtime_topic:
            runtime = self._runtime_instruction(clip_uri, int(anchor_us) * 1000)
            if runtime is not None:
                instruction, cot = runtime
                if instruction:
                    data[DatasetKey.NAV_INSTRUCTION] = instruction
                if cot:
                    data[DatasetKey.COT_TEXT] = cot

        data[DatasetKey.NAV_TEXT_STR] = self._render(instruction)

        if not self.use_navi_image:
            data[DatasetKey.NAVI_IMAGE] = None
            data[DatasetKey.NAVI_IMG_STR] = ""
            return data

        height, width = self.navi_image_size
        # Shape-constant placeholder: Track B has no navigation-panel screenshot.
        data[DatasetKey.NAVI_IMAGE] = np.zeros((1, height, width, 3), dtype=np.uint8)
        dropped = self.training and random.random() < self.navi_image_dropout_ratio
        data[DatasetKey.NAVI_IMG_STR] = "" if dropped else EMPTY_IMAGE_STR
        return data

    # ----- helpers -----------------------------------------------------------------

    def _runtime_instruction(self, clip_uri: str, anchor_ns: int):
        table = ClipReader.instance().handle(clip_uri).navigation
        if table is None:
            logger.debug("navigation_text: %s has no navigation.parquet — using the index column", clip_uri)
            return None
        ts = np.asarray(table.column("timestamp_ns").to_pylist(), dtype=np.int64)
        order = np.argsort(ts)
        ts = ts[order]
        texts = [table.column("instruction")[int(i)].as_py() or "" for i in order]
        cots = (
            [table.column("cot_text")[int(i)].as_py() or "" for i in order]
            if "cot_text" in table.column_names
            else [""] * len(ts)
        )
        instruction, cot = nearest_instruction(ts, texts, cots, anchor_ns)
        return instruction or "", cot

    def _render(self, instruction: str) -> str:
        text = (instruction or "").strip()
        if not text:
            return self.fallback_text
        if text.lower().startswith("navigation instructions"):
            return text
        return self.instruction_template.format(instruction=text.rstrip(". "))
