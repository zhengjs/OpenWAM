"""VLA prompt tokenization processor (spec_data_zh.md §5).

Builds the language half of the context: camera-token prefix + optional state
readout (``EgoStateProcessor.state2str``) + navigation instruction (+ optional
chain-of-thought text) → ``input_ids`` / ``attention_mask`` / ``vlm_labels``.

Supervision convention: when ``cot_text`` is present, the prefix+instruction
tokens are masked to ``-100`` and only the CoT span is supervised; without
``cot_text`` the full sequence is supervised (world-model/VLA prompt loss).
"""

from __future__ import annotations

from typing import List, Optional

import torch

from openwam.dataloader.preprocessors.base import BasePreprocessor
from openwam.dataloader.preprocessors.constant import DatasetKey

__all__ = ["VLAPromptTokenizeProcessor"]

_LABEL_IGNORE = -100


class VLAPromptTokenizeProcessor(BasePreprocessor):
    """``nav_instruction`` (+ state readout / camera tokens / cot_text) → token ids.

    Args:
        tokenizer: HF-style tokenizer (``tokenizer(text)[DatasetKey.INPUT_IDS]``).
        camera_tokens: optional token string(s) prepended as visual placeholders
            (expansion order is the configured camera order).
        use_state2str: prepend an ``EgoStateProcessor.state2str`` readout of
            ``ctx.ego_state_tensor`` (requires that processor to run first).
        state2str_fn: override for the state readout callable.
    """

    def __init__(
        self,
        tokenizer,
        camera_tokens: Optional[str] = None,
        use_state2str: bool = False,
        state2str_fn=None,
    ):
        self.tokenizer = tokenizer
        self.camera_tokens = camera_tokens
        self.use_state2str = use_state2str
        self.state2str_fn = state2str_fn

    REQUIRED_KEYS = ()
    PRODUCED_KEYS = (DatasetKey.PROMPT, DatasetKey.INPUT_IDS, DatasetKey.ATTENTION_MASK, DatasetKey.VLM_LABELS,)

    def _build_prompt(self, data: dict) -> str:
        parts: List[str] = []
        if self.camera_tokens:
            parts.append(self.camera_tokens)
        if self.use_state2str:
            if self.state2str_fn is None:
                raise ValueError("vla_prompt: use_state2str=True requires state2str_fn")
            if data.get(DatasetKey.EGO_STATE_TENSOR) is not None:
                parts.append(self.state2str_fn(data[DatasetKey.EGO_STATE_TENSOR].numpy()))
        parts.append(data.get(DatasetKey.NAV_INSTRUCTION, ""))
        return " ".join(p for p in parts if p)

    def process(self, data: dict) -> dict:
        if data.get(DatasetKey.NAV_INSTRUCTION, "") == "" and not self.camera_tokens:
            return data  # pure world-model sample: no language path
        prompt = self._build_prompt(data)
        if self.tokenizer is None:
            # WAM raw-string path: no HF tokenizer — leave the assembled
            # prompt for model-side text encode.
            data[DatasetKey.PROMPT] = prompt
            return data
        encoded = self.tokenizer(prompt)
        input_ids = torch.as_tensor(encoded[DatasetKey.INPUT_IDS], dtype=torch.long)

        cot_text = data.get(DatasetKey.COT_TEXT)
        if cot_text:
            cot_ids = torch.as_tensor(
                self.tokenizer(" " + cot_text)[DatasetKey.INPUT_IDS], dtype=torch.long
            )
            input_ids = torch.cat([input_ids, cot_ids], dim=0)
            labels = input_ids.clone()
            labels[: len(encoded[DatasetKey.INPUT_IDS])] = _LABEL_IGNORE  # supervise CoT only
        else:
            labels = input_ids.clone()  # supervise the full prompt

        data[DatasetKey.PROMPT] = None  # token path replaces the raw-string path
        data[DatasetKey.INPUT_IDS] = input_ids
        data[DatasetKey.ATTENTION_MASK] = torch.ones_like(input_ids)
        data[DatasetKey.VLM_LABELS] = labels
        return data
