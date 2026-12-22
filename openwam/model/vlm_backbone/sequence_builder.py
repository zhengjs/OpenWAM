"""Sequence builder aligning per-camera vision placeholders with packed vision slots.

Supports two prompt formats without double-wrapping chat templates:
1. Pre-templated prompts (already containing ``<|im_start|>``): each camera
   placeholder ``<{cam_name}>`` is replaced in-place with exactly
   ``<|image_pad|> * merged_tokens`` while preserving existing boundary tokens.
2. Raw instruction prompts: renders a single chat template with one image block
   per slot, then expands each block to exact token counts.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

import torch
from torch import Tensor

from openwam.model.vlm_backbone.vision_types import VisionSlotMeta

__all__ = ["SequenceBuilder"]

_CAM_PLACEHOLDER_RE = re.compile(r"<(cam_[a-zA-Z0-9_]+(?<!_start)(?<!_end))>")


class SequenceBuilder:
    """Build tokenized ``input_ids`` / ``attention_mask`` / ``mm_token_type_ids`` aligned with slots."""

    def __init__(
        self,
        processor,
        *,
        prompt_style: str = "chat_messages",
        add_generation_prompt: bool = True,
        max_length: Optional[int] = None,
        image_token_id: Optional[int] = None,
    ):
        self.processor = processor
        self.prompt_style = prompt_style
        self.add_generation_prompt = add_generation_prompt
        self.max_length = max_length
        self.image_token = getattr(processor, "image_token", "<|image_pad|>")
        self.vision_start = getattr(processor, "vision_start_token", "<|vision_start|>")
        self.vision_end = getattr(processor, "vision_end_token", "<|vision_end|>")
        self._single_placeholder = f"{self.vision_start}{self.image_token}{self.vision_end}"
        self._image_token_id = image_token_id

    @property
    def image_token_id(self) -> Optional[int]:
        if self._image_token_id is not None:
            return int(self._image_token_id)
        tok = getattr(self.processor, "tokenizer", None)
        if tok is None or not hasattr(tok, "convert_tokens_to_ids"):
            return None
        tid = tok.convert_tokens_to_ids(self.image_token)
        return int(tid) if isinstance(tid, int) and tid >= 0 else None

    def _expand_templated_prompt(self, prompt: str, slots: Sequence[VisionSlotMeta]) -> str:
        if not slots:
            return prompt

        by_cam: Dict[str, List[VisionSlotMeta]] = {}
        for slot in slots:
            by_cam.setdefault(slot.cam_name, []).append(slot)

        found_cams = _CAM_PLACEHOLDER_RE.findall(prompt)
        if found_cams:
            expected_order = list(by_cam.keys())
            if found_cams != expected_order:
                raise ValueError(
                    f"Camera placeholder order mismatch: prompt has {found_cams}, "
                    f"packed slots have {expected_order}"
                )
            text = prompt
            for cam_name, cam_slots in by_cam.items():
                marker = f"<{cam_name}>"
                if text.count(marker) != 1:
                    raise ValueError(
                        f"Expected exactly 1 occurrence of {marker!r} in prompt, got {text.count(marker)}"
                    )
                wrapped_marker = f"{self.vision_start}{marker}{self.vision_end}"
                n_tokens = sum(int(s.merged_tokens) for s in cam_slots)
                pad_seq = self.image_token * n_tokens
                if wrapped_marker in text:
                    text = text.replace(wrapped_marker, f"{self.vision_start}{pad_seq}{self.vision_end}", 1)
                else:
                    text = text.replace(marker, f"{self.vision_start}{pad_seq}{self.vision_end}", 1)
            return text

        return self._expand_generic_placeholders(prompt, slots)

    def _expand_generic_placeholders(self, prompt: str, slots: Sequence[VisionSlotMeta]) -> str:
        blocks = [f"{self.vision_start}{self.image_token * int(s.merged_tokens)}{self.vision_end}" for s in slots]
        if not blocks:
            return prompt
        if prompt.count(self._single_placeholder) == len(blocks):
            parts = prompt.split(self._single_placeholder)
            out = [parts[0]]
            for block, tail in zip(blocks, parts[1:]):
                out.append(block)
                out.append(tail)
            return "".join(out)
        raise ValueError(
            f"Cannot align {len(blocks)} vision slots with prompt placeholders "
            f"(found {prompt.count(self._single_placeholder)} generic placeholders)"
        )

    def render_texts(
        self,
        prompts: Sequence[str],
        per_sample_slots: Sequence[Sequence[VisionSlotMeta]],
    ) -> List[str]:
        if len(prompts) != len(per_sample_slots):
            raise ValueError(f"prompts length ({len(prompts)}) != per_sample_slots length ({len(per_sample_slots)})")
        rendered: List[str] = []
        for prompt, slots in zip(prompts, per_sample_slots):
            if "<|im_start|>" in prompt:
                rendered.append(self._expand_templated_prompt(prompt, slots))
                continue
            if self.prompt_style == "processor_text":
                messages = [
                    {
                        "role": "user",
                        "content": [{"type": "image"} for _ in slots] + [{"type": "text", "text": prompt}],
                    }
                ]
                base_text = self.processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            else:
                content = [{"type": "image"} for _ in slots]
                content.append({"type": "text", "text": prompt})
                base_text = self.processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=self.add_generation_prompt,
                )
            rendered.append(self._expand_generic_placeholders(base_text, slots))
        return rendered

    def build(
        self,
        prompts: Sequence[str],
        per_sample_slots: Sequence[Sequence[VisionSlotMeta]],
    ) -> Dict[str, Tensor]:
        texts = self.render_texts(prompts, per_sample_slots)
        tok_kwargs = {"text": texts, "return_tensors": "pt", "padding": True}
        if self.max_length is not None:
            tok_kwargs.update(truncation=True, max_length=self.max_length)
        tok_out = self.processor.tokenizer(**tok_kwargs)
        input_ids = tok_out["input_ids"]
        attention_mask = tok_out["attention_mask"]

        out: Dict[str, Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        img_tok_id = self.image_token_id
        if img_tok_id is not None and any(len(s) > 0 for s in per_sample_slots):
            expected_counts = [sum(int(s.merged_tokens) for s in slots) for slots in per_sample_slots]
            actual_counts = (input_ids == img_tok_id).sum(dim=1).tolist()
            if actual_counts != expected_counts:
                raise ValueError(
                    f"Image placeholder count mismatch after tokenization: "
                    f"actual={actual_counts}, expected={expected_counts}"
                )
            out["mm_token_type_ids"] = (input_ids == img_tok_id).to(torch.int32)
        return out
