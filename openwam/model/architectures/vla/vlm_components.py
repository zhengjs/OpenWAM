"""Lightweight read-only view over Qwen-VL components + text placeholder helpers.

``QwenMultimodalView`` is intentionally a plain Python object (NOT an ``nn.Module``)
so wrapping ``vlm_backbone.vlm_model``'s visual tower and LLM decoder never
registers duplicate keys in ``state_dict()`` or ``named_parameters()`` (design 1A).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from openwam.model.vlm_backbone.vision_encoders import QwenStandardVisionEncoder
from openwam.model.vlm_backbone.vision_types import VisionSlotMeta

__all__ = [
    "MultimodalState",
    "LLMDecoderOutput",
    "QwenMultimodalView",
    "expand_vision_placeholders",
    "render_prompt_texts",
    "tokenize_text_inputs",
]

_CAM_PLACEHOLDER_RE = re.compile(r"<(cam_[a-zA-Z0-9_]+(?<!_start)(?<!_end))>")


@dataclass
class MultimodalState:
    """Merged multimodal sequence handed to the query hook and LLM decoder."""

    inputs_embeds: Tensor
    input_ids: Tensor
    orig_input_ids: Tensor
    attention_mask: Optional[Tensor] = None
    mm_token_type_ids: Optional[Tensor] = None
    image_grid_thw: Optional[Tensor] = None
    video_grid_thw: Optional[Tensor] = None
    visual_pos_masks: Optional[Tensor] = None
    deepstack_embeds: Optional[List[Tensor]] = None


@dataclass
class LLMDecoderOutput:
    """Standardized output of ``BaseVLAArchitecture._run_llm_decoder``."""

    last_hidden_state: Tensor
    selected_hidden: Union[Tensor, List[Tensor]]
    attention_mask: Optional[Tensor] = None


def _expand_generic_placeholders(
    prompt: str,
    slots: Sequence[VisionSlotMeta],
    *,
    image_token: str = "<|image_pad|>",
    vision_start: str = "<|vision_start|>",
    vision_end: str = "<|vision_end|>",
) -> str:
    blocks = [f"{vision_start}{image_token * int(s.merged_tokens)}{vision_end}" for s in slots]
    if not blocks:
        return prompt
    single = f"{vision_start}{image_token}{vision_end}"
    if prompt.count(single) == len(blocks):
        parts = prompt.split(single)
        out = [parts[0]]
        for block, tail in zip(blocks, parts[1:]):
            out.append(block)
            out.append(tail)
        return "".join(out)
    raise ValueError(
        f"Cannot align {len(blocks)} vision slots with prompt placeholders "
        f"(found {prompt.count(single)} generic placeholders)"
    )


def expand_vision_placeholders(
    prompt: str,
    slots: Sequence[VisionSlotMeta],
    *,
    image_token: str = "<|image_pad|>",
    vision_start: str = "<|vision_start|>",
    vision_end: str = "<|vision_end|>",
) -> str:
    """Expand per-camera or generic placeholders in a pre-templated prompt."""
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
            wrapped_marker = f"{vision_start}{marker}{vision_end}"
            n_tokens = sum(int(s.merged_tokens) for s in cam_slots)
            pad_seq = image_token * n_tokens
            if wrapped_marker in text:
                text = text.replace(wrapped_marker, f"{vision_start}{pad_seq}{vision_end}", 1)
            else:
                text = text.replace(marker, f"{vision_start}{pad_seq}{vision_end}", 1)
        return text

    return _expand_generic_placeholders(
        prompt,
        slots,
        image_token=image_token,
        vision_start=vision_start,
        vision_end=vision_end,
    )


def render_prompt_texts(
    prompts: Sequence[str],
    per_sample_slots: Sequence[Sequence[VisionSlotMeta]],
    processor,
    *,
    prompt_style: str = "chat_messages",
    add_generation_prompt: bool = True,
) -> List[str]:
    """Render raw or pre-templated prompts aligned with packed vision slots."""
    if len(prompts) != len(per_sample_slots):
        raise ValueError(
            f"prompts length ({len(prompts)}) != per_sample_slots length ({len(per_sample_slots)})"
        )
    image_token = getattr(processor, "image_token", "<|image_pad|>")
    vision_start = getattr(processor, "vision_start_token", "<|vision_start|>")
    vision_end = getattr(processor, "vision_end_token", "<|vision_end|>")
    rendered: List[str] = []
    for prompt, slots in zip(prompts, per_sample_slots):
        if "<|im_start|>" in prompt:
            rendered.append(
                expand_vision_placeholders(
                    prompt,
                    slots,
                    image_token=image_token,
                    vision_start=vision_start,
                    vision_end=vision_end,
                )
            )
            continue
        content = [{"type": "image"} for _ in slots] + [{"type": "text", "text": prompt}]
        base_text = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=(False if prompt_style == "processor_text" else add_generation_prompt),
        )
        rendered.append(
            _expand_generic_placeholders(
                base_text,
                slots,
                image_token=image_token,
                vision_start=vision_start,
                vision_end=vision_end,
            )
        )
    return rendered


def tokenize_text_inputs(
    prompts: Sequence[str],
    per_sample_slots: Sequence[Sequence[VisionSlotMeta]],
    processor,
    *,
    prompt_style: str = "chat_messages",
    add_generation_prompt: bool = True,
    max_length: Optional[int] = None,
    image_token_id: Optional[int] = None,
) -> Dict[str, Tensor]:
    """Render and tokenize prompts into ``input_ids`` / ``attention_mask`` / ``mm_token_type_ids``."""
    texts = render_prompt_texts(
        prompts,
        per_sample_slots,
        processor,
        prompt_style=prompt_style,
        add_generation_prompt=add_generation_prompt,
    )
    tok_kwargs = {"text": texts, "return_tensors": "pt", "padding": True}
    if max_length is not None:
        tok_kwargs.update(truncation=True, max_length=max_length)
    tok_out = processor.tokenizer(**tok_kwargs)
    input_ids = tok_out["input_ids"]
    attention_mask = tok_out["attention_mask"]

    out: Dict[str, Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    img_tok_id = image_token_id
    if img_tok_id is None:
        tok = getattr(processor, "tokenizer", None)
        image_token = getattr(processor, "image_token", "<|image_pad|>")
        if tok is not None and hasattr(tok, "convert_tokens_to_ids"):
            tid = tok.convert_tokens_to_ids(image_token)
            img_tok_id = int(tid) if isinstance(tid, int) and tid >= 0 else None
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


class QwenMultimodalView:
    """Read-only adapter exposing uniform visual / LLM / RoPE handles across Qwen2.5, Qwen3-VL, and Qwen3.5.

    Layout mapping:
    - Qwen3-VL (native / HF) & Qwen3.5: ``vlm_model.model.visual`` and ``vlm_model.model.language_model``
    - Qwen2.5-VL (native): ``vlm_model.visual`` and ``vlm_model.model``
    """

    def __init__(self, vlm_backbone: nn.Module):
        self._backbone = vlm_backbone

    @property
    def vlm_model(self) -> nn.Module:
        return self._backbone.vlm_model

    @property
    def processor(self):
        return getattr(self._backbone, "processor", None)

    @property
    def vision_tower(self) -> Optional[nn.Module]:
        model = self.vlm_model
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, "visual"):
            return inner.visual
        return getattr(model, "visual", None)

    @property
    def language_model(self) -> nn.Module:
        model = self.vlm_model
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, "language_model"):
            return inner.language_model
        if inner is not None:
            return inner
        raise AttributeError(f"{type(model).__name__} exposes neither `.model.language_model` nor `.model`.")

    @property
    def embed_tokens(self) -> nn.Module:
        return self.vlm_model.get_input_embeddings()

    @property
    def lm_head(self) -> Optional[nn.Module]:
        return getattr(self.vlm_model, "lm_head", None)

    @property
    def image_token_id(self) -> Optional[int]:
        cfg = getattr(self.vlm_model, "config", None)
        tid = getattr(cfg, "image_token_id", None)
        return int(tid) if tid is not None else None

    @property
    def pad_token_id(self) -> int:
        tok = getattr(self.processor, "tokenizer", None)
        pad_id = getattr(tok, "pad_token_id", None)
        if pad_id is not None:
            return int(pad_id)
        cfg_pad = getattr(getattr(self.vlm_model, "config", None), "pad_token_id", None)
        if cfg_pad is not None:
            return int(cfg_pad)
        raise ValueError(f"{type(self._backbone).__name__}: cannot determine pad_token_id.")

    @property
    def device(self) -> torch.device:
        if hasattr(self._backbone, "device"):
            return self._backbone.device
        try:
            return next(self.vlm_model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @property
    def dtype(self) -> torch.dtype:
        if hasattr(self._backbone, "dtype"):
            return self._backbone.dtype
        try:
            return next(self.vlm_model.parameters()).dtype
        except StopIteration:
            return torch.float32

    def build_vision_encoder(self) -> Optional[QwenStandardVisionEncoder]:
        """Wrap the visual tower without registering a duplicate ``nn.Module`` child.

        Returns ``None`` when the underlying VLM exposes no visual tower.
        """
        tower = self.vision_tower
        if tower is None:
            return None
        ip = getattr(self.processor, "image_processor", None)
        image_mean = tuple(getattr(ip, "image_mean", (0.5, 0.5, 0.5)))
        image_std = tuple(getattr(ip, "image_std", (0.5, 0.5, 0.5)))
        return QwenStandardVisionEncoder(tower, image_mean=image_mean, image_std=image_std)

    def compute_position_ids(self, mm_state: MultimodalState) -> Optional[Tensor]:
        """Compute 3D M-RoPE ``position_ids`` (``[3, B, L]``) via the model's native API.

        Checks ``inner.compute_3d_position_ids`` (Qwen3.5 / HF Qwen3-VL), then
        ``inner.get_rope_index`` (native Qwen3-VL), then ``model.get_rope_index``
        (Qwen2.5-VL). Returns ``None`` if none is exposed.
        """
        model = self.vlm_model
        inner = getattr(model, "model", None)

        if inner is not None and hasattr(inner, "compute_3d_position_ids"):
            return inner.compute_3d_position_ids(
                input_ids=mm_state.input_ids,
                image_grid_thw=mm_state.image_grid_thw,
                video_grid_thw=mm_state.video_grid_thw,
                inputs_embeds=mm_state.inputs_embeds,
                attention_mask=mm_state.attention_mask,
                mm_token_type_ids=mm_state.mm_token_type_ids,
            )
        if inner is not None and hasattr(inner, "get_rope_index"):
            pos_ids, _ = inner.get_rope_index(
                input_ids=mm_state.input_ids,
                image_grid_thw=mm_state.image_grid_thw,
                video_grid_thw=mm_state.video_grid_thw,
                attention_mask=mm_state.attention_mask,
                mm_token_type_ids=mm_state.mm_token_type_ids,
            )
            return pos_ids
        if hasattr(model, "get_rope_index"):
            pos_ids, _ = model.get_rope_index(
                input_ids=mm_state.input_ids,
                image_grid_thw=mm_state.image_grid_thw,
                video_grid_thw=mm_state.video_grid_thw,
                second_per_grid_ts=None,
                attention_mask=mm_state.attention_mask,
            )
            return pos_ids
        return None
