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
from openwam.utils.constant import QUERY_TOKEN
from openwam.utils.logger import get_logger

logger = get_logger(__name__)

__all__ = [
    "MultimodalState",
    "LLMDecoderOutput",
    "QwenMultimodalView",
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


class QwenMultimodalView:
    """Read-only adapter exposing uniform visual / LLM / RoPE handles across Qwen2.5, Qwen3-VL, and Qwen3.5.

    Layout mapping:
    - Qwen3-VL (native / HF) & Qwen3.5: ``vlm_model.model.visual`` and ``vlm_model.model.language_model``
    - Qwen2.5-VL (native): ``vlm_model.visual`` and ``vlm_model.model``
    """

    def __init__(self, vlm_backbone: nn.Module):
        self._backbone = vlm_backbone
        self._query_token_id: Optional[int] = None  # lazily resolved, cached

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
    def query_token_id(self) -> int:
        """Placeholder id that ``input_ids`` uses for appended query slots.

        Resolved once and cached; see :meth:`_resolve_query_token_id`.
        """
        if self._query_token_id is None:
            self._query_token_id = self._resolve_query_token_id()
        return self._query_token_id

    def _vision_special_ids(self) -> set:
        """Config-declared ids that id-based consumers route as visual positions."""
        cfg = getattr(self.vlm_model, "config", None)
        ids = set()
        for attr in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
            tid = getattr(cfg, attr, None)
            if tid is not None:
                ids.add(int(tid))
        return ids

    def _resolve_query_token_id(self) -> int:
        """Pick the ``input_ids`` placeholder id for appended query slots.

        Query slots are VALID tokens (``attention_mask=1``); their embeddings
        bypass ``input_ids`` via ``inputs_embeds``, so the id only feeds
        id-based utilities (mRoPE index, mm-type derivation). Prefer the
        registered ``<|query|>`` special token; fall back to ``pad_token_id``
        (a semantic mismatch — pads mean invalid filler — hence the warning).
        The chosen id must never equal a vision special id, which id-based
        consumers (Qwen ``get_rope_index``, ``derive_mm_token_type_ids``)
        interpret as visual positions.
        """
        vision_ids = self._vision_special_ids()
        tok = getattr(self.processor, "tokenizer", None)
        convert = getattr(tok, "convert_tokens_to_ids", None)
        qid: Optional[int] = None
        if callable(convert):
            try:
                cand = convert(QUERY_TOKEN)
            except Exception:
                cand = None
            unk = getattr(tok, "unk_token_id", None)    # unknown token id
            if isinstance(cand, int) and cand >= 0 and cand != unk:
                qid = int(cand)
        if qid is not None and qid in vision_ids:
            logger.warning(
                "%s id %d collides with vision special ids %s; falling back to pad_token_id.",
                QUERY_TOKEN,
                qid,
                sorted(vision_ids),
            )
            qid = None
        if qid is not None:
            return qid
        pad = self.pad_token_id
        if pad in vision_ids:
            raise ValueError(
                f"pad_token_id {pad} collides with vision special ids {sorted(vision_ids)}; "
                f"no safe placeholder id for query slots — register '{QUERY_TOKEN}'."
            )
        logger.warning(
            "Query slots fall back to pad_token_id (%d) as the input_ids placeholder; register "
            "'%s' (VLM_SPECIAL_TOKENS) for a semantic id. Query slots are valid tokens "
            "(attention_mask=1), unlike real padding.",
            pad,
            QUERY_TOKEN,
        )
        return pad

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

    def _vision_special_tokens(self) -> Tuple[str, str, str]:
        proc = self.processor
        return (
            getattr(proc, "image_token", "<|image_pad|>"),
            getattr(proc, "vision_start_token", "<|vision_start|>"),
            getattr(proc, "vision_end_token", "<|vision_end|>"),
        )

    def _expand_generic_placeholders(self, prompt: str, slots: Sequence[VisionSlotMeta]) -> str:
        image_token, vision_start, vision_end = self._vision_special_tokens()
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

    def _expand_vision_placeholders(self, prompt: str, slots: Sequence[VisionSlotMeta]) -> str:
        """Expand per-camera or generic placeholders in a pre-templated prompt."""
        if not slots:
            return prompt

        image_token, vision_start, vision_end = self._vision_special_tokens()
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

        return self._expand_generic_placeholders(prompt, slots)

    def _render_prompt_texts(
        self,
        prompts: Sequence[str],
        per_sample_slots: Sequence[Sequence[VisionSlotMeta]],
    ) -> List[str]:
        """Render raw or pre-templated prompts aligned with packed vision slots."""
        if len(prompts) != len(per_sample_slots):
            raise ValueError(
                f"prompts length ({len(prompts)}) != per_sample_slots length ({len(per_sample_slots)})"
            )
        processor = self.processor
        prompt_style = getattr(self._backbone, "_prompt_style", "chat_messages")
        add_generation_prompt = getattr(self._backbone, "_add_generation_prompt", True)
        rendered: List[str] = []
        for prompt, slots in zip(prompts, per_sample_slots):
            if "<|im_start|>" in prompt:
                rendered.append(self._expand_vision_placeholders(prompt, slots))
                continue
            content = [{"type": "image"} for _ in slots] + [{"type": "text", "text": prompt}]
            base_text = processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=(False if prompt_style == "processor_text" else add_generation_prompt),
            )
            rendered.append(self._expand_generic_placeholders(base_text, slots))
        return rendered

    def tokenize_text_inputs(
        self,
        prompts: Sequence[str],
        per_sample_slots: Sequence[Sequence[VisionSlotMeta]],
    ) -> Dict[str, Tensor]:
        """Render and tokenize prompts into ``input_ids`` / ``attention_mask`` / ``mm_token_type_ids``."""
        processor = self.processor
        if processor is None:
            raise RuntimeError(
                f"{type(self._backbone).__name__} requires a loaded AutoProcessor when input_ids are absent."
            )
        texts = self._render_prompt_texts(prompts, per_sample_slots)
        max_length = getattr(self._backbone, "_max_length", None)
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
        img_tok_id = self.image_token_id
        if img_tok_id is None:
            tok = getattr(processor, "tokenizer", None)
            image_token, _, _ = self._vision_special_tokens()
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

        device = self.device
        return {k: v.to(device=device) for k, v in out.items()}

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
