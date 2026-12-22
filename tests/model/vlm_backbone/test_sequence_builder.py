"""Unit tests for SequenceBuilder camera placeholder alignment."""

from __future__ import annotations

import pytest
import torch

from openwam.dataloader.preprocessors.prompt_template_processor import PromptTemplateProcessor
from openwam.model.vlm_backbone.sequence_builder import SequenceBuilder
from openwam.model.vlm_backbone.vision_packer import pack_multiview_frames

CAM_RESOLUTIONS = {
    "cam_front": (128, 256),
    "cam_front_tele": (128, 224),
    "cam_front_left": (96, 128),
    "cam_front_right": (96, 128),
    "cam_rear_left": (64, 96),
    "cam_rear_right": (64, 96),
    "cam_rear": (32, 64),
}


class _MiniTokenizer:
    _SPECIAL = {"<|vision_start|>": 2, "<|vision_end|>": 3, "<|image_pad|>": 4, "<|im_start|>": 5}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._SPECIAL.get(tok, 10)

    def __call__(self, text, return_tensors=None, padding=False, **_):
        seqs = []
        for s in text:
            buf = s
            for tok in self._SPECIAL:
                buf = buf.replace(tok, f" {tok} ")
            seqs.append([self.convert_tokens_to_ids(p) for p in buf.split()])
        max_len = max(len(x) for x in seqs)
        ids = [[0] * (max_len - len(x)) + x for x in seqs]
        mask = [[0] * (max_len - len(x)) + [1] * len(x) for x in seqs]
        return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.tensor(mask, dtype=torch.long)}


class _MiniProcessor:
    image_token = "<|image_pad|>"
    vision_start_token = "<|vision_start|>"
    vision_end_token = "<|vision_end|>"

    def __init__(self):
        self.tokenizer = _MiniTokenizer()
        self.chat_calls = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_):
        self.chat_calls += 1
        parts = []
        for msg in messages:
            for item in msg["content"]:
                if item["type"] == "image":
                    parts.append("<|vision_start|><|image_pad|><|vision_end|>")
                else:
                    parts.append(item["text"])
        return "<|im_start|>user " + " ".join(parts)


def test_templated_prompt_replaces_camera_placeholders_without_double_wrap():
    by_cam = {cam: torch.rand(1, 4, 3, h, w) for cam, (h, w) in CAM_RESOLUTIONS.items()}
    vis = pack_multiview_frames(pixel_values_by_cam=by_cam, patch_size=16, temporal_patch_size=2, merge_size=2)
    proc_tpl = PromptTemplateProcessor(enable_random_shuffle=False, suggestion_drop_rate=1.0)
    prompt = proc_tpl.process({"pixel_values_by_cam": {cam: t[0] for cam, t in by_cam.items()}})["prompt_template"]

    processor = _MiniProcessor()
    builder = SequenceBuilder(processor, image_token_id=4)
    rendered = builder.render_texts([prompt], vis.per_sample_slots)[0]

    assert processor.chat_calls == 0
    assert rendered.count("<|im_start|>system") == 1
    assert "<cam_front>" not in rendered
    assert rendered.count("<|image_pad|>") == 196

    out = builder.build([prompt], vis.per_sample_slots)
    assert int((out["input_ids"] == 4).sum().item()) == 196
    assert out["mm_token_type_ids"].shape == out["input_ids"].shape


def test_raw_prompt_uses_single_chat_template():
    by_cam = {"cam_front": torch.rand(1, 4, 3, 32, 64), "cam_rear": torch.rand(1, 4, 3, 32, 64)}
    vis = pack_multiview_frames(pixel_values_by_cam=by_cam, patch_size=16, temporal_patch_size=2, merge_size=2)
    processor = _MiniProcessor()
    builder = SequenceBuilder(processor, image_token_id=4)
    out = builder.build(["drive straight"], vis.per_sample_slots)
    assert processor.chat_calls == 1
    assert int((out["input_ids"] == 4).sum().item()) == sum(s.merged_tokens for s in vis.per_sample_slots[0])


def test_mismatched_camera_placeholder_order_raises():
    by_cam = {"cam_front": torch.rand(1, 4, 3, 32, 64), "cam_rear": torch.rand(1, 4, 3, 32, 64)}
    vis = pack_multiview_frames(pixel_values_by_cam=by_cam, patch_size=16, temporal_patch_size=2, merge_size=2)
    prompt = "<|im_start|>user <|vision_start|><cam_rear><|vision_end|> <|vision_start|><cam_front><|vision_end|>"
    builder = SequenceBuilder(_MiniProcessor(), image_token_id=4)
    with pytest.raises(ValueError, match="order mismatch"):
        builder.render_texts([prompt], vis.per_sample_slots)
