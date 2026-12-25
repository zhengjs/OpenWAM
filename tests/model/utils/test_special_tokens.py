"""Unit tests for openwam.model.utils.special_tokens and QwenBaseVLMBackbone integration."""

from __future__ import annotations

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoProcessor, PreTrainedTokenizerFast

from openwam.model.utils.special_tokens import VOCAB_SIZE_MULTIPLE, register_special_tokens
from openwam.model.vlm_backbone.qwen3_vl.modeling import Qwen3VLConfig, Qwen3VLForConditionalGeneration
from openwam.model.vlm_backbone.qwen3_vl_backbone import Qwen3VLBackbone
from openwam.utils.constant import CAM_ORDER, VLM_SPECIAL_TOKENS, build_camera_boundary_tokens


def _make_fast_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<|vision_start|>": 3,
        "<|vision_end|>": 4,
        "<|image_pad|>": 5,
        "hello": 6,
        "world": 7,
    }
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|vision_start|>", "<|vision_end|>", "<|image_pad|>"],
    )


def _make_tiny_qwen3_vl(vocab_size: int = 64, *, tie_word_embeddings: bool = True) -> Qwen3VLForConditionalGeneration:
    cfg = Qwen3VLConfig(
        tie_word_embeddings=tie_word_embeddings,
        _attn_implementation="eager",
        text_config={
            "vocab_size": vocab_size,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "_attn_implementation": "eager",
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 64,
            "_attn_implementation": "eager",
        },
    )
    return Qwen3VLForConditionalGeneration(cfg).eval()


def test_constant_vlm_special_tokens_contains_trajectory_and_camera_bounds():
    assert "<|trajectory_start|>" in VLM_SPECIAL_TOKENS
    assert "<|trajectory_end|>" in VLM_SPECIAL_TOKENS
    cam_bounds = build_camera_boundary_tokens(CAM_ORDER)
    assert "<cam_rear_right_start>" in cam_bounds
    assert "<cam_rear_right_end>" in cam_bounds
    assert set(cam_bounds).issubset(set(VLM_SPECIAL_TOKENS))


def test_register_special_tokens_adds_special_resizes_and_is_idempotent():
    tok = _make_fast_tokenizer()
    model = _make_tiny_qwen3_vl(vocab_size=64, tie_word_embeddings=False)
    with torch.no_grad():
        old_mean = model.get_input_embeddings().weight.data.mean(dim=0).clone()

    tokens = ["<|trajectory_start|>", "<|trajectory_end|>", "<cam_front_start>", "<cam_front_end>"]
    spec = register_special_tokens(tok, model, tokens=tokens)

    assert spec.newly_added == tuple(tokens)
    assert spec.base_vocab_size == 8
    assert spec.padded_vocab_size % VOCAB_SIZE_MULTIPLE == 0
    assert spec.padded_vocab_size == 64  # len(tok)=12 fits inside initial 64-aligned table

    # Special=True: preserved when skip_special_tokens=False, stripped when True, preserves existing specials
    assert "<|vision_start|>" in tok.all_special_tokens
    ids = tok.encode("hello <|trajectory_start|> world <|trajectory_end|>", add_special_tokens=False)
    assert ids == [6, spec.token_to_id["<|trajectory_start|>"], 7, spec.token_to_id["<|trajectory_end|>"]]
    assert tok.decode(ids, skip_special_tokens=True) == "hello world"
    assert tok.decode(ids, skip_special_tokens=False) == "hello <|trajectory_start|> world <|trajectory_end|>"

    # Now force an actual resize past 64 by registering 60 more tokens
    extra = [f"<|extra_{i}|>" for i in range(60)]
    spec2 = register_special_tokens(tok, model, tokens=tokens + extra)
    assert spec2.newly_added == tuple(extra)
    assert spec2.padded_vocab_size == 128
    assert model.get_input_embeddings().weight.shape[0] == 128
    assert model.config.text_config.vocab_size == 128
    torch.testing.assert_close(model.get_input_embeddings().weight.data[64], old_mean)
    assert torch.all(model.get_output_embeddings().weight.data[64:] == 0)

    # Idempotent re-registration adds nothing and leaves embeddings untouched
    spec3 = register_special_tokens(tok, model, tokens=tokens + extra)
    assert spec3.newly_added == ()
    assert spec3.token_to_id == spec2.token_to_id


def test_register_special_tokens_as_non_special_and_rejects_empty():
    tok = _make_fast_tokenizer()
    spec = register_special_tokens(tok, tokens=["<|trajectory_start|>", "<|trajectory_start|>"], as_special=False)
    assert spec.newly_added == ("<|trajectory_start|>",)
    assert "<|trajectory_start|>" not in tok.all_special_tokens
    ids = tok.encode("hello <|trajectory_start|> world", add_special_tokens=False)
    assert tok.decode(ids, skip_special_tokens=True) == "hello <|trajectory_start|> world"

    with pytest.raises(ValueError, match="non-empty string"):
        register_special_tokens(tok, tokens=[""])


def test_qwen_backbone_register_special_tokens_and_saves_deploy_assets(tmp_path, monkeypatch):
    ckpt_dir = tmp_path / "tiny_qwen"
    tok = _make_fast_tokenizer()
    cfg = _make_tiny_qwen3_vl(vocab_size=64).config
    cfg.save_pretrained(ckpt_dir)

    class _StubProcessor:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer
            self.saved_to = None

        def save_pretrained(self, dest: str) -> None:
            self.saved_to = dest

    stub_proc = _StubProcessor(tok)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", staticmethod(lambda *a, **kw: stub_proc))

    bb = Qwen3VLBackbone(
        checkpoint_path=str(ckpt_dir),
        dtype=torch.float32,
        load_pretrained=False,
        attn_implementation="eager",
    )
    assert bb.special_token_spec is None
    assert bb._vocab_extended is False

    spec = bb.register_special_tokens(VLM_SPECIAL_TOKENS)
    assert spec is not None and bb.special_token_spec is spec
    assert bb._vocab_extended is True
    for tok_str in VLM_SPECIAL_TOKENS:
        assert tok_str in tok.get_vocab()
        assert tok_str in tok.all_special_tokens

    # Idempotent re-registration must preserve _vocab_extended = True
    bb.register_special_tokens(VLM_SPECIAL_TOKENS)
    assert bb._vocab_extended is True

    deploy_dir = tmp_path / "deploy"
    bb.save_deploy_assets(str(deploy_dir), cfg=None)
    assert stub_proc.saved_to == str(deploy_dir / "vlm_backbone")
    assert (deploy_dir / "vlm_backbone" / "config.json").is_file()
