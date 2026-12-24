"""Parity and reuse checks for the native Qwen3-VL package."""

from __future__ import annotations

import torch
from transformers import Qwen3VLConfig as HFQwen3VLConfig
from transformers import Qwen3VLForConditionalGeneration as HFQwen3VLForConditionalGeneration

from openwam.model.vlm_backbone.ops.qwen35_index import qwen35_get_rope_index
from openwam.model.vlm_backbone.qwen2_5.modeling import (
    Qwen2_5_VLAttention,
    Qwen2_5_VLDecoderLayer,
    Qwen2MLP,
    Qwen2RMSNorm,
)
from openwam.model.vlm_backbone.qwen3_5.modeling import (
    Qwen3_5VisionModel,
    Qwen3_5VisionPatchMerger,
)
from openwam.model.vlm_backbone.qwen3_vl.modeling import Qwen3VLForConditionalGeneration
from openwam.model.vlm_backbone.vision_encoders import MultiViewPackingMixin

pack_multiview_frames = MultiViewPackingMixin.pack_multiview_frames


def _make_tiny_config() -> HFQwen3VLConfig:
    return HFQwen3VLConfig(
        image_token_id=4,
        video_token_id=5,
        vision_start_token_id=2,
        vision_end_token_id=3,
        tie_word_embeddings=False,
        _attn_implementation="eager",
        text_config={
            "vocab_size": 256,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rope_parameters": {
                "mrope_section": [4, 6, 6],
                "mrope_interleaved": True,
                "rope_theta": 10000.0,
            },
            "_attn_implementation": "eager",
        },
        vision_config={
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 128,
            "num_position_embeddings": 256,
            "deepstack_visual_indexes": [0, 1],
            "_attn_implementation": "eager",
        },
    )


def test_qwen3_vl_reuses_qwen2_5_and_qwen3_5_modules():
    cfg = _make_tiny_config()
    model = Qwen3VLForConditionalGeneration(cfg)
    assert isinstance(model.model.visual, Qwen3_5VisionModel)
    assert isinstance(model.model.visual.merger, Qwen3_5VisionPatchMerger)
    assert isinstance(model.model.visual.deepstack_merger_list[0], Qwen3_5VisionPatchMerger)
    layer0 = model.model.language_model.layers[0]
    assert isinstance(layer0, Qwen2_5_VLDecoderLayer)
    assert isinstance(layer0.self_attn, Qwen2_5_VLAttention)
    assert isinstance(layer0.mlp, Qwen2MLP)
    assert isinstance(layer0.input_layernorm, Qwen2RMSNorm)
    assert isinstance(layer0.self_attn.q_norm, Qwen2RMSNorm)
    assert isinstance(model.model.language_model.norm, Qwen2RMSNorm)


def test_qwen35_rope_index_increments_temporal_axis_for_multiframe():
    input_ids = torch.tensor([[10, 2, 4, 4, 4, 4, 3, 11]], dtype=torch.long)
    image_grid_thw = torch.tensor([[2, 2, 4]], dtype=torch.long)
    mm_token_type_ids = (input_ids == 4).to(torch.int32)
    pos_3d, deltas = qwen35_get_rope_index(
        input_ids=input_ids,
        mm_token_type_ids=mm_token_type_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=None,
        attention_mask=None,
        spatial_merge_size=2,
    )
    # Row 0 is temporal axis T: vision tokens occupy positions 2..5 (2 slices x 2 tokens).
    assert pos_3d[0, 0, 2:6].tolist() == [2, 2, 3, 3]
    # Following text resumes after max(T, H, W) = 2 -> 2 + 2 = 4.
    assert pos_3d[0, 0, 6].item() == 4
    assert pos_3d[0, 0, 7].item() == 5
    assert deltas.shape == (1, 1)


def test_qwen3_vl_native_strict_load_and_forward_backward_parity():
    torch.manual_seed(0)
    cfg = _make_tiny_config()
    hf_model = HFQwen3VLForConditionalGeneration(cfg).to(dtype=torch.float32).eval()
    native_model = Qwen3VLForConditionalGeneration(cfg).to(dtype=torch.float32).eval()

    incompatible = native_model.load_state_dict(hf_model.state_dict(), strict=True)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []

    # Two heterogeneous cameras with T=4 -> grid_t=2.
    # cam_front: [2, 2, 4] -> 4 tokens; cam_rear: [2, 4, 4] -> 8 tokens; total = 12.
    vis = pack_multiview_frames(
        pixel_values_by_cam={
            "cam_front": torch.rand(1, 4, 3, 32, 64),
            "cam_rear": torch.rand(1, 4, 3, 64, 64),
        },
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
    )
    input_ids = torch.tensor(
        [[10, 2, 4, 4, 4, 4, 3, 11, 2, 4, 4, 4, 4, 4, 4, 4, 4, 3, 12]],
        dtype=torch.long,
    )
    attn_mask = torch.ones_like(input_ids)
    mm_types = (input_ids == 4).to(torch.int32)

    hf_out = hf_model(
        input_ids=input_ids,
        attention_mask=attn_mask,
        pixel_values=vis.pixel_values,
        image_grid_thw=vis.grid_thw,
        mm_token_type_ids=mm_types,
        use_cache=False,
    )
    native_out = native_model(
        input_ids=input_ids,
        attention_mask=attn_mask,
        pixel_values=vis.pixel_values,
        image_grid_thw=vis.grid_thw,
        mm_token_type_ids=mm_types,
        use_cache=False,
    )
    max_diff = (hf_out.logits - native_out.logits).abs().max().item()
    assert max_diff < 1e-4, f"logits max_diff too large: {max_diff}"

    # Verify backward gradient parity on embed_tokens and vision patch_embed.
    hf_model.zero_grad()
    native_model.zero_grad()
    hf_out.logits.sum().backward()
    native_out.logits.sum().backward()

    grad_diff_embed = (
        hf_model.model.language_model.embed_tokens.weight.grad
        - native_model.model.language_model.embed_tokens.weight.grad
    ).abs().max().item()
    grad_diff_vis = (
        hf_model.model.visual.patch_embed.proj.weight.grad
        - native_model.model.visual.patch_embed.proj.weight.grad
    ).abs().max().item()
    assert grad_diff_embed < 1e-3, f"embed grad diff too large: {grad_diff_embed}"
    assert grad_diff_vis < 1e-3, f"vision grad diff too large: {grad_diff_vis}"


def test_qwen3_vl_native_left_padding_has_no_nan_grads():
    torch.manual_seed(1)
    cfg = _make_tiny_config()
    model = Qwen3VLForConditionalGeneration(cfg).to(dtype=torch.float32)

    # Left-padded batch of 2 sequences: sample 0 has 3 leading pad tokens.
    vis = pack_multiview_frames(
        pixel_values_by_cam={"cam_front": torch.rand(2, 4, 3, 32, 32)},
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
    )
    input_ids = torch.tensor(
        [
            [0, 0, 0, 10, 2, 4, 4, 3, 11],
            [10, 11, 12, 13, 2, 4, 4, 3, 14],
        ],
        dtype=torch.long,
    )
    attn_mask = torch.tensor(
        [
            [0, 0, 0, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    out = model(
        input_ids=input_ids,
        attention_mask=attn_mask,
        pixel_values=vis.pixel_values,
        image_grid_thw=vis.grid_thw,
        use_cache=False,
    )
    assert torch.isfinite(out.logits).all()
    loss = out.logits[attn_mask.bool()].sum()
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN/Inf grad in {name}"


def test_registry_exposes_all_qwen_backbones():
    from openwam.model.vlm_backbone import registry
    from openwam.model.vlm_backbone.qwen2_5_vl_backbone import Qwen2_5VLBackbone
    from openwam.model.vlm_backbone.qwen3_5_backbone import Qwen3_5Backbone
    from openwam.model.vlm_backbone.qwen3_vl_backbone import Qwen3VLBackbone
    from openwam.model.vlm_backbone.qwen_vl_base_backbone import QwenBaseVLMBackbone

    for name in ("qwen3_vl_2b", "qwen3_vl_vla", "qwen2_5_vl_vla", "qwen3_5_vla"):
        assert name in registry._VLM_BACKBONE_REGISTRY

    for cls in (Qwen2_5VLBackbone, Qwen3_5Backbone, Qwen3VLBackbone):
        assert issubclass(cls, QwenBaseVLMBackbone)
    assert not issubclass(Qwen2_5VLBackbone, Qwen3VLBackbone)
    assert not issubclass(Qwen3_5Backbone, Qwen3VLBackbone)

