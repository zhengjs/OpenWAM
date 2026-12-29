"""Smoke tests for self-contained Qwen2.5-VL and Qwen3.5 backbones."""

from __future__ import annotations

import torch

from openwam.model.vlm_backbone.qwen2_5 import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from openwam.model.vlm_backbone.qwen3_5 import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from openwam.model.vlm_backbone.vision_encoders import QwenStandardVisionEncoder


def test_qwen2_5_tiny_multiview_forward_and_backward():
    cfg = Qwen2_5_VLConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        image_token_id=4,
        video_token_id=5,
        vision_start_token_id=2,
        vision_end_token_id=3,
        rope_scaling={"type": "mrope", "mrope_section": [4, 6, 6]},
        vision_config={
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "window_size": 56,
            "out_hidden_size": 128,
            "fullatt_block_indexes": [1],
            "_attn_implementation": "eager",
        },
        _attn_implementation="eager",
    )
    model = Qwen2_5_VLForConditionalGeneration(cfg).to(dtype=torch.float32)
    vis = QwenStandardVisionEncoder(model.visual).pack_multiview_frames(
        pixel_values_by_cam={
            "cam_front": torch.rand(1, 4, 3, 28, 56),
            "cam_rear": torch.rand(1, 4, 3, 28, 28),
        },
    )
    # cam_front: [2,2,4] -> 4 tokens; cam_rear: [2,2,2] -> 2 tokens; total = 6
    input_ids = torch.tensor([[10, 2, 4, 4, 4, 4, 3, 11, 2, 4, 4, 3, 12]], dtype=torch.long)
    out = model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        pixel_values=vis.pixel_values,
        image_grid_thw=vis.grid_thw,
    )
    assert out.logits.shape == (1, input_ids.shape[1], 256)
    out.logits.sum().backward()


def test_qwen3_5_tiny_multiview_forward_and_backward():
    cfg = Qwen3_5Config(
        image_token_id=4,
        video_token_id=5,
        vision_start_token_id=2,
        vision_end_token_id=3,
        _attn_implementation="eager",
        vla_config={"dim_inputs": (128, 128)},
        text_config={
            "vocab_size": 256,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 4,
            "layer_types": ["linear_attention", "full_attention"],
            "rope_parameters": {"mrope_section": [4, 6, 6], "rope_theta": 10000.0},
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
            "_attn_implementation": "eager",
        },
    )
    model = Qwen3_5ForConditionalGeneration(cfg).to(dtype=torch.float32)
    vis = QwenStandardVisionEncoder(model.model.visual).pack_multiview_frames(
        pixel_values_by_cam={
            "cam_front": torch.rand(1, 4, 3, 32, 64),
            "cam_rear": torch.rand(1, 4, 3, 32, 32),
        },
    )
    input_ids = torch.tensor([[10, 2, 4, 4, 4, 4, 3, 11, 2, 4, 4, 3, 12]], dtype=torch.long)
    mm_types = (input_ids == 4).to(torch.int32)
    out = model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        pixel_values=vis.pixel_values,
        image_grid_thw=vis.grid_thw,
        mm_token_type_ids=mm_types,
    )
    assert out.logits.shape == (1, input_ids.shape[1], 256)
    out.logits.sum().backward()


def _make_stub_qwen_adapter(vlm_model, **kwargs):
    """Wrap a tiny Qwen model inside a QwenBaseVLMBackbone adapter without disk I/O."""
    from unittest.mock import patch

    from openwam.model.vlm_backbone.qwen_vl_base_backbone import QwenBaseVLMBackbone

    class _Adapter(QwenBaseVLMBackbone):
        def _build_vlm_model(self, **kw):  # noqa: ARG002
            return vlm_model

    with patch("openwam.model.vlm_backbone.qwen_vl_base_backbone.AutoProcessor.from_pretrained", side_effect=OSError):
        return _Adapter("unused-path", load_pretrained=False, **kwargs)


def test_qwen2_5_sdpa_and_gradient_checkpointing_recompute():
    """Qwen2.5-VL supports SDPA vision + non-reentrant gradient checkpointing without input hooks."""
    cfg = Qwen2_5_VLConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        image_token_id=4,
        video_token_id=5,
        vision_start_token_id=2,
        vision_end_token_id=3,
        rope_scaling={"type": "mrope", "mrope_section": [4, 6, 6]},
        vision_config={
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "window_size": 56,
            "out_hidden_size": 128,
            "fullatt_block_indexes": [1],
            "_attn_implementation": "sdpa",
        },
        _attn_implementation="sdpa",
    )
    from openwam.utils.enums import GradientCheckpointingMode

    model = Qwen2_5_VLForConditionalGeneration(cfg).to(dtype=torch.float32)
    adapter = _make_stub_qwen_adapter(model, gradient_checkpointing=GradientCheckpointingMode.RECOMPUTE)
    assert adapter.gradient_checkpointing is GradientCheckpointingMode.RECOMPUTE

    calls = 0
    orig_layer = model.model.layers[0].forward

    def _counted_layer(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_layer(*args, **kwargs)

    model.model.layers[0].forward = _counted_layer
    model.train()
    model.requires_grad_(False)

    emb = torch.randn(1, 4, 128, requires_grad=True)
    out = model.model(
        inputs_embeds=emb,
        attention_mask=torch.ones(1, 4, dtype=torch.long),
        use_cache=False,
        output_hidden_states=True,
    )
    assert calls == 1
    out.hidden_states[-1].sum().backward()
    assert calls == 2  # recomputed once in backward
    assert emb.grad is not None and emb.grad.abs().sum() > 0

    # Vision SDPA works both with and without gradient checkpointing
    vis = QwenStandardVisionEncoder(model.visual).pack_multiview_frames(
        pixel_values_by_cam={"cam": torch.rand(1, 2, 3, 28, 28)},
    )
    vis.pixel_values.requires_grad_(True)
    model.requires_grad_(True)
    v_out = model.visual(vis.pixel_values, grid_thw=vis.grid_thw)
    v_out.sum().backward()


def test_qwen3_vl_native_and_hf_support_gradient_checkpointing_and_offload():
    """Both native and HF Qwen3-VL honor config/trainer gradient checkpointing without embed hooks."""
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration as HFQwen3VL

    from openwam.model.vlm_backbone.qwen3_vl.modeling import Qwen3VLForConditionalGeneration as NativeQwen3VL

    cfg3 = Qwen3VLConfig(
        text_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": 128,
            "rope_scaling": {"rope_type": "default", "mrope_section": [8, 4, 4]},
        },
        vision_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "depth": 2,
            "num_heads": 2,
            "out_hidden_size": 64,
            "num_position_embeddings": 16,
        },
    )
    from openwam.utils.enums import GradientCheckpointingMode

    for cls in (NativeQwen3VL, HFQwen3VL):
        model = cls(cfg3)
        adapter = _make_stub_qwen_adapter(model)
        assert adapter.gradient_checkpointing is GradientCheckpointingMode.NONE

        adapter.set_gradient_checkpointing(GradientCheckpointingMode.OFFLOAD)
        assert adapter.gradient_checkpointing is GradientCheckpointingMode.OFFLOAD
        assert not getattr(model, "_require_grads_hooks", [])

        calls = 0
        orig_layer = model.model.language_model.layers[0].forward

        def _counted(*args, _orig=orig_layer, **kwargs):
            nonlocal calls
            calls += 1
            return _orig(*args, **kwargs)

        model.model.language_model.layers[0].forward = _counted
        model.train()
        model.requires_grad_(False)

        # Ensure frozen embed_tokens did NOT get hooked to emit requires_grad=True
        with torch.no_grad():
            emb_no_grad = model.get_input_embeddings()(torch.tensor([[1, 2]]))
        assert emb_no_grad.requires_grad is False
        emb_plain = model.get_input_embeddings()(torch.tensor([[1, 2]]))
        assert emb_plain.requires_grad is False
        q = torch.randn(1, 5, 64, requires_grad=True)
        out = model.model.language_model(
            inputs_embeds=q,
            attention_mask=torch.ones(1, 5, dtype=torch.long),
            use_cache=True,  # verify GC safely overrides use_cache during training
            output_hidden_states=True,
        )
        assert calls == 1
        out.hidden_states[-1].sum().backward()
        assert calls == 2
        assert q.grad is not None and q.grad.abs().sum() > 0


def test_qwen3_5_gradient_checkpointing_recompute():
    """Qwen3.5 adapter + model recompute decoder layers when gradient checkpointing is enabled."""
    cfg = Qwen3_5Config(
        image_token_id=4,
        video_token_id=5,
        vision_start_token_id=2,
        vision_end_token_id=3,
        _attn_implementation="eager",
        vla_config={"dim_inputs": (128, 128)},
        text_config={
            "vocab_size": 256,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 4,
            "layer_types": ["linear_attention", "full_attention"],
            "rope_parameters": {"mrope_section": [4, 6, 6], "rope_theta": 10000.0},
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
            "_attn_implementation": "eager",
        },
    )
    from openwam.utils.enums import GradientCheckpointingMode

    model = Qwen3_5ForConditionalGeneration(cfg).to(dtype=torch.float32)
    adapter = _make_stub_qwen_adapter(model)
    adapter.set_gradient_checkpointing(GradientCheckpointingMode.RECOMPUTE)
    assert adapter.gradient_checkpointing is GradientCheckpointingMode.RECOMPUTE

    calls = 0
    orig_layer = model.model.language_model.layers[0].forward

    def _counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_layer(*args, **kwargs)

    model.model.language_model.layers[0].forward = _counted
    model.train()
    model.requires_grad_(False)
    q = torch.randn(1, 5, 128, requires_grad=True)
    out = model.model.language_model(
        inputs_embeds=q,
        attention_mask=torch.ones(1, 5, dtype=torch.long),
        use_cache=False,
        output_hidden_states=True,
    )
    assert calls == 1
    out.last_hidden_state.sum().backward()
    assert calls == 2
    assert q.grad is not None and q.grad.abs().sum() > 0
