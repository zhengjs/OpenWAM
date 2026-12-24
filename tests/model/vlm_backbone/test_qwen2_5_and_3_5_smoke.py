"""Smoke tests for self-contained Qwen2.5-VL and Qwen3.5 backbones."""

from __future__ import annotations

import torch

from openwam.model.vlm_backbone.qwen2_5 import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from openwam.model.vlm_backbone.qwen3_5 import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from openwam.model.vlm_backbone.vision_encoders import MultiViewPackingMixin

pack_multiview_frames = MultiViewPackingMixin.pack_multiview_frames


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
    vis = pack_multiview_frames(
        pixel_values_by_cam={
            "cam_front": torch.rand(1, 4, 3, 28, 56),
            "cam_rear": torch.rand(1, 4, 3, 28, 28),
        },
        patch_size=14,
        temporal_patch_size=2,
        merge_size=2,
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
    vis = pack_multiview_frames(
        pixel_values_by_cam={
            "cam_front": torch.rand(1, 4, 3, 32, 64),
            "cam_rear": torch.rand(1, 4, 3, 32, 32),
        },
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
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
