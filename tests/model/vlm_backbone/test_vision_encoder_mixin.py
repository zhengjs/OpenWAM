"""Unit tests for MultiViewPackingMixin, QwenStandardVisionEncoder, QwenMultimodalView, and placeholder expansion."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from openwam.contracts.data_contract import ModelInputBatch
from openwam.model.architectures.vla.vlm_components import (
    MultimodalState,
    QwenMultimodalView,
)
from openwam.model.vlm_backbone.qwen2_5 import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from openwam.model.vlm_backbone.qwen3_5 import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from openwam.model.vlm_backbone.qwen3_vl.modeling import Qwen3VLForConditionalGeneration
from openwam.model.vlm_backbone.vision_encoders import (
    BaseVisionEncoder,
    MultiViewPackingMixin,
    QwenStandardVisionEncoder,
)
from openwam.model.vlm_backbone.vision_types import VisionOutput, VisionSlotMeta


class _DummyVisionTower(nn.Module):
    def __init__(self, out_dim: int = 16, patch_size: int = 16, temporal_patch_size: int = 2, merge_size: int = 2):
        super().__init__()
        self.config = SimpleNamespace(
            patch_size=patch_size,
            temporal_patch_size=temporal_patch_size,
            spatial_merge_size=merge_size,
            out_hidden_size=out_dim,
        )
        self.proj = nn.Linear(3 * temporal_patch_size * patch_size * patch_size, out_dim)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor):
        m2 = self.config.spatial_merge_size ** 2
        merged_total = int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item()) // m2
        return self.proj(pixel_values).reshape(merged_total, m2, -1).mean(dim=1)


def test_pack_multiview_frames_heterogeneous_resolutions():
    b, t = 2, 3
    by_cam = {
        "cam_front": torch.randint(0, 256, (b, t, 3, 64, 96), dtype=torch.uint8),
        "cam_rear": torch.randint(0, 256, (b, t, 3, 32, 64), dtype=torch.uint8),
    }
    packer = QwenStandardVisionEncoder(_DummyVisionTower(out_dim=16))
    vis = packer.pack_multiview_frames(pixel_values_by_cam=by_cam)
    # T=3 padded to 4 -> grid_t=2; front: 4x6, rear: 2x4
    assert vis.grid_thw.tolist() == [[2, 4, 6], [2, 2, 4], [2, 4, 6], [2, 2, 4]]
    assert len(vis.per_sample_slots) == 2
    assert vis.pixel_values.shape == (2 * (48 + 16), 3 * 2 * 16 * 16)


def test_qwen_standard_vision_encoder_pure_tensor_and_batch_modes():
    enc = QwenStandardVisionEncoder(_DummyVisionTower(out_dim=16))
    assert not isinstance(enc, nn.Module)

    # 1. Pure-tensor forward_trt and to_trt_module (ONNX/TRT export signature)
    grid = torch.tensor([[1, 2, 4]], dtype=torch.long)
    px = torch.randn(8, 3 * 2 * 16 * 16)
    merged, deepstack = enc.forward_trt(px, grid)
    assert merged.shape == (2, 16)
    assert deepstack is None

    trt_mod = enc.to_trt_module()
    assert isinstance(trt_mod, nn.Module)
    trt_merged, trt_deepstack = trt_mod(px, grid)
    assert torch.allclose(trt_merged, merged)
    assert trt_deepstack is None

    # 2. Multi-view pixel_values_by_cam
    b_mv = ModelInputBatch(
        pixel_values_by_cam={
            "cam_front": torch.rand(2, 2, 3, 32, 64),
            "cam_left": torch.rand(2, 2, 3, 32, 32),
        },
        prompt=["a", "b"],
    )
    out, out_grid, per_sample = enc.forward(b_mv)
    assert out is not None and out_grid is not None
    assert out.merged_tokens.shape == (2 * (2 + 1), 16)
    assert [sum(s.merged_tokens for s in slots) for slots in per_sample] == [3, 3]

    # 3. Pre-packed qwen_vl_patch
    b_patch = ModelInputBatch(
        pixel_values=torch.randn(10, 3 * 2 * 16 * 16),
        image_grid_thw=torch.tensor([[1, 2, 3], [1, 2, 2]]),
        prompt=["a", "b"],
    )
    out_p, grid_p, slots_p = enc.forward(b_patch)
    assert out_p is not None and grid_p.tolist() == [[1, 2, 3], [1, 2, 2]]
    assert len(slots_p) == 2

    # 4. Text-only (no images)
    b_text = ModelInputBatch(prompt=["hello", "world"])
    out_t, grid_t, slots_t = enc.forward(b_text)
    assert out_t is None and grid_t is None and slots_t == [[], []]


def test_per_cam_vision_encoder_subclass_using_multiview_mixin():
    class _DummyJepaEncoder(MultiViewPackingMixin, BaseVisionEncoder):
        pack_mode = "per_cam"

        def __init__(self, hidden_dim: int = 8, patch_sz: int = 16):
            self._hidden = hidden_dim
            self._patch = patch_sz
            self.vision_model = nn.Conv2d(3, hidden_dim, kernel_size=patch_sz, stride=patch_sz)

        @property
        def patch_size(self) -> int:
            return self._patch

        @property
        def out_hidden_size(self) -> int:
            return self._hidden

        def forward(
            self,
            batch: ModelInputBatch,
            *,
            obs_image_size=None,
            use_last_frame_only: bool = False,
            camera_order=None,
        ):
            cams, bsz = self.encode_from_batch(
                batch,
                pack_mode="per_cam",
                obs_image_size=obs_image_size,
                use_last_frame_only=use_last_frame_only,
                camera_order=camera_order,
            )
            if not cams:
                return None, None, [[] for _ in range(bsz)]

            per_cam_seq = []
            for cam_name, cam_t in cams:
                b, t, c, h, w = cam_t.shape
                feat = self.vision_model(cam_t.reshape(b * t, c, h, w))
                gh, gw = feat.shape[-2:]
                tokens = feat.flatten(2).transpose(1, 2).reshape(b, t * gh * gw, self._hidden)
                per_cam_seq.append((cam_name, tokens, t, gh, gw, tuple(range(t))))

            merged, _, slots, per_sample_slots = self._pack_cam_sequences_to_sample_major(
                per_cam_seq, batch_size=bsz
            )
            out = VisionOutput(
                merged_tokens=merged,
                slot_token_counts=[s.merged_tokens for s in slots],
                out_slots=slots,
            )
            return out, None, per_sample_slots

    enc = _DummyJepaEncoder(hidden_dim=8, patch_sz=16)
    batch = ModelInputBatch(
        pixel_values_by_cam={
            "cam_front": torch.rand(2, 2, 3, 32, 48),  # 2 * (2*3) = 12 tokens/sample
            "cam_left": torch.rand(2, 2, 3, 32, 32),   # 2 * (2*2) = 8 tokens/sample
        },
        prompt=["a", "b"],
    )
    out, grid, per_sample = enc.forward(batch)
    assert out is not None and grid is None
    assert out.merged_tokens.shape == (2 * (12 + 8), 8)
    assert [sum(s.merged_tokens for s in ss) for ss in per_sample] == [20, 20]
    assert [s.cam_name for s in per_sample[0]] == ["cam_front", "cam_left"]


def test_expand_vision_placeholders_camera_order_and_mismatch():
    view = QwenMultimodalView(SimpleNamespace(processor=None))
    slots = [
        VisionSlotMeta(sample_idx=0, cam_name="cam_front", grid_t=1, grid_h=4, grid_w=6, merged_tokens=6),
        VisionSlotMeta(sample_idx=0, cam_name="cam_left", grid_t=1, grid_h=2, grid_w=4, merged_tokens=2),
    ]
    prompt = "<|im_start|>user\n<|vision_start|><cam_front><|vision_end|><|vision_start|><cam_left><|vision_end|>go"
    expanded = view._expand_vision_placeholders(prompt, slots)
    assert expanded.count("<|image_pad|>") == 8
    assert expanded.endswith("go")

    with pytest.raises(ValueError, match="order mismatch"):
        view._expand_vision_placeholders(
            "<|im_start|>user\n<cam_left><cam_front>go",
            slots,
        )


def _make_qwen_models():
    q25_cfg = Qwen2_5_VLConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        image_token_id=4,
        video_token_id=5,
        vision_start_token_id=2,
        vision_end_token_id=3,
        rope_scaling={"type": "mrope", "mrope_section": [4, 6, 6]},
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 64,
            "_attn_implementation": "eager",
        },
        _attn_implementation="eager",
    )
    q35_cfg = Qwen3_5Config(
        image_token_id=4,
        video_token_id=5,
        vision_start_token_id=2,
        vision_end_token_id=3,
        tie_word_embeddings=False,
        vla_config={"dim_inputs": (64, 64)},
        text_config={
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "layer_types": ["full_attention"],
            "rope_parameters": {"mrope_section": [4, 6, 6], "mrope_interleaved": True, "rope_theta": 10000.0},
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
            "out_hidden_size": 64,
            "num_position_embeddings": 64,
            "_attn_implementation": "eager",
        },
        _attn_implementation="eager",
    )
    from transformers import Qwen3VLConfig as HFQwen3VLConfig

    q3_cfg = HFQwen3VLConfig(
        image_token_id=4,
        video_token_id=5,
        vision_start_token_id=2,
        vision_end_token_id=3,
        tie_word_embeddings=False,
        _attn_implementation="eager",
        text_config={
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rope_parameters": {"mrope_section": [4, 6, 6], "mrope_interleaved": True, "rope_theta": 10000.0},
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
            "out_hidden_size": 64,
            "num_position_embeddings": 64,
            "deepstack_visual_indexes": [0],
            "_attn_implementation": "eager",
        },
    )
    return [
        ("qwen2_5", Qwen2_5_VLForConditionalGeneration(q25_cfg).float()),
        ("qwen3_vl", Qwen3VLForConditionalGeneration(q3_cfg).float()),
        ("qwen3_5", Qwen3_5ForConditionalGeneration(q35_cfg).float()),
    ]


@pytest.mark.parametrize("family,model", _make_qwen_models())
def test_qwen_multimodal_view_uniform_components_and_no_duplicate_keys(family, model):
    class _Host(nn.Module):
        def __init__(self):
            super().__init__()
            self.vlm_backbone = SimpleNamespace(vlm_model=model, processor=None, device=torch.device("cpu"), dtype=torch.float32)
            self._vlm_view = QwenMultimodalView(self.vlm_backbone)
            object.__setattr__(self, "_vision_encoder", self._vlm_view.build_vision_encoder())

    host = _Host()
    assert host._vlm_view.vision_tower is not None
    assert host._vlm_view.language_model is not None
    assert host._vision_encoder is not None
    assert len(list(host.named_modules())) == 1  # vision_encoder is NOT registered as a duplicate child

    ids = torch.tensor([[10, 2, 4, 3, 11]], dtype=torch.long)
    embeds = host._vlm_view.embed_tokens(ids)
    mm_state = MultimodalState(
        inputs_embeds=embeds,
        input_ids=ids,
        orig_input_ids=ids,
        attention_mask=torch.ones_like(ids),
        mm_token_type_ids=(ids == 4).to(torch.int32),
        image_grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.long),
    )
    pos_ids = host._vlm_view.compute_position_ids(mm_state)
    assert pos_ids is not None and pos_ids.shape == (3, 1, 5), f"{family}: unexpected pos_ids {pos_ids.shape}"
