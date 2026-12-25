"""Step 2 integration tests:
- Pure-tensor Qwen vision packing parity vs HF Qwen2VLImageProcessor.patchify
- VLASystem native support for standard_tensor / qwen_vl_patch / worker input_ids
- Single-pass VLM co-training + trainable VLM checkpoint save/load
- BaseArchitecture unified 4-method contract (forward->SystemOutput, encode_scene_tokens,
  denoise_action_step, predict_trajectory) for both VLA and WAM
- sample_weights global normalization in VLA and WAM losses
- Cosmos3 & CosmosPredict25 preprocess_input_for_train_from_batch parity
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from openwam.contracts.data_contract import ModelInputBatch
from openwam.contracts.model_contract import ConnectorOutput, SystemOutput
from openwam.model.architectures.vla.vlm_components import QwenMultimodalView
from openwam.model.vlm_backbone.base import VlmBackbone
from openwam.model.vlm_backbone.vision_encoders import MultiViewPackingMixin
from openwam.model.vlm_backbone.vision_types import VisionSlotMeta


class _DummyPacker(MultiViewPackingMixin):
    patch_size = 16
    temporal_patch_size = 2
    spatial_merge_size = 2
    image_mean = (0.5, 0.5, 0.5)
    image_std = (0.5, 0.5, 0.5)


# ---------------------------------------------------------------------------
# 1. Qwen pure-tensor packing parity vs HF ImageProcessor
# ---------------------------------------------------------------------------


def test_pack_qwen_vision_tensors_matches_hf_patchify():
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    torch.manual_seed(0)
    b, t = 2, 3
    # Heterogeneous resolutions (front > side)
    front = torch.randint(0, 256, (b, t, 3, 64, 96), dtype=torch.uint8)
    side = torch.randint(0, 256, (b, t, 3, 32, 64), dtype=torch.uint8)
    mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)

    vis = _DummyPacker().pack_multiview_frames(
        pixel_values_by_cam={"cam_front": front[:, -1:], "cam_left": side[:, -1:]},
    )
    packed, grid_thw, per_sample = vis.pixel_values, vis.grid_thw, vis.per_sample_slots

    # Expected grids: cam_front 64x96 -> [1, 4, 6] (24 patches); cam_left 32x64 -> [1, 2, 4] (8 patches)
    assert grid_thw.tolist() == [[1, 4, 6], [1, 2, 4], [1, 4, 6], [1, 2, 4]]
    assert len(per_sample) == 2
    assert packed.shape == ((24 + 8) * 2, 3 * 2 * 16 * 16)

    # Bit-level parity with HF Qwen2VLImageProcessor.patchify
    hf_ip = Qwen2VLImageProcessor()
    expected_chunks = []
    for i in range(b):
        for cam in (front, side):
            img = (cam[i, -1:].float() / 255.0 - 0.5) / 0.5
            p, _, _ = hf_ip.patchify(img, patch_size=16, merge_size=2, temporal_patch_size=2)
            expected_chunks.append(p.squeeze(0))
    torch.testing.assert_close(packed, torch.cat(expected_chunks, dim=0), rtol=0.0, atol=0.0)


def test_expand_qwen_image_placeholders():
    view = QwenMultimodalView(SimpleNamespace(processor=None))
    slots = [
        VisionSlotMeta(sample_idx=0, cam_name="cam_front", grid_t=1, grid_h=4, grid_w=6, merged_tokens=24 // 4),
        VisionSlotMeta(sample_idx=0, cam_name="cam_left", grid_t=1, grid_h=2, grid_w=4, merged_tokens=8 // 4),
    ]
    out = view._expand_vision_placeholders(
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|image_pad|><|vision_end|>go",
        slots,
    )
    assert out.count("<|image_pad|>") == (24 // 4) + (8 // 4)
    assert out.endswith("go")


# ---------------------------------------------------------------------------
# 2. VLA native ModelInputBatch + single-pass cotraining + 4-method contract
# ---------------------------------------------------------------------------


class _SinglePassStubTokenizer:
    pad_token_id = 0

    def convert_tokens_to_ids(self, text: str) -> int:
        return 4 if text == "<|image_pad|>" else 1

    def __call__(self, text, return_tensors=None, padding=True, **_):
        rows = []
        for idx, t in enumerate(text):
            n_img = t.count("<|image_pad|>")
            rows.append([1 + idx] + [4] * n_img + [2, 3])
        max_len = max(len(r) for r in rows)
        ids = torch.zeros((len(rows), max_len), dtype=torch.long)
        mask = torch.zeros((len(rows), max_len), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, : len(r)] = torch.tensor(r, dtype=torch.long)
            mask[i, : len(r)] = 1
        return {"input_ids": ids, "attention_mask": mask}


class _SinglePassStubProcessor:
    image_token = "<|image_pad|>"
    vision_start_token = "<|vision_start|>"
    vision_end_token = "<|vision_end|>"

    def __init__(self):
        self.tokenizer = _SinglePassStubTokenizer()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        parts = [
            f"{self.vision_start_token}{self.image_token}{self.vision_end_token}"
            if item["type"] == "image"
            else item["text"]
            for item in messages[0]["content"]
        ]
        return "<|im_start|>user\n" + "".join(parts)


class _SinglePassStubVisual(nn.Module):
    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.config = SimpleNamespace(
            patch_size=16, temporal_patch_size=2, spatial_merge_size=2, out_hidden_size=hidden_size
        )
        self.proj = nn.Linear(3 * 2 * 16 * 16, hidden_size)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor):
        m2 = self.config.spatial_merge_size ** 2
        merged_total = int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item()) // m2
        return self.proj(pixel_values.float()).reshape(merged_total, m2, -1).mean(dim=1)


class _SinglePassStubLM(nn.Module):
    def __init__(self, num_layers: int = 2):
        super().__init__()
        self._num_layers = num_layers
        self.calls = 0

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, **_):
        self.calls += 1
        hs = tuple(inputs_embeds * (1.0 + 0.1 * i) for i in range(self._num_layers))
        return SimpleNamespace(last_hidden_state=inputs_embeds, hidden_states=hs)


class _SinglePassStubModel(nn.Module):
    def __init__(self, hidden_size: int = 64, num_layers: int = 2, vocab_size: int = 128):
        super().__init__()
        self.config = SimpleNamespace(image_token_id=4, pad_token_id=0)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size)
        self.model = nn.Module()
        self.model.visual = _SinglePassStubVisual(hidden_size)
        self.model.language_model = _SinglePassStubLM(num_layers)

    def get_input_embeddings(self):
        return self.embed


class _SinglePassStubVLM(VlmBackbone):
    """Stub VLM exposing the unified visual / language_model / lm_head contract."""

    def __init__(self, hidden_size=64, num_layers=2, vocab_size=128):
        super().__init__()
        self._hidden_size = hidden_size
        self._num_layers = num_layers
        self.processor = _SinglePassStubProcessor()
        self.vlm_model = _SinglePassStubModel(hidden_size, num_layers, vocab_size)

    @property
    def hidden_size(self):
        return self._hidden_size

    @property
    def num_vl_layers(self):
        return self._num_layers

    def prepare_vlm_inputs(self, prompts, images):
        raise NotImplementedError

    def batch_vlm_inputs(self, vlm_inputs):
        raise NotImplementedError

    def extract_features(self, vlm_inputs):
        raise NotImplementedError


@pytest.mark.parametrize("layout", ["standard_tensor", "qwen_vl_patch"])
def test_vla_system_architecture_native_driving_layouts_and_4method_contract(monkeypatch, layout):
    from openwam.model import build_architecture

    stub = _SinglePassStubVLM()
    monkeypatch.setattr(
        "openwam.model.architectures.vla.base_vla.build_vlm_backbone",
        lambda name, **kwargs: stub,
    )

    cfg = {
        "framework": "vla",
        "variant": "groot",
        "vlm_loss_weight": 0.5,
        "repeated_diffusion_steps": 1,
        "action_head": {"action_dim": 3, "action_horizon": 4, "state_dim": 5, "num_inference_timesteps": 2},
        "vlm_backbone": {"name": "qwen3_vl_vla", "checkpoint_path": "/dummy"},
    }
    arch = build_architecture("VLASystemArchitecture", cfg)
    arch._device = torch.device("cpu")
    arch._dtype = torch.float32

    b, t_obs = 2, 2
    if layout == "standard_tensor":
        batch = ModelInputBatch(
            pixel_values_by_cam={
                "cam_front": torch.rand(b, t_obs, 3, 32, 64),
                "cam_rear": torch.rand(b, t_obs, 3, 32, 32),
            },
            prompt=["go straight", "turn left"],
            ego_state_tensor=torch.randn(b, 1, 5),
            gt_trajectory_norm=torch.randn(b, 4, 3),
            sample_weights=torch.tensor([1.0, 3.0]),
        )
    else:
        batch = ModelInputBatch(
            pixel_values=torch.randn(12, 3 * 2 * 16 * 16),
            image_grid_thw=torch.tensor([[1, 2, 4], [1, 2, 2]]),
            input_ids=torch.tensor(
                [[1, 4, 4, 5, 6, 7, 8, 9], [1, 4, 5, 6, 7, 8, 9, 10]], dtype=torch.long
            ),
            attention_mask=torch.ones(b, 8, dtype=torch.long),
            vlm_labels=torch.tensor([[-100, -100, -100, 5, 6, 7, 8, 9], [-100, 1, 2, 3, 4, 5, 6, 7]]),
            ego_state_tensor=torch.randn(b, 1, 5),
            gt_trajectory_norm=torch.randn(b, 4, 3),
            sample_weights=torch.tensor([2.0, 0.5]),
        )

    out = arch.forward(batch)
    assert isinstance(out, SystemOutput)
    assert out.total_loss is not None and out.action_loss is not None and out.vlm_loss is not None
    assert stub.vlm_model.model.language_model.calls == 1

    out.total_loss.backward()
    assert stub.vlm_model.lm_head.weight.grad is not None
    assert stub.vlm_model.model.visual.proj.weight.grad is not None

    cond = arch.encode_scene_tokens(batch)
    assert isinstance(cond, ConnectorOutput)
    vel = arch.denoise_action_step(
        cond, torch.zeros(b, 4, 3), torch.zeros(b, dtype=torch.long), state=batch.ego_state_tensor
    )
    assert vel.shape == (b, 4, 3)

    traj = arch.predict_trajectory(batch)
    assert traj.shape == (b, 4, 3)


def test_vla_connector_override_dispatches_on_instantiated_head(monkeypatch):
    from openwam.model import build_architecture

    stub = _SinglePassStubVLM()
    monkeypatch.setattr(
        "openwam.model.architectures.vla.base_vla.build_vlm_backbone",
        lambda name, **kwargs: stub,
    )
    # Override groot's connector explicitly while keeping DiT-B head
    cfg = {
        "framework": "vla",
        "variant": "groot",
        "connector": "last_hidden_cross_attn",
        "action_head": {"action_dim": 3, "action_horizon": 4, "state_dim": 0},
        "vlm_backbone": {"name": "qwen3_vl_vla", "checkpoint_path": "/dummy"},
    }
    arch = build_architecture("VLASystemArchitecture", cfg)
    arch._device = torch.device("cpu")
    arch._dtype = torch.float32
    cond = ConnectorOutput(condition_tokens=[torch.zeros(2, 5, 64)], condition_mask=torch.ones(2, 5, dtype=torch.bool))
    assert isinstance(arch._unpack_head_conditioning(cond), torch.Tensor)


def test_trainable_vlm_checkpoint_saves_vlm_dir(tmp_path, monkeypatch):
    from openwam.model import build_architecture

    stub = _SinglePassStubVLM()
    saved = {}
    stub.save_trainable_weights = lambda output_dir, state_dict=None: saved.update(
        {"output_dir": output_dir, "keys": sorted(state_dict.keys()) if state_dict else []}
    )
    monkeypatch.setattr(
        "openwam.model.architectures.vla.base_vla.build_vlm_backbone",
        lambda name, **kwargs: stub,
    )
    arch = build_architecture(
        "VLASystemArchitecture",
        {
            "framework": "vla",
            "variant": "groot",
            "vlm_loss_weight": 0.5,
            "action_head": {"action_dim": 3, "action_horizon": 4, "state_dim": 4},
            "vlm_backbone": {"name": "qwen3_vl_vla", "checkpoint_path": "/dummy"},
        },
    )
    ckpt = tmp_path / "checkpoint_step_10.safetensors"
    arch.save_checkpoint(str(ckpt))
    assert ckpt.is_file()
    assert saved["output_dir"] == str(tmp_path)
    assert "vlm_model.lm_head.weight" in saved["keys"]


# ---------------------------------------------------------------------------
# 3. WAM unified 4-method contract + sample_weights
# ---------------------------------------------------------------------------


def test_wam_4method_contract_and_sample_weights():
    from openwam.model.architectures.base import BaseWAMArchitecture

    class _DummyScheduler:
        num_train_timesteps = 1000
        timesteps = torch.linspace(1000, 1, 1000)
        sigmas = torch.linspace(1.0, 0.001, 1000)
        linear_timesteps_weights = torch.ones(1000)

        def training_weight(self, ids):
            return torch.ones_like(ids, dtype=torch.float32)

        def add_noise(self, actions, noise, sigma_bc):
            return (1 - sigma_bc) * actions + sigma_bc * noise

        def training_target(self, actions, noise):
            return noise - actions

        def flow_step(self, pred, sigma, sigma_next, x):
            return x + pred * (sigma_next - sigma)

    class _DummyVB:
        scheduler = _DummyScheduler()
        temporal_compression = 4
        needs_first_frame_skip = True

        def preprocess_input_for_train_from_batch(self, *, pixel_values, text, has_first_frame=True, **kw):
            b = pixel_values.shape[0]
            return {
                "input_latents": torch.zeros(b, 4, 2, 4, 4),
                "context": torch.zeros(b, 3, 8),
                "context_mask": torch.ones(b, 3, dtype=torch.bool),
            }

    class _DummyAB:
        action_dim = 3
        scheduler = _DummyScheduler()
        uses_proprioception = False
        bridge_layers = ()

    class _TinyWAM(BaseWAMArchitecture):
        def __init__(self):
            super().__init__(cfg=None)
            self._device = torch.device("cpu")
            self._dtype = torch.float32
            self.video_backbone = _DummyVB()
            self.action_backbone = _DummyAB()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, noisy_actions, action_timestep, *, proprio=None, **pi):
            lat = pi.get("latents", pi["input_latents"])
            return lat * self.scale, noisy_actions * self.scale

    wam = _TinyWAM()
    batch = ModelInputBatch(
        pixel_values=torch.rand(2, 5, 3, 16, 16),
        prompt=["a", "b"],
        gt_trajectory_norm=torch.ones(2, 3, 3),
        trajectory_mask=torch.ones(2, 3, dtype=torch.bool),
        sample_weights=torch.tensor([1.0, 5.0]),
    )
    sys_out = wam(batch)
    assert isinstance(sys_out, SystemOutput)
    assert sys_out.total_loss is not None and sys_out.action_loss is not None and sys_out.world_pred_loss is not None

    cond = wam.encode_scene_tokens(batch)
    assert isinstance(cond, ConnectorOutput)
    step = wam.denoise_action_step(cond, torch.zeros(2, 3, 3), torch.tensor([500.0, 500.0]))
    assert step.shape == (2, 3, 3)
    traj = wam.predict_trajectory(batch, num_inference_steps=2)
    assert traj.shape == (2, 3, 3)


# ---------------------------------------------------------------------------
# 4. Cosmos preprocess_input_for_train_from_batch parity
# ---------------------------------------------------------------------------


def test_cosmos_backbones_preprocess_from_batch_parity():
    from PIL import Image
    from openwam.model.video_backbone.cosmos3_backbone import Cosmos3EdgeVideoBackbone
    from openwam.model.video_backbone.cosmos_predict25._vae_utils import _pil_video_to_tensor
    from openwam.model.video_backbone.cosmos_predict25_backbone import CosmosPredict25VideoBackbone

    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, (2, 3, 16, 16, 3), dtype=np.uint8)
    pils = [[Image.fromarray(arr[b, t]) for t in range(3)] for b in range(2)]
    pv = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(0, 1, 4, 2, 3)  # [B, T, C, H, W]

    captured = {}

    class _FakeC3:
        def _frames_to_tensor(self, frames):
            return Cosmos3EdgeVideoBackbone._frames_to_tensor(self, frames)

        def preprocess_input_for_train(self, *, frames=None, text=None, **kw):
            captured["c3_frames"] = frames
            return {"input_latents": frames, "context": text}

        preprocess_input_for_train_from_batch = Cosmos3EdgeVideoBackbone.preprocess_input_for_train_from_batch

    out_c3 = _FakeC3().preprocess_input_for_train_from_batch(pixel_values=pv, text=["x", "y"])
    torch.testing.assert_close(captured["c3_frames"], _pil_video_to_tensor(pils), rtol=0.0, atol=1e-6)
    assert out_c3["context"] == ["x", "y"]

    class _FakeC25:
        def _preprocess_input(self, *, frames=None, text=None, ref_images=None, **kw):
            captured["c25_frames"] = frames
            captured["c25_ref"] = ref_images
            return {"input_latents": frames, "context": text}

        preprocess_input_for_train_from_batch = CosmosPredict25VideoBackbone.preprocess_input_for_train_from_batch

    _FakeC25().preprocess_input_for_train_from_batch(pixel_values=pv, text=["x", "y"], has_first_frame=True)
    torch.testing.assert_close(captured["c25_frames"], _pil_video_to_tensor(pils), rtol=0.0, atol=1e-6)
    torch.testing.assert_close(captured["c25_ref"], _pil_video_to_tensor(pils)[:, :, :1], rtol=0.0, atol=1e-6)
