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

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from openwam.contracts.data_contract import ModelInputBatch
from openwam.contracts.model_contract import ConnectorOutput, SystemOutput
from openwam.model.vlm_backbone.base import VlmBackbone
from openwam.model.vlm_backbone.sequence_builder import SequenceBuilder
from openwam.model.vlm_backbone.vision_packer import pack_multiview_frames
from openwam.model.vlm_backbone.vision_types import VisionSlotMeta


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

    vis = pack_multiview_frames(
        pixel_values_by_cam={"cam_front": front[:, -1:], "cam_left": side[:, -1:]},
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=mean,
        image_std=std,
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
    builder = SequenceBuilder(processor=None)
    slots = [
        VisionSlotMeta(sample_idx=0, cam_name="cam_front", grid_t=1, grid_h=4, grid_w=6, merged_tokens=24 // 4),
        VisionSlotMeta(sample_idx=0, cam_name="cam_left", grid_t=1, grid_h=2, grid_w=4, merged_tokens=8 // 4),
    ]
    out = builder.render_texts(
        ["<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|image_pad|><|vision_end|>go"],
        [slots],
    )[0]
    assert out.count("<|image_pad|>") == (24 // 4) + (8 // 4)
    assert out.endswith("go")


# ---------------------------------------------------------------------------
# 2. VLA native ModelInputBatch + single-pass cotraining + 4-method contract
# ---------------------------------------------------------------------------


class _SinglePassStubVLM(VlmBackbone):
    """Stub VLM implementing both ``prepare_vlm_inputs_from_batch`` and
    single-pass ``forward_hidden_states_and_loss``."""

    def __init__(self, hidden_size=64, num_layers=2, vocab_size=128):
        super().__init__()
        self._hidden_size = hidden_size
        self._num_layers = num_layers
        self.proj = torch.nn.Linear(3 * 2 * 16 * 16, hidden_size)
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size)
        self.single_pass_calls = 0
        self.double_pass_calls = 0

    @property
    def hidden_size(self):
        return self._hidden_size

    @property
    def num_vl_layers(self):
        return self._num_layers

    def prepare_vlm_inputs_from_batch(self, batch: ModelInputBatch, prompts=None, **_):
        if batch.image_grid_thw is not None:
            pv = batch.pixel_values
            grid = batch.image_grid_thw
        else:
            vis = pack_multiview_frames(
                pixel_values=batch.pixel_values,
                pixel_values_by_cam=batch.pixel_values_by_cam,
            )
            pv, grid = vis.pixel_values, vis.grid_thw
        if batch.input_ids is not None:
            ids = batch.input_ids
            mask = batch.attention_mask if batch.attention_mask is not None else torch.ones_like(ids)
        else:
            b = len(prompts or [])
            ids = torch.arange(1, 1 + b * 6, dtype=torch.long).reshape(b, 6)
            mask = torch.ones_like(ids)
        out = {"pixel_values": pv, "image_grid_thw": grid, "input_ids": ids, "attention_mask": mask}
        if batch.vlm_labels is not None:
            out["vlm_labels"] = batch.vlm_labels
        return out

    def prepare_vlm_inputs(self, prompts, images):
        raise AssertionError("PIL path must not be called when prepare_vlm_inputs_from_batch exists")

    def batch_vlm_inputs(self, vlm_inputs):
        return {k: v for k, v in vlm_inputs.items() if isinstance(v, torch.Tensor)}

    def extract_features(self, vlm_inputs):
        return self.forward_hidden_states(vlm_inputs)[0]

    def forward_hidden_states(self, vlm_inputs, *, num_last_layers=None):
        ids = vlm_inputs["input_ids"]
        vis_bias = self.proj(vlm_inputs["pixel_values"].float()).mean(dim=0, keepdim=True).unsqueeze(0)
        h = self.embed(ids) + vis_bias
        hidden = [h * (1.0 + 0.1 * i) for i in range(num_last_layers)] if num_last_layers else h
        return hidden, vlm_inputs["attention_mask"]

    def forward_hidden_states_and_loss(self, vlm_inputs, *, num_last_layers=None, labels=None):
        self.single_pass_calls += 1
        hidden, mask = self.forward_hidden_states(vlm_inputs, num_last_layers=num_last_layers)
        last = hidden[-1] if isinstance(hidden, list) else hidden
        logits = self.lm_head(last).float()
        eff_labels = labels if labels is not None else vlm_inputs["input_ids"]
        shift_logits = logits[:, :-1]
        shift_labels = eff_labels[:, 1:]
        n_tokens = (shift_labels != -100).sum()
        sum_ce = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        return hidden, mask, sum_ce, n_tokens

    def compute_vlm_loss(self, vlm_inputs, labels=None):
        self.double_pass_calls += 1
        raise AssertionError("Should use single-pass forward_hidden_states_and_loss instead")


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
            pixel_values=torch.randn(10, 3 * 2 * 16 * 16),
            image_grid_thw=torch.tensor([[1, 2, 3], [1, 2, 2]]),
            input_ids=torch.randint(0, 100, (b, 8)),
            attention_mask=torch.ones(b, 8, dtype=torch.long),
            vlm_labels=torch.tensor([[-100, -100, -100, 5, 6, 7, 8, 9], [-100, 1, 2, 3, 4, 5, 6, 7]]),
            ego_state_tensor=torch.randn(b, 1, 5),
            gt_trajectory_norm=torch.randn(b, 4, 3),
            sample_weights=torch.tensor([2.0, 0.5]),
        )

    out = arch.forward(batch)
    assert isinstance(out, SystemOutput)
    assert out.total_loss is not None and out.action_loss is not None and out.vlm_loss is not None
    assert stub.single_pass_calls == 1 and stub.double_pass_calls == 0

    out.total_loss.backward()
    assert stub.lm_head.weight.grad is not None and stub.proj.weight.grad is not None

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
    assert isinstance(arch._head_conditioning(cond), torch.Tensor)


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
    assert "lm_head.weight" in saved["keys"]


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
