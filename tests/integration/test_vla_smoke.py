"""End-to-end smoke tests for the VLA architectures (CPU, stubbed VLM).

The production path loads Qwen3-VL in ``Qwen3VLBackbone.__init__``; these
tests monkeypatch ``base_vla.build_vlm_backbone`` with a ``_StubVLM`` exposing
the :class:`VlmBackbone` contract. Each architecture then runs the production
build path:

    build_architecture(registry_name, yaml-shaped cfg)
      -> prepare_inputs (trainer bridge)
      -> compute_loss (the exact ``openwam_trainer`` orchestration shape)
      -> backward
      -> predict_action
      -> checkpoint save/load round-trip

Verifies, per variant (oftp / pi / groot) of ``VLASystemArchitecture``:
  1. Builds from a yaml-shaped config (framework=vla + variant).
  2. ``backbones`` scans {vlm_backbone, action_backbone}.
  3. ``compute_loss`` returns the trainer loss-dict contract and backward flows.
  4. ``predict_action`` returns (B, horizon, action_dim).
  5. ``freeze_modules(["vlm_backbone"])`` freezes the VLM subtree only.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from openwam.dataloader.utils.robot_data_adapter import collate_training_batch
from openwam.model.vlm_backbone.base import VlmBackbone

B, SEQ, HIDDEN = 2, 12, 64
ACTION_DIM, HORIZON, STATE_DIM = 4, 3, 5
NUM_VL_LAYERS = 2
IMAGE_TOKEN_ID = 4
ACTION_TOKEN_ID = 151669

_VLA_NAMES = {"oftp": "VLASystemArchitecture", "pi": "VLASystemArchitecture", "groot": "VLASystemArchitecture"}


class _StubTokenizer:
    """Minimal tokenizer producing exact image placeholder counts + OFT action tokens."""

    pad_token_id = 0

    def convert_tokens_to_ids(self, text: str) -> int:
        if text == "🔍":
            return ACTION_TOKEN_ID
        if text == "<|image_pad|>":
            return IMAGE_TOKEN_ID
        return 1

    def __call__(self, text, return_tensors=None, padding=True, add_special_tokens=False, **_):
        if isinstance(text, str):
            return {"input_ids": [ACTION_TOKEN_ID if "🔍" in text else 1]}
        rows = []
        for idx, t in enumerate(text):
            n_img = t.count("<|image_pad|>")
            prefix = [10 + idx] + [IMAGE_TOKEN_ID] * n_img
            suffix = [ACTION_TOKEN_ID] * t.count("🔍")
            rows.append(prefix + suffix + [11])
        max_len = max(len(r) for r in rows)
        ids = torch.full((len(rows), max_len), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(rows), max_len), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, : len(r)] = torch.tensor(r, dtype=torch.long)
            mask[i, : len(r)] = 1
        return {"input_ids": ids, "attention_mask": mask}


class _StubProcessor:
    image_token = "<|image_pad|>"
    vision_start_token = "<|vision_start|>"
    vision_end_token = "<|vision_end|>"

    def __init__(self):
        self.tokenizer = _StubTokenizer()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        parts = []
        for item in messages[0]["content"]:
            if item["type"] == "image":
                parts.append(f"{self.vision_start_token}{self.image_token}{self.vision_end_token}")
            else:
                parts.append(item["text"])
        return "<|im_start|>user\n" + "".join(parts)


class _StubVisual(nn.Module):
    def __init__(self, hidden_size: int = HIDDEN):
        super().__init__()
        self.config = SimpleNamespace(
            patch_size=16, temporal_patch_size=2, spatial_merge_size=2, out_hidden_size=hidden_size
        )
        self.proj = nn.Linear(3 * 2 * 16 * 16, hidden_size)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor):
        m2 = self.config.spatial_merge_size ** 2
        merged_total = int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item()) // m2
        return self.proj(pixel_values).reshape(merged_total, m2, -1).mean(dim=1)


class _StubLM(nn.Module):
    def __init__(self, num_layers: int = NUM_VL_LAYERS):
        super().__init__()
        self._num_layers = num_layers

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, **_):
        hs = tuple(inputs_embeds * (1.0 + 0.1 * i) for i in range(self._num_layers))
        return SimpleNamespace(last_hidden_state=inputs_embeds, hidden_states=hs)


class _StubVLMModel(nn.Module):
    def __init__(self, hidden_size: int = HIDDEN, num_layers: int = NUM_VL_LAYERS):
        super().__init__()
        self.config = SimpleNamespace(image_token_id=IMAGE_TOKEN_ID, pad_token_id=0)
        self.embed_tokens = nn.Embedding(ACTION_TOKEN_ID + 10, hidden_size)
        self.model = nn.Module()
        self.model.visual = _StubVisual(hidden_size)
        self.model.language_model = _StubLM(num_layers)

    def get_input_embeddings(self):
        return self.embed_tokens


class _StubVLM(VlmBackbone):
    """Minimal VlmBackbone double exposing the real visual/language_model contract."""

    def __init__(self, hidden_size=HIDDEN, num_layers=NUM_VL_LAYERS, **_):
        super().__init__()
        self._hidden_size = hidden_size
        self._num_layers = num_layers
        self.processor = _StubProcessor()
        self.vlm_model = _StubVLMModel(hidden_size, num_layers)

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def num_vl_layers(self) -> int:
        return self._num_layers

    def prepare_vlm_inputs(self, prompts, images):
        raise NotImplementedError

    def batch_vlm_inputs(self, vlm_inputs):
        raise NotImplementedError

    def extract_features(self, vlm_inputs):
        raise NotImplementedError


@pytest.fixture
def stub_vlm(monkeypatch):
    monkeypatch.setattr(
        "openwam.model.architectures.vla.base_vla.build_vlm_backbone",
        lambda name, **kwargs: _StubVLM(**kwargs),
    )


def _fake_batch(b: int, num_frames: int = 3) -> list[dict]:
    batch = []
    for i in range(b):
        frames = [Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)) for _ in range(num_frames)]
        batch.append(
            {
                "video": frames,
                "prompt": f"instruction {i}",
                "action": torch.randn(HORIZON + 2, ACTION_DIM),
                "action_mask": torch.ones(HORIZON + 2, dtype=torch.bool),
                "proprio": torch.randn(1, STATE_DIM),
                "proprio_mask": torch.ones(1, dtype=torch.bool),
                "video_mask": torch.ones(num_frames, dtype=torch.bool),
            }
        )
    return batch


def _vla_cfg(variant: str, arch_extra: dict | None = None, head_extra: dict | None = None) -> dict:
    cfg = {
        "framework": "vla",
        "variant": variant,
        "repeated_diffusion_steps": 1,
        "obs_image_size": None,
        "action_head": {
            "action_dim": ACTION_DIM,
            "action_horizon": HORIZON,
            "state_dim": STATE_DIM,
        },
        "vlm_backbone": {"name": "qwen3_vl_vla", "checkpoint_path": "/dummy"},
    }
    cfg.update(arch_extra or {})
    cfg["action_head"].update(head_extra or {})
    return cfg


def _build_vla(variant: str, head_extra: dict | None = None, arch_extra: dict | None = None):
    from openwam.model import build_architecture

    arch = build_architecture(_VLA_NAMES[variant], _vla_cfg(variant, arch_extra, head_extra))
    arch._device = torch.device("cpu")
    arch._dtype = torch.float32
    return arch


# ---------------------------------------------------------------------------
# 1. Build + backbones scan (all variants)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["oftp", "pi", "groot"])
def test_vla_loads_and_backbones_scan(stub_vlm, variant):
    arch = _build_vla(variant, {"diffusion_model_cfg": {"num_layers": 2, "dropout": 0.0, "final_dropout": False}})
    assert set(arch.backbones.keys()) == {"vlm_backbone", "action_backbone"}
    assert arch.action_dim == ACTION_DIM
    assert arch.action_horizon == HORIZON
    assert arch.vlm_backbone.hidden_size == HIDDEN


def test_vla_oft_action_token_id(stub_vlm):
    arch = _build_vla("oftp")
    assert arch.connector.action_token_id == ACTION_TOKEN_ID


# ---------------------------------------------------------------------------
# 2. Trainer-orchestrated compute_loss (mirrors openwam_trainer:555-574)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["oftp", "pi", "groot"])
def test_vla_compute_loss_backward(stub_vlm, variant):
    arch = _build_vla(variant, {"diffusion_model_cfg": {"num_layers": 2, "dropout": 0.0, "final_dropout": False}})

    batch = _fake_batch(B)
    inputs = arch.prepare_inputs(collate_training_batch(batch))
    # The trainer's action guard (openwam_trainer:561) must pass.
    assert inputs.get("actions") is not None

    result = arch.compute_loss(**inputs, lambda_video=1.0, lambda_action=1.0)
    assert set(result) == {"loss", "loss_video", "loss_action"}
    assert torch.isfinite(result["loss"])
    assert result["loss_video"] == 0.0
    assert torch.isfinite(result["loss_action"])

    result["loss"].backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in arch.action_backbone.parameters())


def test_vla_last_horizon_slicing(stub_vlm):
    """Actions longer than the horizon are sliced to the last ``action_horizon``."""
    arch = _build_vla("oftp")
    model_batch = collate_training_batch(_fake_batch(2))
    stacked = arch._extract_actions(model_batch)
    assert stacked.shape == (2, HORIZON + 2, ACTION_DIM)
    sliced = arch._extract_actions(model_batch, arch.action_horizon)
    assert sliced.shape == (2, HORIZON, ACTION_DIM)
    assert torch.allclose(sliced, stacked[:, -HORIZON:, :])


def test_vla_compute_loss_requires_batch(stub_vlm):
    arch = _build_vla("oftp")
    with pytest.raises(ValueError, match="batch"):
        arch.compute_loss()


# ---------------------------------------------------------------------------
# 3. predict_action
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["oftp", "pi", "groot"])
def test_vla_predict_action(stub_vlm, variant):
    arch = _build_vla(variant, {"diffusion_model_cfg": {"num_layers": 2, "dropout": 0.0, "final_dropout": False}})
    out = arch.predict_action(collate_training_batch(_fake_batch(1)))
    assert out["actions"].shape == (1, HORIZON, ACTION_DIM)
    assert np.isfinite(out["actions"]).all()


def test_vla_predict_action_unnormalizes_with_normalizer(stub_vlm):
    class _Normalizer:
        def unnormalize(self, actions):
            return actions * 2.0

    arch = _build_vla("oftp")
    batch = collate_training_batch(_fake_batch(1))
    # predict_action's noise init is random — seed so both runs see identical noise.
    torch.manual_seed(123)
    out = arch.predict_action(batch)
    arch.attach_normalizer(_Normalizer())
    torch.manual_seed(123)
    raw = arch.predict_action(batch)
    assert np.allclose(raw["actions"], out["actions"] * 2.0, rtol=1e-4)


# ---------------------------------------------------------------------------
# 4. Freeze / checkpoint round-trip
# ---------------------------------------------------------------------------


def test_vla_freeze_vlm_backbone(stub_vlm):
    arch = _build_vla("groot", {"diffusion_model_cfg": {"num_layers": 2, "dropout": 0.0, "final_dropout": False}})
    frozen = arch.freeze_modules(["vlm_backbone"])
    assert frozen == ["vlm_backbone"]
    assert not any(p.requires_grad for p in arch.vlm_backbone.parameters())
    # Head stays trainable.
    assert any(p.requires_grad for p in arch.action_backbone.parameters())


def test_vla_checkpoint_round_trip(stub_vlm, tmp_path):
    arch = _build_vla("oftp")
    path = str(tmp_path / "model.safetensors")
    arch.save_checkpoint(path)
    arch2 = _build_vla("oftp")
    arch2.load_checkpoint(path)
    for (k1, v1), (k2, v2) in zip(arch.state_dict().items(), arch2.state_dict().items()):
        assert k1 == k2
        if k1.startswith("vlm_backbone."):
            continue
        assert torch.allclose(v1, v2)


# ---------------------------------------------------------------------------
# 5. Config guards
# ---------------------------------------------------------------------------


def test_vla_oft_rejects_mismatched_head_type(stub_vlm):
    with pytest.raises(ValueError, match="action_model_type"):
        _build_vla("oftp", {"action_model_type": "LayerwiseFM"})


def test_vla_requires_vlm_backbone_group(stub_vlm):
    from openwam.model import build_architecture

    cfg = _vla_cfg("oftp")
    del cfg["vlm_backbone"]
    with pytest.raises(ValueError, match="vlm_backbone"):
        build_architecture(_VLA_NAMES["oftp"], cfg)


def test_vla_setup_training_configures_qwen_gradient_checkpointing(monkeypatch):
    """VLA setup_training propagates training.use_gradient_checkpointing to real Qwen3-VL
    without breaking auto no_grad on frozen VLM branches (AlonDyaw & OFT)."""
    from unittest.mock import patch

    from transformers import Qwen3VLConfig

    from openwam.model import build_architecture
    from openwam.model.vlm_backbone.qwen3_vl.modeling import Qwen3VLForConditionalGeneration
    from openwam.model.vlm_backbone.qwen3_vl_backbone import Qwen3VLBackbone

    cfg_vlm = Qwen3VLConfig(
        image_token_id=4,
        video_token_id=5,
        vision_start_token_id=2,
        vision_end_token_id=3,
        text_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 128,
            "rope_scaling": {"rope_type": "default", "mrope_section": [4, 2, 2]},
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "depth": 2,
            "num_heads": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
    )
    qwen_model = Qwen3VLForConditionalGeneration(cfg_vlm).to(dtype=torch.float32)

    class _FakeTok:
        pad_token_id = 0
        is_fast = True
        _vocab = {"<pad>": 0, "<|traj_start|>": 6, "<|traj_end|>": 7, "🔍": 10, "<|query|>": 11}

        def get_vocab(self):
            return dict(self._vocab)

        def add_special_tokens(self, *a, **kw):  # noqa: ARG002
            return 0

        def __len__(self):
            return 128

        def convert_tokens_to_ids(self, tok):
            return self._vocab.get(tok, 0)

    class _FakeProc:
        tokenizer = _FakeTok()
        image_token = "<|image_pad|>"
        vision_start_token = "<|vision_start|>"
        vision_end_token = "<|vision_end|>"
        image_processor = SimpleNamespace(image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5))

    def _build_real_stub(vlm_name, **kwargs):  # noqa: ARG001
        with (
            patch(
                "openwam.model.vlm_backbone.qwen3_vl_backbone.AutoConfig.from_pretrained",
                return_value=cfg_vlm,
            ),
            patch(
                "openwam.model.vlm_backbone.qwen3_vl_backbone.NativeQwen3VLForConditionalGeneration",
                return_value=qwen_model,
            ),
            patch(
                "openwam.model.vlm_backbone.qwen_vl_base_backbone.AutoProcessor.from_pretrained",
                return_value=_FakeProc(),
            ),
        ):
            return Qwen3VLBackbone(
                checkpoint_path="/dummy",
                dtype=torch.float32,
                load_pretrained=False,
                attn_implementation="sdpa",
                gradient_checkpointing=kwargs.get("gradient_checkpointing"),
            )

    monkeypatch.setattr("openwam.model.architectures.vla.base_vla.build_vlm_backbone", _build_real_stub)

    from openwam.utils.enums import GradientCheckpointingMode

    arch = build_architecture(
        "VLASystemArchitecture",
        {
            "framework": "vla",
            "variant": "alondyaw",
            "action_head": {"action_model_type": "AlonDyawLightning", "action_dim": 3, "action_horizon": 4, "state_dim": 6},
            "vlm_backbone": {"name": "qwen3_vl_vla", "checkpoint_path": "/dummy", "gradient_checkpointing": "recompute"},
        },
    )
    arch._device = torch.device("cpu")
    arch._dtype = torch.float32
    arch.freeze_modules(["vlm_backbone"])
    arch.wrap_frozen_in_no_grad(None)

    assert arch.vlm_backbone.gradient_checkpointing is GradientCheckpointingMode.RECOMPUTE
    assert qwen_model.model.language_model.gradient_checkpointing is True

    # Freeze + no_grad + GC together: vision stays no_grad, LLM recomputes + passes grad to trajectory_embed
    lm_layer_calls = 0
    orig_fwd = qwen_model.model.language_model.layers[0].forward

    def _count_lm(*args, **kwargs):
        nonlocal lm_layer_calls
        lm_layer_calls += 1
        return orig_fwd(*args, **kwargs)

    qwen_model.model.language_model.layers[0].forward = _count_lm

    from openwam.contracts.data_contract import ModelInputBatch

    batch = ModelInputBatch(
        input_ids=torch.tensor([[1, 2, 4, 4, 3, 5]], dtype=torch.long),
        attention_mask=torch.ones(1, 6, dtype=torch.long),
        pixel_values_by_cam={"cam": torch.rand(1, 4, 3, 32, 32)},
        gt_trajectory_norm=torch.randn(1, 4, 3),
        trajectory_mask=torch.ones(1, 4, dtype=torch.bool),
        ego_current_state=torch.randn(1, 6),
        gt_future_alon=torch.randn(1, 4, 1),
        gt_future_dyaw=torch.randn(1, 4, 1),
        gt_future_trajectory=torch.randn(1, 4, 2),
        gt_future_vxvy=torch.randn(1, 4, 2),
    )
    out = arch.compute_loss(batch=batch)
    assert lm_layer_calls == 1
    out["loss"].backward()
    assert lm_layer_calls == 2
    assert qwen_model.model.visual.training is False
    assert arch.trajectory_embed.grad is not None and arch.trajectory_embed.grad.abs().sum() > 0
