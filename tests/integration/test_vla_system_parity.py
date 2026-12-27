"""VLASystem variant behavior pins (spec_zh.md §6.3 / P3 acceptance).

The per-variant subclasses (``vla_qwen_oft/pi/groot``) were deleted after
the loss reproduction gate proved ``VLASystemArchitecture`` bit-identical to them
(git 4412820, 2026-11-16). What remains to pin:

1. **Seeded-loss PIN per variant** — exact float values under the stub VLM;
   any conditioning/head regression moves them.
2. Registry ownership: every ``(framework=vla, variant)`` key resolves to
   ``VLASystemArchitecture`` — the only entry point for the family.
3. Explicit ``connector`` override changes conditioning without new code.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from openwam.model.vlm_backbone.base import VlmBackbone

B, SEQ, HIDDEN = 2, 12, 64
ACTION_DIM, HORIZON, STATE_DIM = 4, 3, 5
NUM_VL_LAYERS = 2
IMAGE_TOKEN_ID = 151655
ACTION_TOKEN_ID = 151669
QUERY_TOKEN_ID = 151670

# Fixed-seed losses (seed 42 build / seed 0 batch, deterministic stub VLM running
# the full encode_vision -> build_text_inputs -> MultimodalMerger -> language_model
# pipeline with IMAGE_TOKEN_ID=151655 placeholders).
_PINNED_LOSSES = {
    "oftp": 1.2374356985092163,
    "pi": 2.649604558944702,
    "groot": 2.6568191051483154,
}


class _StubTokenizer:
    pad_token_id = 0

    def convert_tokens_to_ids(self, text: str) -> int:
        if text == "🔍":
            return ACTION_TOKEN_ID
        if text == "<|image_pad|>":
            return IMAGE_TOKEN_ID
        if text == "<|query|>":
            return QUERY_TOKEN_ID
        return 1

    def __call__(self, text, return_tensors=None, padding=True, add_special_tokens=False, **_):
        if isinstance(text, str):
            return {"input_ids": [ACTION_TOKEN_ID if "🔍" in text else 1]}
        b = len(text)
        n_img = text[0].count("<|image_pad|>")
        ids = torch.arange(2, 2 + b * (SEQ - HORIZON), dtype=torch.long).reshape(b, SEQ - HORIZON) % 98 + 2
        if n_img > 0:
            ids[:, 1 : 1 + n_img] = IMAGE_TOKEN_ID
        act = torch.full((b, HORIZON), ACTION_TOKEN_ID, dtype=torch.long)
        full = torch.cat([ids, act], dim=1)
        return {"input_ids": full, "attention_mask": torch.ones(b, SEQ, dtype=torch.long)}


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


class _DeterministicEmbed(nn.Module):
    def __init__(self, hidden_size: int = HIDDEN):
        super().__init__()
        self._hidden_size = hidden_size

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        b, length = input_ids.shape
        h = input_ids.float().unsqueeze(-1).expand(b, length, self._hidden_size) % 7.0
        return h + torch.arange(self._hidden_size, device=input_ids.device).float() * 0.01


class _DeterministicVisual(nn.Module):
    def __init__(self, hidden_size: int = HIDDEN):
        super().__init__()
        self._hidden_size = hidden_size
        self.config = SimpleNamespace(
            patch_size=16, temporal_patch_size=2, spatial_merge_size=2, out_hidden_size=hidden_size
        )

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor):
        m2 = self.config.spatial_merge_size ** 2
        merged_total = int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item()) // m2
        return torch.full(
            (merged_total, self._hidden_size),
            float(IMAGE_TOKEN_ID % 7),
            device=pixel_values.device,
            dtype=torch.float32,
        ) + torch.arange(self._hidden_size, device=pixel_values.device).float() * 0.01


class _DeterministicLM(nn.Module):
    def __init__(self, num_layers: int = NUM_VL_LAYERS):
        super().__init__()
        self._num_layers = num_layers

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, **_):
        hs = tuple(inputs_embeds * (1.0 + 0.1 * i) for i in range(self._num_layers))
        return SimpleNamespace(last_hidden_state=inputs_embeds, hidden_states=hs)


class _SeedableVLMModel(nn.Module):
    def __init__(self, hidden_size: int = HIDDEN, num_layers: int = NUM_VL_LAYERS):
        super().__init__()
        self.config = SimpleNamespace(image_token_id=IMAGE_TOKEN_ID, pad_token_id=0)
        self.embed_tokens = _DeterministicEmbed(hidden_size)
        self.model = nn.Module()
        self.model.visual = _DeterministicVisual(hidden_size)
        self.model.language_model = _DeterministicLM(num_layers)

    def get_input_embeddings(self):
        return self.embed_tokens


class _SeedableStubVLM(VlmBackbone):
    """Stub VLM whose hidden states derive deterministically from input_ids."""

    def __init__(self, hidden_size=HIDDEN, num_layers=NUM_VL_LAYERS, **_):
        super().__init__()
        self._hidden_size, self._num_layers = hidden_size, num_layers
        self.processor = _StubProcessor()
        self.vlm_model = _SeedableVLMModel(hidden_size, num_layers)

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


@pytest.fixture
def stub_vlm(monkeypatch):
    monkeypatch.setattr(
        "openwam.model.architectures.vla.base_vla.build_vlm_backbone",
        lambda name, **kwargs: _SeedableStubVLM(**kwargs),
    )


def _batch():
    torch.manual_seed(0)
    np.random.seed(0)
    return [
        {
            "video": [Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)) for _ in range(3)],
            "prompt": f"instruction {i}",
            "action": torch.randn(HORIZON + 2, ACTION_DIM),
            "action_mask": torch.ones(HORIZON + 2, dtype=torch.bool),
            "proprio": torch.randn(1, STATE_DIM),
            "proprio_mask": torch.ones(1, dtype=torch.bool),
            "video_mask": torch.ones(3, dtype=torch.bool),
        }
        for i in range(B)
    ]


def _cfg(variant: str) -> dict:
    return {
        "framework": "vla",
        "variant": variant,
        "repeated_diffusion_steps": 1,
        "obs_image_size": None,
        "action_head": {"action_dim": ACTION_DIM, "action_horizon": HORIZON, "state_dim": STATE_DIM},
        "vlm_backbone": {"name": "qwen3_vl_vla", "checkpoint_path": "/dummy"},
    }


def _loss_of(variant: str) -> torch.Tensor:
    from openwam.dataloader.utils.robot_data_adapter import collate_training_batch
    from openwam.model import build_architecture

    torch.manual_seed(42)
    arch = build_architecture("VLASystemArchitecture", _cfg(variant))
    arch._device = torch.device("cpu")
    arch._dtype = torch.float32
    inputs = arch.prepare_inputs(collate_training_batch(_batch()))
    return arch.compute_loss(**inputs, lambda_action=1.0)["loss"]


@pytest.mark.parametrize("variant", ["oftp", "pi", "groot"])
def test_variant_loss_matches_pin(stub_vlm, variant):
    loss = _loss_of(variant)
    assert loss.item() == pytest.approx(_PINNED_LOSSES[variant], rel=1e-6, abs=1e-6)


def test_registry_variants_all_resolve_to_vla_system_architecture():
    from types import SimpleNamespace

    from openwam.model import resolve_architecture_config

    for variant in ("oftp", "pi", "groot", "alondyaw"):
        cfg = SimpleNamespace(
            architecture={"name": "VLASystemArchitecture", "variant": variant, "action_head": {"action_dim": 7}},
            action_backbone=None, video_backbone=None,
            vlm_backbone={"name": "qwen3_vl_vla"},
        )
        resolved = resolve_architecture_config(cfg)
        assert resolved.registry_name == "VLASystemArchitecture"
        assert resolved.params["variant"] == variant


def test_connector_override_changes_conditioning(stub_vlm):
    """Explicit ``connector`` config wins over the preset — the composition
    knob that replaces subclass proliferation."""
    from openwam.model import build_architecture

    cfg = _cfg("groot")
    cfg["connector"] = "layerwise_hidden"  # override the groot preset
    arch = build_architecture("VLASystemArchitecture", cfg)
    assert type(arch.connector).__name__ == "LayerwiseHiddenConnector"
    assert arch.connector.num_layers == NUM_VL_LAYERS  # VLM-aligned at build
