"""Tests for OpenWAMTrainer: freeze strategy, loss computation, and training loop.

Uses mock pipeline and tiny architecture to avoid GPU / real weights dependency.
All tests run on CPU.
"""

import contextlib
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from openwam.model.architectures.dual_system import DualSystemCrossAttnArchitecture
from openwam.model.video_backbone.base import BlockLoopState, VideoBackbone
from openwam.train import openwam_trainer as trainer_module
from openwam.train.openwam_trainer import OpenWAMTrainer

# ---------------------------------------------------------------------------
# Mocks: lightweight stand-ins to avoid loading ~20GB of weights
# ---------------------------------------------------------------------------


class _MockScheduler:
    """Mock flow-match scheduler with timestep / sigma tables."""

    num_train_timesteps = 1000

    def __init__(self, num_timesteps=1000):
        self.timesteps = torch.linspace(0, 1, num_timesteps)
        self.sigmas = torch.linspace(1, 0, num_timesteps)
        self.linear_timesteps_weights = torch.ones(num_timesteps)

    def set_timesteps(self, n, **kwargs):
        self.timesteps = torch.linspace(0, 1, n)
        self.sigmas = torch.linspace(1, 0, n)
        self.linear_timesteps_weights = torch.ones(n)

    def add_noise(self, original, noise, sigma):
        return (1 - sigma) * original + sigma * noise

    def training_target(self, original, noise):
        return noise - original

    def training_weight(self, timestep_ids):
        return self.linear_timesteps_weights[timestep_ids]

    def flow_step(self, pred, sigma, sigma_next, sample):
        return sample + pred * (sigma_next - sigma)


class _MockVideoBackbone(VideoBackbone):
    """Minimal VideoBackbone implementing the ABC for tests."""

    def __init__(self, dim=64, num_layers=2, num_heads=4):
        super().__init__()
        self._dim = dim
        self._num_layers = num_layers
        self._num_heads = num_heads
        self._scheduler = _MockScheduler()
        self._dit = nn.Linear(dim, dim)
        self._vae = nn.Linear(4, 4)
        self._text_encoder = nn.Linear(4, 4)
        self._device = torch.device("cpu")
        self._dtype = torch.float32
        # ABC-property backings (mirror Wan native so legacy mask code stays
        # bit-for-bit identical).
        self._dit_patch_size = (1, 2, 2)
        self._temporal_compression, self._causal_temporal = 4, True
        self.last_injected = None
        self.last_extracted = None

    @classmethod
    def from_pretrained(cls, source, **kw):
        return cls()

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def num_heads(self) -> int:
        return self._num_heads

    @property
    def head_dim(self) -> int:
        return self._dim // self._num_heads

    @property
    def scheduler(self):
        return self._scheduler

    @property
    def submodule_names(self) -> list:
        return ["dit", "vae", "text_encoder"]

    @property
    def video_attention_mask_mode(self) -> str:
        return getattr(self, "_video_attention_mask_mode", "bidirectional")

    @video_attention_mask_mode.setter
    def video_attention_mask_mode(self, mode: str) -> None:
        self._video_attention_mask_mode = mode

    def build_video_to_video_mask(self, video_seq_len: int, video_tokens_per_frame: int, device: torch.device):
        if self.video_attention_mask_mode == "bidirectional":
            return torch.ones((video_seq_len, video_seq_len), dtype=torch.bool, device=device)
        if self.video_attention_mask_mode == "first_frame_causal":
            mask = torch.ones((video_seq_len, video_seq_len), dtype=torch.bool, device=device)
            first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
            mask[:first_frame_tokens, first_frame_tokens:] = False
            return mask
        raise ValueError(f"Unsupported mock video_attention_mask_mode '{self.video_attention_mask_mode}'")

    def prepare(self, **inputs) -> BlockLoopState:
        latents = inputs["latents"]
        B = latents.shape[0]
        # Derive (f, h, w) from latent dims so 3D RoPE can index correctly.
        f, h, w = (latents.shape[2], latents.shape[3], latents.shape[4]) if latents.ndim >= 5 else (1, 1, 1)
        num_tokens = f * h * w
        x = torch.randn(B, num_tokens, self._dim)
        # Per-token t_mod (B, T, 6, dim) mirrors Wan2.2-TI2V-5B's
        # ``seperated_timestep=True + fuse_vae_embedding_in_latents=True`` mode,
        # which is what production runs and what SingleSystem's forward
        # fail-fast enforces.
        t_mod = torch.zeros(B, num_tokens, 6, self._dim)
        freq_dim = self._dim // 2
        freqs = torch.polar(torch.ones(num_tokens, 1, freq_dim), torch.zeros(num_tokens, 1, freq_dim))
        context = torch.randn(B, 4, self._dim)
        context_mask = torch.ones(B, 4, dtype=torch.bool)
        return BlockLoopState(
            hidden_states=x,
            time_mod=t_mod,
            rope_freqs=freqs,
            context=context,
            context_mask=context_mask,
            grid_frames=f,
            grid_height=h,
            grid_width=w,
            extras={},
        )

    def run_block(self, block_id: int, state: BlockLoopState) -> BlockLoopState:
        return state

    def pre_attn_at_layer(self, layer_id: int, state: BlockLoopState):
        """Tiny pre-attn split for split-attention path testing.

        Returns x as q/k/v (no projection, no RoPE) so the MoT driver can
        exercise concat/split shape handling end-to-end. ``post_state`` carries
        the residual and a no-op modulation that ``post_attn_at_layer`` consumes.
        """
        residual = state.hidden_states
        post_state = {"residual": residual}
        return residual, residual, residual, post_state

    def post_attn_at_layer(self, layer_id: int, state: BlockLoopState, attn_out, post_state: dict) -> BlockLoopState:
        """Trivial post-attn: residual + attn_out so the driver round-trips.

        No cross-attn, no FFN, no VACE residuals — those are the real
        backbone's responsibility and aren't exercised by the trainer mock.
        """
        state.hidden_states = post_state["residual"] + attn_out
        return state

    def finalize(self, state: BlockLoopState):
        B = state.hidden_states.shape[0]
        return torch.randn(B, 16, 3, 8, 8)

    def inject_action_tokens(self, state, action_tokens, n_action, *, timestep=None):
        state.hidden_states = torch.cat([state.hidden_states, action_tokens.to(state.hidden_states.dtype)], dim=1)
        return state

    def inject_shared_tokens(
        self,
        state,
        action_tokens,
        n_action,
        *,
        state_tokens=None,
        n_state=0,
        timestep=None,
    ):
        self.last_injected = {"n_action": int(n_action), "n_state": int(n_state)}
        pieces = []
        if n_action:
            pieces.append(action_tokens.to(state.hidden_states.dtype))
        if n_state:
            pieces.append(state_tokens.to(state.hidden_states.dtype))
        state.hidden_states = torch.cat([state.hidden_states, *pieces], dim=1)
        return state

    def extract_action_tokens(self, state, n_action):
        n_video = state.hidden_states.shape[1] - n_action
        action_tokens = state.hidden_states[:, n_video:, :]
        state.hidden_states = state.hidden_states[:, :n_video, :]
        return state, action_tokens

    def extract_shared_tokens(self, state, n_action, *, n_state=0):
        self.last_extracted = {"n_action": int(n_action), "n_state": int(n_state)}
        n_tail = n_action + n_state
        n_video = state.hidden_states.shape[1] - n_tail
        action_tokens = state.hidden_states[:, n_video : n_video + n_action, :]
        state.hidden_states = state.hidden_states[:, :n_video, :]
        return state, action_tokens

    def preprocess_input_for_train(self, *, frames=None, text=None, **kw):
        # ``first_frame_latents`` puts the test on the Wan TI2V path
        # (latent[0] = conditioning, loss + mask both skip it).
        return {
            "input_latents": torch.randn(1, 16, 3, 8, 8),
            "context": torch.randn(1, 4, self._dim),
            "context_mask": torch.ones(1, 4, dtype=torch.bool),
            "seq_lens": torch.ones(1, dtype=torch.long),
            "first_frame_latents": torch.zeros(1, 16, 1, 8, 8),
        }

    def get_submodule(self, name):
        return getattr(self, f"_{name}", None)

    def set_submodule(self, name, module):
        setattr(self, f"_{name}", module)

    def decode_video(self, latents, *, tiled=True):
        return []

    def set_dtype_device(self, dtype, device):
        pass


class _MockScheduler:
    """Minimal scheduler mock for loss tests."""

    num_train_timesteps = 1000

    def __init__(self, n=1000):
        self.timesteps = torch.linspace(1, 0, n)
        self.sigmas = torch.linspace(1, 0, n)
        self.linear_timesteps_weights = torch.ones(n)

    def set_timesteps(self, n, **kwargs):
        self.timesteps = torch.linspace(1, 0, n)
        self.sigmas = torch.linspace(1, 0, n)
        self.linear_timesteps_weights = torch.ones(n)

    def add_noise(self, original, noise, sigma):
        return (1 - sigma) * original + sigma * noise

    def training_target(self, original, noise):
        return noise - original

    def training_weight(self, timestep_ids):
        return self.linear_timesteps_weights[timestep_ids]

    def flow_step(self, pred, sigma, sigma_next, sample):
        return sample + pred * (sigma_next - sigma)


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

_TINY_ARCH_CFG = {
    "framework": "dual_system",
    "variant": "joint_cross_attn",
    "detach_bridge": False,
    "action_dim": 7,
    "dim": 64,
    "ffn_dim": 128,
    "num_heads": 2,
    "num_layers": 2,
    "video_dim": 64,
    "text_dim": 64,
    "bridge_layers": (0, 1),
}


def _make_tiny_arch():
    arch = DualSystemCrossAttnArchitecture(cfg=_TINY_ARCH_CFG)
    arch.video_backbone = _MockVideoBackbone(dim=64, num_layers=2)
    arch._device = torch.device("cpu")
    arch._dtype = torch.float32
    return arch


def _make_fake_loss_inputs(B=1, action_dim=7, T_action=5, video_dim=64):
    """Build the minimal dict that architecture.compute_loss expects."""
    C, T, H, W = 16, 3, 8, 8
    return {
        "input_latents": torch.randn(B, C, T, H, W),
        "latents": None,
        "height": H * 8,
        "width": W * 8,
        "num_frames": 9,
        "tiled": False,
        "use_gradient_checkpointing": False,
        "use_gradient_checkpointing_offload": False,
        "max_timestep_boundary": 1.0,
        "min_timestep_boundary": 0.0,
    }


def test_resolve_architecture_config_merges_action_backbone_fields():
    from types import SimpleNamespace

    from openwam.model import resolve_architecture_config

    model_cfg = SimpleNamespace(
        architecture={
            "name": "DualSystemCrossAttnArchitecture",
            "detach_bridge": False,
            "action_dim": 7,
        },
        action_backbone={"dim": 64, "ffn_dim": 128, "num_heads": 2},
    )
    resolved = resolve_architecture_config(model_cfg, video_dim=64, num_dit_layers=12)

    assert resolved.registry_name == "DualSystemCrossAttnArchitecture"
    assert resolved.params["dim"] == 64
    assert resolved.params["ffn_dim"] == 128
    assert resolved.params["num_heads"] == 2
    assert resolved.params["video_dim"] == 64


# ---------------------------------------------------------------------------
# Tests: Loss computation (single and multi-batch)
# ---------------------------------------------------------------------------


def test_single_batch_loss():
    """B=1: architecture.compute_loss produces valid scalar losses."""
    arch = _make_tiny_arch()
    arch.action_backbone.scheduler = _MockScheduler()

    B, T_action, action_dim = 1, 5, 7
    action_data = torch.randn(B, T_action, action_dim)
    inputs = _make_fake_loss_inputs(B=B, action_dim=action_dim, T_action=T_action)

    result = arch.compute_loss(
        **inputs,
        actions=action_data,
    )

    assert "loss" in result
    assert "loss_video" in result
    assert "loss_action" in result
    assert result["loss"].shape == ()
    assert result["loss"].item() > 0
    assert result["loss_video"].item() >= 0
    assert result["loss_action"].item() >= 0


def test_multi_batch_loss():
    """B=2: architecture.compute_loss produces valid scalar losses with batched input."""
    arch = _make_tiny_arch()
    arch.action_backbone.scheduler = _MockScheduler()

    B, T_action, action_dim = 2, 5, 7
    action_data = torch.randn(B, T_action, action_dim)
    inputs = _make_fake_loss_inputs(B=B, action_dim=action_dim, T_action=T_action)

    result = arch.compute_loss(
        **inputs,
        actions=action_data,
    )

    assert result["loss"].shape == ()
    assert result["loss"].item() > 0


def test_video_only_loss():
    """lambda_action=0: only video loss is computed."""
    arch = _make_tiny_arch()
    arch.action_backbone.scheduler = _MockScheduler()

    B = 1
    inputs = _make_fake_loss_inputs(B=B)

    result = arch.compute_loss(
        **inputs,
        actions=None,
        lambda_video=1.0,
        lambda_action=0.0,
    )

    assert result["loss"].item() > 0
    assert result["loss_action"].item() == 0.0


def test_loss_backward():
    """Loss should be differentiable and backward should succeed."""
    arch = _make_tiny_arch()
    arch.train()
    arch.action_backbone.scheduler = _MockScheduler()

    B, T_action, action_dim = 1, 5, 7
    action_data = torch.randn(B, T_action, action_dim)
    inputs = _make_fake_loss_inputs(B=B)

    result = arch.compute_loss(
        **inputs,
        actions=action_data,
    )

    result["loss"].backward()

    has_grad = any(p.grad is not None for p in arch.action_backbone.parameters())
    assert has_grad, "ActionDiT should have gradients after backward"


# ---------------------------------------------------------------------------
# Tests: Training loop with mock components
# ---------------------------------------------------------------------------


def test_training_step():
    """Run 3 optimizer steps: loss should decrease or remain stable."""
    arch = _make_tiny_arch()
    arch.train()
    arch.action_backbone.scheduler = _MockScheduler()

    optimizer = torch.optim.Adam(arch.parameters(), lr=1e-3)

    losses = []
    for step in range(3):
        B, T_action, action_dim = 1, 5, 7
        action_data = torch.randn(B, T_action, action_dim)
        inputs = _make_fake_loss_inputs(B=B)

        result = arch.compute_loss(
            **inputs,
            actions=action_data,
        )

        optimizer.zero_grad()
        result["loss"].backward()
        optimizer.step()
        losses.append(result["loss"].item())

    # All losses should be finite positive
    assert all(loss > 0 for loss in losses)
    assert all(torch.isfinite(torch.tensor(loss)) for loss in losses)


# ---------------------------------------------------------------------------
# Tests: Checkpointing (save / load / manage)
# ---------------------------------------------------------------------------


def test_save_load_checkpoint():
    """Save and load checkpoint via architecture; verify weights match."""
    arch = _make_tiny_arch()

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = str(Path(tmpdir) / "test_ckpt.safetensors")
        arch.save_checkpoint(ckpt_path)
        assert Path(ckpt_path).exists()

        # Load into fresh model
        arch2 = _make_tiny_arch()
        arch2.load_checkpoint(ckpt_path)

        # Verify action_dit weights match
        for (k1, v1), (k2, v2) in zip(
            arch.action_backbone.state_dict().items(),
            arch2.action_backbone.state_dict().items(),
        ):
            assert k1 == k2
            assert torch.equal(v1, v2), f"Weight mismatch for {k1}"


def test_save_checkpoint_includes_vlm_backbone():
    """Architecture save_checkpoint must persist vlm_backbone params inside the unified safetensors."""
    from openwam.model.architectures.base import BaseWAMArchitecture

    class _VLMArch(BaseWAMArchitecture):
        def __init__(self):
            super().__init__(cfg=None)
            self.action_head = nn.Linear(16, 8)
            self.vlm_backbone = nn.Linear(16, 32)

        def forward(self, *args, **kwargs):  # pragma: no cover
            raise NotImplementedError

    arch = _VLMArch()
    with torch.no_grad():
        arch.action_head.weight.copy_(torch.randn_like(arch.action_head.weight))
        arch.vlm_backbone.weight.copy_(torch.randn_like(arch.vlm_backbone.weight))

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = str(Path(tmpdir) / "vlm_ckpt.safetensors")
        arch.save_checkpoint(ckpt_path)

        from safetensors.torch import load_file

        saved = load_file(ckpt_path)
        assert any(k.startswith("vlm_backbone.") for k in saved), "vlm_backbone params should be saved in unified ckpt"
        assert any(k.startswith("action_head.") for k in saved), "non-VLM params should be saved"
        assert not (Path(tmpdir) / "vlm_backbone").exists(), "separate vlm_backbone weights dir must not be created"

        reloaded = _VLMArch()
        reloaded.load_checkpoint(ckpt_path)
        assert torch.equal(reloaded.action_head.weight, arch.action_head.weight)
        assert torch.equal(reloaded.vlm_backbone.weight, arch.vlm_backbone.weight)


def test_load_checkpoint_logs_full_missing_and_unexpected(caplog):
    """load_checkpoint must log full missing and unexpected key lists and enforce strict=True."""
    import logging
    from openwam.model.architectures.base import BaseWAMArchitecture

    class _SrcArch(BaseWAMArchitecture):
        def __init__(self):
            super().__init__(cfg=None)
            self.action_head = nn.Linear(16, 8)
            self.extra_head = nn.Linear(8, 4)

        def forward(self, *args, **kwargs):  # pragma: no cover
            raise NotImplementedError

    class _DstArch(BaseWAMArchitecture):
        def __init__(self):
            super().__init__(cfg=None)
            self.action_head = nn.Linear(16, 8)
            self.missing_head = nn.Linear(8, 4)

        def forward(self, *args, **kwargs):  # pragma: no cover
            raise NotImplementedError

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = str(Path(tmpdir) / "mismatch.safetensors")
        _SrcArch().save_checkpoint(ckpt_path)

        dst = _DstArch()
        with caplog.at_level(logging.WARNING, logger="openwam.model.architectures.base"):
            dst.load_checkpoint(ckpt_path, strict=False)
        log_text = "\n".join(r.message for r in caplog.records)
        assert "missing_head.weight" in log_text
        assert "missing_head.bias" in log_text
        assert "extra_head.weight" in log_text
        assert "extra_head.bias" in log_text

        with pytest.raises(RuntimeError, match="Strict load failed"):
            dst.load_checkpoint(ckpt_path, strict=True)


def test_manage_checkpoints():
    """manage_checkpoints should keep only the latest K files."""
    from openwam.train.utils.checkpointing import manage_checkpoints

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create 5 fake checkpoints
        for i in range(1, 6):
            path = Path(tmpdir) / f"checkpoint_step_{i * 100}.safetensors"
            path.write_text("fake")

        manage_checkpoints(tmpdir, keep_last_k=2)

        remaining = sorted(Path(tmpdir).glob("checkpoint_step_*"))
        assert len(remaining) == 2
        names = [r.name for r in remaining]
        assert "checkpoint_step_400.safetensors" in names
        assert "checkpoint_step_500.safetensors" in names


# ---------------------------------------------------------------------------
# Tests: Mask downsampling utility
# ---------------------------------------------------------------------------


def test_downsample_video_mask():
    """Verify the frame → latent mask downsampling logic."""
    from openwam.model.architectures.utils.common import (
        downsample_video_mask_to_latent as _downsample_video_mask_to_latent,
    )

    # 9 frames: frame 0 excluded, frames 1-8 grouped by 4
    # All valid (is_pad=False) → all latent steps valid
    video_is_pad = torch.zeros(9, dtype=torch.bool)
    latent_mask = _downsample_video_mask_to_latent(video_is_pad)
    assert latent_mask.shape[0] == 2  # (9-1)/4 = 2
    assert not latent_mask.any()

    # Last 4 frames padded → second latent step padded
    video_is_pad = torch.tensor([False, False, False, False, False, True, True, True, True])
    latent_mask = _downsample_video_mask_to_latent(video_is_pad)
    assert latent_mask.shape[0] == 2
    assert not latent_mask[0]  # frames 1-4 valid
    assert latent_mask[1]  # frames 5-8 all padded


# ==== from test_prepare_accelerate_unwrap.py ====
# Regression test for the multi-GPU (DDP) crash in ``prepare_accelerate``.
#
# After ``accelerator.prepare(...)`` the trainer's ``self.architecture`` is the
# *wrapped* handle. Architecture-level helpers (``set_dtype_device`` /
# ``move_frozen_to_device``) must be invoked on the UNDERLYING module:
#
# * ``DeepSpeedEngine.__getattr__`` forwards unknown attributes to the inner
#   module, so the DeepSpeed path happened to work even when the helpers were
#   called on the wrapper.
# * ``torch.nn.parallel.DistributedDataParallel`` does NOT forward arbitrary
#   attributes, so under a hypothetical plain-DDP accelerator with
#   ``world_size > 1`` the wrapper has no ``set_dtype_device`` and the call
#   raised ``AttributeError`` at startup.
#
# Single-GPU never exposed this: Accelerate adds no DDP wrapper at
# ``world_size == 1``, so ``self.architecture`` stayed the bare module.
#
# The fix routes the helper calls through ``accelerator.unwrap_model(...)``,
# which returns the inner module for both backends (and is a no-op single-GPU).
# These tests exercise the fix on CPU without any real Accelerator/DDP.


class _FakeArch:
    """Stand-in for a WAM architecture: records the helper calls."""

    def __init__(self):
        self.dtype = torch.float32
        self.set_dtype_device_calls = []
        self.move_frozen_calls = []

    def set_dtype_device(self, dtype, device):
        self.set_dtype_device_calls.append((dtype, device))

    def move_frozen_to_device(self, device):
        self.move_frozen_calls.append(device)


class _DDPLikeWrapper:
    """Mimics ``DistributedDataParallel``: holds ``.module`` but does NOT
    forward arbitrary attribute lookups to it. Accessing ``set_dtype_device``
    therefore raises ``AttributeError`` — the exact multi-GPU failure mode."""

    def __init__(self, module):
        self.module = module


class _FakeAccelerator:
    """Minimal Accelerator: ``prepare`` wraps the model (as DDP would for
    ``world_size > 1``); ``unwrap_model`` returns the inner module."""

    def __init__(self, wrap):
        self._wrap = wrap
        self.device = torch.device("cpu")

    def prepare(self, *args):
        model, *rest = args
        wrapped = _DDPLikeWrapper(model) if self._wrap else model
        return (wrapped, *rest)

    def unwrap_model(self, model):
        return model.module if isinstance(model, _DDPLikeWrapper) else model


def _make_trainer(*, wrap):
    """Build a trainer with only the fields ``prepare_accelerate`` touches,
    bypassing the heavy ``__init__`` (no cfg / weights / dataset needed)."""
    trainer = OpenWAMTrainer.__new__(OpenWAMTrainer)
    trainer.architecture = _FakeArch()
    trainer.accelerator = _FakeAccelerator(wrap=wrap)
    return trainer


@pytest.mark.parametrize("wrap", [True, False], ids=["multi_gpu_ddp", "single_gpu"])
def test_prepare_accelerate_drives_unwrapped_module(wrap):
    """The helpers land on the underlying module for both the DDP-wrapped
    (multi-GPU) and bare (single-GPU) cases, and never crash."""
    trainer = _make_trainer(wrap=wrap)
    arch = trainer.architecture  # underlying module, before prepare wraps it

    optimizer, dataloader, scheduler = object(), object(), None
    trainer.prepare_accelerate(optimizer, dataloader, scheduler)

    # set_dtype_device / move_frozen_to_device ran on the real module, on device.
    assert arch.set_dtype_device_calls == [(torch.float32, torch.device("cpu"))]
    assert arch.move_frozen_calls == [torch.device("cpu")]

    # The loop still drives the *wrapped* handle for forward/backward.
    if wrap:
        assert isinstance(trainer.architecture, _DDPLikeWrapper)
        assert trainer.architecture.module is arch


def test_ddp_wrapper_would_crash_without_unwrap():
    """Pins the failure mode the fix addresses: a DDP-style wrapper does not
    forward ``set_dtype_device``, so calling it on the wrapper raises. This is
    what ``prepare_accelerate`` used to do on the multi-GPU no-DeepSpeed path."""
    wrapper = _DDPLikeWrapper(_FakeArch())
    with pytest.raises(AttributeError):
        wrapper.set_dtype_device(torch.float32, torch.device("cpu"))


# ==== train() stop modes: epoch-based vs iter-based ====
# The two loops live inside train(), so they are exercised through it with every
# dependency stubbed: only the stop-mode dispatch and the loop control matter.


class _LoopAccelerator:
    """Minimal Accelerator for the train() loop: no device / distributed work."""

    num_processes = 1
    process_index = 0
    is_main_process = True
    sync_gradients = True

    def accumulate(self, model):
        return contextlib.nullcontext()

    def backward(self, loss):
        pass


class _LoopOptimizer:
    def __init__(self):
        self.param_groups = [{"params": [], "lr": 1e-4}]

    def step(self):
        pass

    def zero_grad(self):
        pass


def _loop_trainer(monkeypatch, tmp_path, *, num_epochs, max_steps, batches_per_epoch, debug=False):
    """Trainer shell whose ``train()`` runs against stubs; returns ``(trainer, calls)``.

    ``calls`` records ``(epoch, global_step)`` for every logged micro-step.
    """
    trainer = OpenWAMTrainer.__new__(OpenWAMTrainer)
    trainer.cfg = SimpleNamespace(
        training=SimpleNamespace(
            num_epochs=num_epochs,
            max_steps=max_steps,
            debug=debug,
            batch_size=2,
            gradient_accumulation_steps=1,
            max_grad_norm=None,
            save_steps=None,
            keep_last_k_ckpts=1,
            save_full_states_for_resume=False,
            resume_ckpt_path=None,
        )
    )
    trainer.dataset = None
    trainer.architecture = object()
    trainer.accelerator = _LoopAccelerator()
    trainer._active_sampler = None
    trainer._run_seed = None
    trainer.build_optimizer = lambda: _LoopOptimizer()
    trainer.build_dataloader = lambda batch_size: list(range(batches_per_epoch))
    trainer.build_lr_scheduler = lambda optimizer, total_opt_steps, debug=False: None
    trainer.setup_output_dir = lambda debug, resume_path: (str(tmp_path), None)
    trainer.prepare_accelerate = lambda optimizer, dataloader, scheduler: (optimizer, dataloader, scheduler)
    trainer.compute_loss = lambda batch: {
        "total": torch.tensor(1.0),
        "video": torch.tensor(0.0),
        "action": torch.tensor(0.0),
    }
    calls = []
    trainer.log_step = lambda **kwargs: calls.append((kwargs["epoch"], kwargs["global_step"]))
    trainer.finish_training = lambda *args, **kwargs: None

    monkeypatch.setattr(trainer_module, "reduce_step_metrics", lambda *args, **kwargs: {})
    monkeypatch.setattr(trainer_module, "init_visualizer", lambda cfg, output_path: None)
    monkeypatch.setattr(trainer_module, "save_weights", lambda *args, **kwargs: None)
    monkeypatch.setattr(trainer_module, "manage_checkpoints", lambda *args, **kwargs: None)
    return trainer, calls


def test_train_rejects_both_horizons(monkeypatch, tmp_path):
    trainer, _ = _loop_trainer(monkeypatch, tmp_path, num_epochs=5, max_steps=100, batches_per_epoch=2)
    with pytest.raises(ValueError, match="mutually exclusive"):
        trainer.train()


def test_train_rejects_no_horizon(monkeypatch, tmp_path):
    trainer, _ = _loop_trainer(monkeypatch, tmp_path, num_epochs=None, max_steps=None, batches_per_epoch=2)
    with pytest.raises(ValueError, match="both unset"):
        trainer.train()


def test_train_epoch_mode_runs_every_epoch(monkeypatch, tmp_path):
    """Epoch-based: exactly ``num_epochs`` passes, no step cap."""
    trainer, calls = _loop_trainer(monkeypatch, tmp_path, num_epochs=2, max_steps=None, batches_per_epoch=3)

    trainer.train()

    assert [epoch for epoch, _ in calls] == [0, 0, 0, 1, 1, 1]


def test_train_step_mode_restarts_loader_until_max_steps(monkeypatch, tmp_path):
    """Iter-based: restart the loader until ``global_step`` reaches ``max_steps``."""
    trainer, calls = _loop_trainer(monkeypatch, tmp_path, num_epochs=None, max_steps=4, batches_per_epoch=3)

    trainer.train()

    assert [epoch for epoch, _ in calls] == [0, 0, 0, 1]
    assert calls[-1][1] == 4


def test_train_step_mode_raises_when_epoch_yields_no_batches(monkeypatch, tmp_path):
    """An exhausted sampler plan must fail loudly instead of spinning forever."""
    trainer, calls = _loop_trainer(monkeypatch, tmp_path, num_epochs=None, max_steps=4, batches_per_epoch=0)

    with pytest.raises(RuntimeError, match="yielded no batches"):
        trainer.train()

    assert calls == []


def test_train_debug_without_horizon_runs_20_steps(monkeypatch, tmp_path):
    """Debug with no explicit horizon falls back to a 20-step iter-based run."""
    trainer, calls = _loop_trainer(
        monkeypatch, tmp_path, num_epochs=None, max_steps=None, batches_per_epoch=5, debug=True
    )

    trainer.train()

    assert len(calls) == 20


@pytest.mark.parametrize("no_grad_cfg,expected_arg", [(None, None), (["a"], ["a"]), ([], [])])
def test_trainer_wires_freeze_and_no_grad_config(monkeypatch, no_grad_cfg, expected_arg):
    """``OpenWAMTrainer.__init__`` wires both ``model.freeze`` and ``model.no_grad``
    (``None`` = auto-analyze, list = explicit paths, ``[]`` = disabled)."""
    from omegaconf import OmegaConf

    from openwam.model.architectures.base import BaseArchitecture

    class _StubArch(BaseArchitecture):
        def __init__(self):
            super().__init__(cfg=None)
            self.a = nn.Linear(4, 4)
            self.b = nn.Linear(4, 4)
            self.top_param = nn.Parameter(torch.randn(1, 4))

        def forward(self, *args, **kwargs):
            raise NotImplementedError

        def generate(self, *args, **kwargs):
            raise NotImplementedError

    built = _StubArch()
    seen_calls = {}
    orig_freeze = built.freeze_modules
    orig_no_grad = built.wrap_frozen_in_no_grad

    def _spy_freeze(names):
        seen_calls["freeze"] = list(names)
        return orig_freeze(names)

    def _spy_no_grad(names=None):
        seen_calls["no_grad"] = None if names is None else list(names)
        return orig_no_grad(names)

    built.freeze_modules = _spy_freeze
    built.wrap_frozen_in_no_grad = _spy_no_grad

    monkeypatch.setattr(
        "openwam.model.resolve_architecture_config",
        lambda m: SimpleNamespace(registry_name="Stub", params={}),
    )
    monkeypatch.setattr("openwam.model.build_architecture", lambda name, params: built)

    cfg = OmegaConf.create({
        "model": {"freeze": ["a", "top_param"], "no_grad": no_grad_cfg},
        "training": {
            "lambda_video": 1.0,
            "lambda_action": 1.0,
            "use_gradient_checkpointing": False,
            "use_gradient_checkpointing_offload": False,
            "max_timestep_boundary": 1.0,
            "min_timestep_boundary": 0.0,
        },
        "project": {"seed": None},
    })

    OpenWAMTrainer(cfg, accelerator=None, dataset=None)
    assert seen_calls == {"freeze": ["a", "top_param"], "no_grad": expected_arg}
    assert not any(p.requires_grad for p in built.a.parameters())
    assert built.top_param.requires_grad is False
    assert all(p.requires_grad for p in built.b.parameters())


@pytest.mark.parametrize("adam_foreach,expected", [(None, None), (False, False), (True, True)])
def test_build_optimizer_passes_foreach_and_betas(adam_foreach, expected):
    """``adam_foreach: false`` disables AdamW's multi-tensor scratch peak; ``None`` leaves PyTorch default."""
    from openwam.model.architectures.base import BaseArchitecture

    class _StubArch(BaseArchitecture):
        def __init__(self):
            super().__init__(cfg=None)
            self.action_backbone = nn.Linear(4, 4)
            self.trajectory_embed = nn.Parameter(torch.randn(1, 4))

        def forward(self, *args, **kwargs):
            raise NotImplementedError

        def generate(self, *args, **kwargs):
            raise NotImplementedError

    trainer = OpenWAMTrainer.__new__(OpenWAMTrainer)
    trainer.architecture = _StubArch()
    trainer.cfg = SimpleNamespace(
        model=SimpleNamespace(freeze=[]),
        training=SimpleNamespace(
            learning_rate=5e-5,
            action_lr=1e-4,
            video_lr=None,
            weight_decay=0.01,
            adam_betas=[0.9, 0.95],
            adam_foreach=adam_foreach,
        ),
    )

    opt = trainer.build_optimizer()
    assert isinstance(opt, torch.optim.AdamW)
    assert opt.defaults["betas"] == (0.9, 0.95)
    assert opt.defaults["foreach"] is expected
    assert {g["lr"] for g in opt.param_groups} == {5e-5, 1e-4}


@pytest.mark.parametrize("plain_fp32,expected_dtype", [(True, torch.float32), (False, torch.bfloat16)])
def test_prepare_accelerate_respects_plain_fp32_params(plain_fp32, expected_dtype):
    """``plain_fp32_params=False`` keeps trainable bf16 params in bf16 under plain Accelerate."""

    class _MixedPrecAccelerator:
        device = SimpleNamespace(type="cuda")
        mixed_precision = "bf16"
        state = SimpleNamespace(deepspeed_plugin=None)

        def prepare(self, *args):
            return args

        def unwrap_model(self, model):
            return model

    class _Bf16Arch(nn.Module):
        dtype = torch.bfloat16

        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16))

        def set_dtype_device(self, dtype, device):
            self.w.data = self.w.data.to(dtype=dtype)

        def move_frozen_to_device(self, device):
            pass

    trainer = OpenWAMTrainer.__new__(OpenWAMTrainer)
    trainer.architecture = _Bf16Arch()
    trainer.accelerator = _MixedPrecAccelerator()
    trainer.cfg = SimpleNamespace(training=SimpleNamespace(plain_fp32_params=plain_fp32))

    trainer.prepare_accelerate(object(), object(), None)
    assert trainer.architecture.w.dtype == expected_dtype


def test_train_enters_train_mode_before_first_step(monkeypatch, tmp_path):
    """HF ``from_pretrained`` backbones start in ``.eval()``; ``train()`` must
    call ``architecture.train()`` so gradient checkpointing & dropout activate."""
    trainer, _ = _loop_trainer(monkeypatch, tmp_path, num_epochs=None, max_steps=1, batches_per_epoch=2)
    arch = nn.Sequential(nn.Linear(4, 4)).eval()
    assert arch[0].training is False
    trainer.architecture = arch

    seen_training = []

    def _check_mode(batch):
        seen_training.append(arch[0].training)
        return {"total": torch.tensor(1.0), "video": torch.tensor(0.0), "action": torch.tensor(0.0)}

    trainer.compute_loss = _check_mode
    trainer.train()

    assert seen_training == [True]


def test_build_architecture_from_ckpt_dir_redirects_vlm_backbone(monkeypatch, tmp_path):
    """When ``<ckpt_dir>/vlm_backbone`` exists, ``build_architecture_from_ckpt_dir``
    loads VLM weights from it instead of the external ``checkpoint_path``."""
    from omegaconf import OmegaConf

    import openwam.train.utils.ckpt_model_loader as cml

    ckpt_dir = tmp_path / "run_0"
    (ckpt_dir / "vlm_backbone").mkdir(parents=True)
    (ckpt_dir / "config.yaml").write_text(
        OmegaConf.to_yaml(
            {
                "model": {
                    "architecture": {"name": "VLASystemArchitecture", "variant": "alondyaw"},
                    "vlm_backbone": {"name": "qwen3_vl_vla", "checkpoint_path": "models/Qwen3-VL-2B-Instruct"},
                    "action_head": {"action_model_type": "AlonDyawLightning"},
                }
            }
        )
    )

    captured = {}

    class _StubArch(nn.Module):
        def load_checkpoint(self, path):
            captured["weights"] = path

    monkeypatch.setattr(cml, "find_latest_weights", lambda d: str(ckpt_dir / "checkpoint_step_10.safetensors"))
    monkeypatch.setattr(
        "openwam.model.build_architecture",
        lambda name, params: captured.update({"name": name, "params": params}) or _StubArch(),
    )

    live_cfg = OmegaConf.create(
        {
            "model": {
                "architecture": {"name": "VLASystemArchitecture", "variant": "alondyaw"},
                "vlm_backbone": {"name": "qwen3_vl_vla", "checkpoint_path": "models/Qwen3-VL-2B-Instruct"},
            }
        }
    )
    cml.build_architecture_from_ckpt_dir(str(ckpt_dir), weights_required=True, override_cfg=live_cfg)

    assert captured["params"]["vlm_backbone"]["checkpoint_path"] == str(ckpt_dir / "vlm_backbone")
    assert captured["params"]["vlm_backbone"]["load_pretrained"] is False


def test_qwen_vlm_save_deploy_assets_saves_only_config_and_processor(tmp_path):
    """save_deploy_assets must save config/processor into vlm_backbone/ with zero weight files."""
    from types import SimpleNamespace
    from openwam.model.vlm_backbone.qwen_vl_base_backbone import QwenBaseVLMBackbone

    calls = []

    class _DummyConfig:
        def save_pretrained(self, dest):
            Path(dest, "config.json").write_text("{}")
            calls.append(("config", dest))

    class _DummyProcessor:
        def save_pretrained(self, dest):
            Path(dest, "tokenizer.json").write_text("{}")
            calls.append(("processor", dest))

    class _ConcreteQwen(QwenBaseVLMBackbone):
        def _build_vlm_model(self, **kwargs):
            return nn.Identity()

    stub = _ConcreteQwen.__new__(_ConcreteQwen)
    nn.Module.__init__(stub)
    stub.vlm_model = SimpleNamespace(config=_DummyConfig())
    stub.processor = _DummyProcessor()
    stub._checkpoint_path = "/nonexistent/pretrained"

    stub.save_deploy_assets(str(tmp_path), cfg=None)
    vlm_dir = tmp_path / "vlm_backbone"
    assert (vlm_dir / "config.json").is_file()
    assert (vlm_dir / "tokenizer.json").is_file()
    assert not list(vlm_dir.glob("*.safetensors"))
    assert not list(vlm_dir.glob("*.bin"))
    assert len(calls) == 2

    with pytest.raises(ValueError, match="requires checkpoint_path"):
        _ConcreteQwen(checkpoint_path=None, load_pretrained=False)
