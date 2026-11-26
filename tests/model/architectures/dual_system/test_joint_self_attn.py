"""``prepare_inputs`` collects per-sample ``proprio_mask`` alongside ``proprio``.

The full ``prepare_inputs`` flow runs through ``video_backbone.preprocess_input_for_train_from_batch``
(real VAE / text encoder), which we don't want to spin up in a unit test.
We test the proprio_mask bridging on the contract batch path by stubbing the
backbone's tensor entry, keeping the rest of the path real.

Per-sample mask *reconciliation* (1-D/2-D promotion, mixed presence) is owned
by ``contracts/collate.py`` since the dict path retired — these fixtures
assemble contract batches directly, so the model-side bridge sees
already-reconciled tensors.
"""

from __future__ import annotations

import pytest
import torch

from openwam.contracts.data_contract import ModelInputBatch
from openwam.model.architectures.dual_system.joint_self_attn import (
    DualSystemSelfAttnArchitecture,
)


class _EmptyVideoBackbone:
    """Tensor-entry stub: prepare_inputs only needs the mask/proprio bridges."""

    needs_first_frame_skip = False
    temporal_compression = 4

    def preprocess_input_for_train_from_batch(self, **kw):
        return {}


def _make_stub_arch(stub_cls, *, state_dim: int = 20, text_dim: int = 16):
    arch = stub_cls(state_dim=state_dim, text_dim=text_dim)
    arch.video_backbone = _EmptyVideoBackbone()
    return arch


def _contract_batch(proprios, masks, state_dim: int = 20) -> ModelInputBatch:
    """Assemble synthetic proprio rows into a contract batch (the adapter's
    field mapping, inlined — these fixtures predate the adapter)."""
    b = len(proprios)
    return ModelInputBatch(
        pixel_values=torch.zeros(b, 1, 3, 8, 8),
        prompt=[""] * b,
        ego_state_tensor=torch.stack(proprios),  # [B, 1, D]
        ego_state_mask=torch.stack(masks),  # [B, 1]
        gt_trajectory_norm=torch.zeros(b, 2, state_dim),
    )


class _StubArch(DualSystemSelfAttnArchitecture):
    """Architecture stub: just enough state for ``prepare_inputs`` proprio/mask paths."""

    def __init__(self, *, state_dim: int = 20, text_dim: int = 16):
        super().__init__(None)
        self._device = torch.device("cpu")
        self._dtype = torch.float32
        self._init_proprio_context(
            {
                "use_proprioception": True,
                "state_dim": state_dim,
                "text_dim": text_dim,
            },
            text_dim=text_dim,
        )
        self._use_gradient_checkpointing = False
        self._use_gradient_checkpointing_offload = False
        self._max_timestep_boundary = 1.0
        self._min_timestep_boundary = 0.0


def test_collect_proprio_mask_from_samples():
    """Every sample carries proprio_mask -> inputs['proprio_mask'] shape (B, 1)."""
    arch = _make_stub_arch(_StubArch, state_dim=20, text_dim=16)
    batch = _contract_batch(
        [torch.zeros(1, 20), torch.zeros(1, 20), torch.zeros(1, 20)],
        [
            torch.ones(1, dtype=torch.bool),
            torch.zeros(1, dtype=torch.bool),
            torch.ones(1, dtype=torch.bool),
        ],
    )
    inputs = arch.prepare_inputs(batch)
    assert "proprio_mask" in inputs
    assert inputs["proprio_mask"].shape == (3, 1)
    assert inputs["proprio_mask"].dtype == torch.bool
    assert inputs["proprio_mask"].squeeze(-1).tolist() == [True, False, True]


# ==== from test_proprio_mask_gating.py ====
# Per-sample proprio_mask gating in ``_append_proprio_context_token``.
#
# Covers (no GPU required):
#   - mask all True              matches the pre-change baseline bit-exactly
#   - mask all False             zeros the proprio token and sets context_mask[:, -1] = False
#   - mixed batch                routes each row independently
#   - gradient isolation         masked rows contribute zero gradient to proprio_encoder
#   - back-compat                missing ``_proprio_sample_mask`` key falls back to all-True
#   - global switch off          internal routing key is stripped even when context proprio is off
#   - shape normalization        (B,) and (B, 1) inputs both succeed; bad shapes raise
#
# Mirrors the ``_ContextProprioArch`` fixture pattern from ``test_proprioceptive.py``.


class _ContextProprioArch(DualSystemSelfAttnArchitecture):
    """Minimal architecture shell that only exercises BaseWAMArchitecture helpers."""

    def __init__(self, *, state_dim: int = 7, text_dim: int = 16, enabled: bool = True):
        super().__init__(None)
        self._device = torch.device("cpu")
        self._dtype = torch.float32
        self._init_proprio_context(
            {
                "use_proprioception": enabled,
                "state_dim": state_dim,
                "text_dim": text_dim,
            },
            text_dim=text_dim,
        )


def _make_inputs(B: int = 2, L: int = 4, D: int = 16):
    torch.manual_seed(0)
    return {
        "context": torch.randn(B, L, D),
        "seq_lens": torch.tensor([L] * B),
    }


# ---------------------------------------------------------------------------
# Per-sample mask behaviour
# ---------------------------------------------------------------------------


def test_mask_all_true_matches_baseline():
    """All-True mask must produce numerically identical output to the no-mask path."""
    arch = _ContextProprioArch(state_dim=7, text_dim=16)
    torch.manual_seed(42)
    inputs = _make_inputs(B=2, L=4, D=16)
    proprio = torch.randn(2, 7)

    out_no_mask = arch._append_proprio_context_token(dict(inputs), proprio)

    inputs_with_mask = dict(inputs)
    inputs_with_mask["_proprio_sample_mask"] = torch.ones(2, 1, dtype=torch.bool)
    out_with_mask = arch._append_proprio_context_token(inputs_with_mask, proprio)

    assert torch.equal(out_no_mask["context"], out_with_mask["context"])
    assert torch.equal(out_no_mask["context_mask"], out_with_mask["context_mask"])


def test_mask_all_false_zeros_token():
    """All-False mask zeros the appended proprio token."""
    arch = _ContextProprioArch(state_dim=7, text_dim=16)
    inputs = _make_inputs(B=2, L=4, D=16)
    proprio = torch.randn(2, 7)

    inputs["_proprio_sample_mask"] = torch.zeros(2, 1, dtype=torch.bool)
    out = arch._append_proprio_context_token(inputs, proprio)

    # last token (the appended proprio token) must be all-zero for every batch row
    appended = out["context"][:, -1, :]
    assert appended.abs().sum().item() == 0.0


def test_mask_all_false_attn_mask_false():
    """All-False mask sets context_mask[:, -1] = False."""
    arch = _ContextProprioArch(state_dim=7, text_dim=16)
    inputs = _make_inputs(B=2, L=4, D=16)
    proprio = torch.randn(2, 7)

    inputs["_proprio_sample_mask"] = torch.zeros(2, 1, dtype=torch.bool)
    out = arch._append_proprio_context_token(inputs, proprio)

    assert out["context_mask"][:, -1].any().item() is False


def test_mixed_batch_routing():
    """Per-row routing: True rows get real token+True mask, False rows zero+False."""
    arch = _ContextProprioArch(state_dim=7, text_dim=16)
    inputs = _make_inputs(B=3, L=4, D=16)
    proprio = torch.randn(3, 7)

    inputs["_proprio_sample_mask"] = torch.tensor([[True], [False], [True]], dtype=torch.bool)
    out = arch._append_proprio_context_token(inputs, proprio)

    appended = out["context"][:, -1, :]
    assert appended[0].abs().sum().item() > 0  # mask=True
    assert appended[1].abs().sum().item() == 0.0  # mask=False
    assert appended[2].abs().sum().item() > 0  # mask=True

    assert out["context_mask"][:, -1].tolist() == [True, False, True]


# ---------------------------------------------------------------------------
# Gradient isolation
# ---------------------------------------------------------------------------


def test_gradient_isolation_weight():
    """Single-batch mask=False: proprio_encoder.weight.grad is None or all zero."""
    arch = _ContextProprioArch(state_dim=7, text_dim=16)
    arch.proprio_encoder.zero_grad(set_to_none=True)

    inputs = _make_inputs(B=2, L=4, D=16)
    proprio = torch.randn(2, 7)
    inputs["_proprio_sample_mask"] = torch.zeros(2, 1, dtype=torch.bool)

    out = arch._append_proprio_context_token(inputs, proprio)
    out["context"].sum().backward()

    g = arch.proprio_encoder.weight.grad
    assert g is None or g.abs().sum().item() == 0.0


def test_gradient_isolation_mixed_batch():
    """Mixed batch [True, False]: weight.grad equals the grad from running only row 0."""
    state_dim, text_dim = 7, 16
    torch.manual_seed(123)
    inputs_full = _make_inputs(B=2, L=4, D=text_dim)
    proprio_full = torch.randn(2, state_dim)

    # --- Mixed batch ---
    arch_mixed = _ContextProprioArch(state_dim=state_dim, text_dim=text_dim)
    arch_mixed.proprio_encoder.zero_grad(set_to_none=True)
    inputs_mixed = dict(inputs_full)
    inputs_mixed["_proprio_sample_mask"] = torch.tensor([[True], [False]], dtype=torch.bool)
    out_mixed = arch_mixed._append_proprio_context_token(inputs_mixed, proprio_full)
    out_mixed["context"].sum().backward()
    g_mixed = arch_mixed.proprio_encoder.weight.grad.clone()

    # --- Single-row (mask-True row only) reference, same encoder init ---
    arch_solo = _ContextProprioArch(state_dim=state_dim, text_dim=text_dim)
    arch_solo.proprio_encoder.load_state_dict(arch_mixed.proprio_encoder.state_dict())
    arch_solo.proprio_encoder.zero_grad(set_to_none=True)
    inputs_solo = {
        "context": inputs_full["context"][:1].detach().clone(),
        "seq_lens": inputs_full["seq_lens"][:1].clone(),
    }
    inputs_solo["_proprio_sample_mask"] = torch.ones(1, 1, dtype=torch.bool)
    out_solo = arch_solo._append_proprio_context_token(inputs_solo, proprio_full[:1].detach().clone())
    out_solo["context"].sum().backward()
    g_solo = arch_solo.proprio_encoder.weight.grad.clone()

    assert torch.allclose(g_mixed, g_solo, atol=1e-6, rtol=1e-5)


# ---------------------------------------------------------------------------
# Back-compat & internal-routing-key hygiene
# ---------------------------------------------------------------------------


def test_missing_field_backward_compat():
    """No ``_proprio_sample_mask`` key -> behaviour matches old all-True path."""
    arch = _ContextProprioArch(state_dim=7, text_dim=16)
    inputs = _make_inputs(B=2, L=4, D=16)
    proprio = torch.randn(2, 7)

    out = arch._append_proprio_context_token(inputs, proprio)
    assert out["context"].shape == (2, 5, 16)
    assert out["context_mask"][:, -1].tolist() == [True, True]


def test_global_switch_off_strips_internal_key():
    """When proprio context is globally disabled, the routing key is still stripped."""
    arch = _ContextProprioArch(state_dim=7, text_dim=16, enabled=False)
    inputs = _make_inputs(B=2, L=4, D=16)
    inputs["_proprio_sample_mask"] = torch.tensor([[True], [False]], dtype=torch.bool)

    out = arch._append_proprio_context_token(inputs, None)
    assert "_proprio_sample_mask" not in out


# ---------------------------------------------------------------------------
# Shape normalization
# ---------------------------------------------------------------------------


def test_mask_1d_vs_2d_normalization():
    """Both (B,) and (B, 1) shapes produce identical outputs."""
    arch = _ContextProprioArch(state_dim=7, text_dim=16)
    inputs = _make_inputs(B=3, L=4, D=16)
    proprio = torch.randn(3, 7)

    mask_2d = torch.tensor([[True], [False], [True]], dtype=torch.bool)
    mask_1d = torch.tensor([True, False, True], dtype=torch.bool)

    inputs_2d = dict(inputs)
    inputs_2d["_proprio_sample_mask"] = mask_2d
    out_2d = arch._append_proprio_context_token(inputs_2d, proprio)

    inputs_1d = dict(inputs)
    inputs_1d["_proprio_sample_mask"] = mask_1d
    out_1d = arch._append_proprio_context_token(inputs_1d, proprio)

    assert torch.equal(out_2d["context"], out_1d["context"])
    assert torch.equal(out_2d["context_mask"], out_1d["context_mask"])


def test_mask_shape_mismatch_raises():
    """Wrong batch dim in mask raises ValueError with a clear message."""
    arch = _ContextProprioArch(state_dim=7, text_dim=16)
    inputs = _make_inputs(B=2, L=4, D=16)
    proprio = torch.randn(2, 7)

    inputs["_proprio_sample_mask"] = torch.ones(3, 1, dtype=torch.bool)
    with pytest.raises(ValueError, match="_proprio_sample_mask"):
        arch._append_proprio_context_token(inputs, proprio)


# ==== from test_proprio_mask_mixture_collate.py ====
# End-to-end routing of per-sample proprio_mask through the model layer.
#
# Asserts that a mixed [EgoDex-style mask=False, AgiBot-style mask=True] batch
# gets a per-row proprio_mask bridged by ``prepare_inputs`` and consumed by
# ``_append_proprio_context_token`` via ``pipeline_inputs['_proprio_sample_mask']``.
#
# We avoid spinning up a real video backbone by stubbing its tensor entry
# (``preprocess_input_for_train_from_batch``), and drive the proprio path
# directly via ``_append_proprio_context_token``. Backbones aren't needed for
# the per-sample gating contract: prepare_inputs bridges, compute_loss routes,
# the helper consumes. Mid-pipeline behavior (video backbone forward) is out
# of scope.


class _StubArch__collate(DualSystemSelfAttnArchitecture):
    """Architecture stub: enough state for prepare_inputs + proprio gating."""

    def __init__(self, *, state_dim: int = 20, text_dim: int = 16):
        super().__init__(None)
        self._device = torch.device("cpu")
        self._dtype = torch.float32
        self._init_proprio_context(
            {
                "use_proprioception": True,
                "state_dim": state_dim,
                "text_dim": text_dim,
            },
            text_dim=text_dim,
        )
        self._use_gradient_checkpointing = False
        self._use_gradient_checkpointing_offload = False
        self._max_timestep_boundary = 1.0
        self._min_timestep_boundary = 0.0


def _mixed_proprio_batch(*, solo_agibot: bool = False) -> ModelInputBatch:
    """[EgoDex-style mask=False, AgiBot-style mask=True] contract batch;
    ``solo_agibot`` keeps the AgiBot row only (grad-isolation reference)."""
    torch.manual_seed(7)
    proprio = [torch.zeros(1, 20), torch.randn(1, 20)]
    masks = [torch.zeros(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool)]
    if solo_agibot:
        proprio, masks = proprio[1:], masks[1:]
    return _contract_batch(proprio, masks)


def _run_through_proprio_helper(arch: _StubArch__collate, inputs: dict, text_len: int = 4):
    """Helper: synthesize a context tensor + drive _append_proprio_context_token."""
    B = inputs["proprio"].shape[0]
    pipeline_inputs = {
        "context": torch.randn(B, text_len, arch.context_dim),
        "seq_lens": torch.tensor([text_len] * B),
        "_proprio_sample_mask": inputs["proprio_mask"],
    }
    return arch._append_proprio_context_token(pipeline_inputs, inputs["proprio"])


# ---------------------------------------------------------------------------
# 1) End-to-end: prepare_inputs -> _append_proprio_context_token
# ---------------------------------------------------------------------------


def test_egodex_agibot_mixed_batch_end_to_end():
    """Mixed [EgoDex(masked), AgiBot(live)] contract batch flows through
    prepare_inputs without error."""
    arch = _make_stub_arch(_StubArch__collate, state_dim=20, text_dim=16)
    inputs = arch.prepare_inputs(_mixed_proprio_batch())

    # prepare_inputs squeezes (1, D) → (D,) per sample, so stacked → (B, D)
    assert inputs["proprio"].shape == (2, 20)
    assert inputs["proprio_mask"].shape == (2, 1)
    assert inputs["proprio_mask"].squeeze(-1).tolist() == [False, True]

    out = _run_through_proprio_helper(arch, inputs)
    assert out["context"].shape == (2, 5, 16)
    assert out["context_mask"].shape == (2, 5)


def test_mixed_batch_context_mask_last_two_match():
    """Last column of context_mask reflects per-sample proprio_mask."""
    arch = _make_stub_arch(_StubArch__collate, state_dim=20, text_dim=16)
    inputs = arch.prepare_inputs(_mixed_proprio_batch())
    out = _run_through_proprio_helper(arch, inputs)

    assert out["context_mask"][:, -1].tolist() == [False, True]
    # EgoDex row: appended proprio token must be all-zero
    assert out["context"][0, -1, :].abs().sum().item() == 0.0
    # AgiBot row: appended proprio token must be non-zero
    assert out["context"][1, -1, :].abs().sum().item() > 0


# ---------------------------------------------------------------------------
# 2) Gradient isolation across the full prepare_inputs path
# ---------------------------------------------------------------------------


def test_mixed_batch_egodex_no_proprio_encoder_grad():
    """proprio_encoder.weight grad in mixed batch == grad from AgiBot-only batch."""
    # Mixed batch (EgoDex masked, AgiBot live)
    arch_mixed = _make_stub_arch(_StubArch__collate, state_dim=20, text_dim=16)
    arch_mixed.proprio_encoder.zero_grad(set_to_none=True)
    inputs_mixed = arch_mixed.prepare_inputs(_mixed_proprio_batch())
    torch.manual_seed(0)
    pipeline_inputs_mixed = {
        "context": torch.randn(2, 4, arch_mixed.context_dim),
        "seq_lens": torch.tensor([4, 4]),
        "_proprio_sample_mask": inputs_mixed["proprio_mask"],
    }
    out_mixed = arch_mixed._append_proprio_context_token(pipeline_inputs_mixed, inputs_mixed["proprio"])
    out_mixed["context"].sum().backward()
    g_mixed = arch_mixed.proprio_encoder.weight.grad.clone()

    # AgiBot-only reference, identical encoder init
    arch_solo = _make_stub_arch(_StubArch__collate, state_dim=20, text_dim=16)
    arch_solo.proprio_encoder.load_state_dict(arch_mixed.proprio_encoder.state_dict())
    arch_solo.proprio_encoder.zero_grad(set_to_none=True)
    inputs_solo = arch_solo.prepare_inputs(_mixed_proprio_batch(solo_agibot=True))
    torch.manual_seed(0)
    ctx_full = torch.randn(2, 4, arch_solo.context_dim)
    pipeline_inputs_solo = {
        "context": ctx_full[1:2].detach().clone(),
        "seq_lens": torch.tensor([4]),
        "_proprio_sample_mask": inputs_solo["proprio_mask"],
    }
    out_solo = arch_solo._append_proprio_context_token(pipeline_inputs_solo, inputs_solo["proprio"])
    out_solo["context"].sum().backward()
    g_solo = arch_solo.proprio_encoder.weight.grad.clone()

    assert torch.allclose(g_mixed, g_solo, atol=1e-6, rtol=1e-5)
