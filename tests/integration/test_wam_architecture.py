"""Tests for WAM Architecture registry and implementations."""

import sys
from unittest.mock import patch

import pytest
import torch


def _action_context(ab, batch_size: int, seq_len: int = 4):
    return torch.randn(batch_size, seq_len, ab.text_dim), torch.ones(batch_size, seq_len, dtype=torch.bool)


def _make_dual_system_cross_attn_architecture_fixture():
    from openwam.model import build_architecture

    cfg = {
        "framework": "dual_system",
        "variant": "joint_cross_attn",
        "detach_bridge": False,
        "action_dim": 7,
        "dim": 32,
        "ffn_dim": 64,
        "num_heads": 4,
        "video_dim": 48,
        "bridge_layers": (0, 1),
        "text_dim": 16,
    }
    arch = build_architecture("DualSystemCrossAttnArchitecture", cfg)
    arch.eval()
    return arch


def _dual_system_cross_attn_architecture_inputs(arch, seed: int):
    g = torch.Generator().manual_seed(seed)
    actions = torch.randn(1, 3, 7, generator=g)
    timestep = torch.tensor([0.5])
    bridges = {bid: torch.randn(1, 4, 48, generator=g) for bid in arch.action_backbone.bridge_layers}
    context = torch.randn(1, 4, arch.action_backbone.text_dim, generator=g)
    context_mask = torch.ones(1, 4, dtype=torch.bool)
    return actions, bridges, timestep, context, context_mask


def test_architecture_support_lists():
    from openwam.model import (
        get_architecture_support,
        list_supported_architectures,
    )

    supported = list_supported_architectures()
    assert "DualSystemCrossAttnArchitecture" in supported
    assert "DualSystemSelfAttnArchitecture" in supported
    assert "DualSystemIDMArchitecture" in supported
    assert "SingleSystemVanillaArchitecture" in supported
    assert "SingleSystemMoEArchitecture" in supported
    assert get_architecture_support("SingleSystemMoEArchitecture").status == "supported"
    assert get_architecture_support("SingleSystemVanillaArchitecture").status == "supported"


def test_tri_system_rejects_vlm_freeze_in_model_config():
    """VLM freezing is trainer-owned via the model freeze list."""
    from openwam.model.architectures.tri_system.joint_self_attn import TriSystemJointSelfAttnArchitecture

    cfg = {
        "framework": "tri_system",
        "variant": "joint_self_attn",
        "video_dim": 32,
        "num_heads": 4,
        "attn_head_dim": 8,
        "vlm_backbone": {
            "checkpoint_path": "unused",
            "freeze": True,
            "load_pretrained": False,
        },
    }

    with pytest.raises(ValueError, match="moved to the model"):
        TriSystemJointSelfAttnArchitecture(cfg)


def test_openwam_trainer_uses_strategy_freeze_for_tri_system_vlm(monkeypatch):
    """Tri-system VLM freeze is owned by the model freeze list."""

    from omegaconf import OmegaConf

    from openwam.train.openwam_trainer import OpenWAMTrainer

    class _Arch(torch.nn.Module):
        def __init__(self, cfg=None):  # noqa: ARG002
            super().__init__()
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.vlm_backbone = torch.nn.Module()
            self.vlm_backbone.vlm_model = torch.nn.Linear(2, 2)
            self._freeze_calls = []

        def set_dtype_device(self, dtype, device):  # noqa: ARG002
            return None

        @property
        def backbones(self):
            return {"vlm_backbone": self.vlm_backbone}

        def freeze_modules(self, names):
            self._freeze_calls.append(list(names))
            frozen = []
            for name in names:
                if name == "vlm_backbone.vlm_model":
                    self.vlm_backbone.vlm_model.requires_grad_(False)
                    frozen.append(name)
            return frozen

        def setup_training(self, training_cfg):  # noqa: ARG002
            return None

    holder = {}

    def _fake_resolve(model_cfg):  # noqa: ARG001
        return type(
            "Resolved",
            (),
            {
                "registry_name": "TriSystemJointSelfAttnArchitecture",
                "params": {},
                "canonical": type("Canonical", (), {"framework": "tri_system", "variant": "joint_self_attn"})(),
            },
        )()

    def _fake_build(name, params):  # noqa: ARG001
        arch = _Arch()
        holder["arch"] = arch
        return arch

    monkeypatch.setattr("openwam.model.resolve_architecture_config", _fake_resolve)
    monkeypatch.setattr("openwam.model.build_architecture", _fake_build)

    cfg = OmegaConf.create(
        {
            "training": {
                "initialize_model_on_cpu": False,
                "use_gradient_checkpointing": False,
                "use_gradient_checkpointing_offload": False,
                "max_timestep_boundary": 1.0,
                "min_timestep_boundary": 0.0,
                "lambda_video": 1.0,
                "lambda_action": 1.0,
            },
            "model": {
                "architecture": {"framework": "tri_system", "variant": "joint_self_attn"},
                "freeze": ["vlm_backbone.vlm_model"],
            },
        }
    )

    trainer = OpenWAMTrainer(cfg, accelerator=None, dataset=None)
    arch = holder["arch"]

    assert trainer.architecture is arch
    assert arch._freeze_calls == [["vlm_backbone.vlm_model"]]
    assert not any(p.requires_grad for p in arch.vlm_backbone.vlm_model.parameters())


def test_build_architecture_unknown():
    import pytest

    from openwam.model import build_architecture

    with pytest.raises(KeyError, match="Unknown architecture"):
        build_architecture("nonexistent", {})


def test_single_system_moe_architecture_encode_apply_decode():
    """MoE apply_expert direct-call loop preserves the action-token shape.
    (encode/decode shape contracts live in the smoke and variant suites.)"""
    from openwam.model import build_architecture

    cfg = {
        "framework": "single_system",
        "variant": "moe",
        "action_dim": 7,
        "video_dim": 128,
        "expert_ffn_dim": 256,
        "bridge_layers": (0, 1),
    }
    arch = build_architecture("SingleSystemMoEArchitecture", cfg)
    arch.eval()
    ab = arch.action_backbone

    B, T_action = 1, 10
    noisy_actions = torch.randn(B, T_action, 7)
    timestep = torch.tensor([500.0])

    tokens, t_mod = ab.encode(noisy_actions, timestep)

    # Apply expert at each expert layer; output shape preserved.
    x_action = tokens
    for block_id in ab.bridge_layers:
        x_action = ab.apply_expert(block_id, x_action, t_mod)
    assert x_action.shape == (B, T_action, 128)


def test_moe_expert_ffn_and_output_head_init():
    """MoE: expert FFN output layer stays zero-init at construction
    (pretrained video DiT behavior at init for action tokens)."""
    from openwam.model.action_backbone.shared_action_backbone import SharedMoEActionBackbone

    dit = SharedMoEActionBackbone(
        action_dim=7,
        video_dim=64,
        expert_ffn_dim=128,
        bridge_layers=(0, 1),
    )
    for block in dit.expert_blocks:
        assert torch.all(block.ffn[2].weight == 0)
        assert torch.all(block.ffn[2].bias == 0)


def test_dual_system_bridge_interval_missing_raises():
    """bridge_layers: null without bridge_interval should fail explicitly."""
    from openwam.model import build_architecture

    cfg = {
        "framework": "dual_system",
        "variant": "joint_cross_attn",
        "detach_bridge": True,
        "action_dim": 7,
        "dim": 64,
        "ffn_dim": 128,
        "num_heads": 4,
        "video_dim": 128,
        "bridge_layers": None,
    }
    with pytest.raises(ValueError, match="bridge_layers is null but bridge_interval is not set"):
        build_architecture("DualSystemCrossAttnArchitecture", cfg)


def test_action_self_attention_rope_breaks_permutation_equivariance():
    """Without positional info, self-attention is permutation-equivariant.
    RoPE injects absolute position into Q/K, so permuting the input tokens
    must NOT merely permute the output (the model distinguishes positions).
    Also: supplying RoPE freqs must change the output relative to freqs=None.
    """
    from openwam.model.action_backbone.components import precompute_freqs_cis_1d
    from openwam.model.action_backbone.separate_action_dit import ActionSelfAttention

    dim, num_heads, seq = 32, 4, 4
    head_dim = dim // num_heads
    attn = ActionSelfAttention(hidden_dim=dim, num_heads=num_heads, attn_head_dim=head_dim).eval()

    x = torch.randn(1, seq, dim)
    freqs = precompute_freqs_cis_1d(head_dim, max_len=seq)
    perm = torch.tensor([3, 1, 2, 0])  # non-identity permutation
    x_perm = x[:, perm, :]

    with torch.no_grad():
        out_plain = attn(x, freqs=None)
        out_plain_perm = attn(x_perm, freqs=None)
        out_rope = attn(x, freqs=freqs)
        out_rope_perm = attn(x_perm, freqs=freqs)

    # Sanity: freqs=None is permutation-equivariant.
    assert torch.allclose(out_plain_perm, out_plain[:, perm, :], atol=1e-5)
    # RoPE must break that symmetry (content same, positions shuffled → non-permute-equivalent output).
    assert not torch.allclose(out_rope_perm, out_rope[:, perm, :], atol=1e-5), (
        "RoPE had no effect: permuted output equals permuted-input output"
    )
    # And RoPE output must differ from no-freqs output on the same input.
    assert not torch.allclose(out_rope, out_plain, atol=1e-5)


def test_action_flash_attention_backend_falls_back_to_sdpa_on_cpu(monkeypatch):
    """Flash-style ActionDiT backends are CUDA-only; CPU unit tests need SDPA."""
    import types

    from openwam.model.action_backbone import components

    def _cuda_only_flash_attn(*args, **kwargs):
        raise AssertionError("flash_attn_func should not receive CPU tensors")

    monkeypatch.setitem(
        sys.modules,
        "flash_attn",
        types.SimpleNamespace(flash_attn_func=_cuda_only_flash_attn),
    )

    fn = components._try_flash_attn_2()
    assert fn is not None
    q = torch.randn(1, 2, 3, 4)
    k = torch.randn(1, 2, 3, 4)
    v = torch.randn(1, 2, 3, 4)

    out = fn(q, k, v)
    assert out.shape == q.shape


def test_action_dit_joint_cross_attn_uses_rope():
    """ActionDiT joint_cross_attn runs end-to-end with RoPE (no learned absolute PE)."""
    from openwam.model.action_backbone.separate_action_dit import ActionDiT

    dit = ActionDiT(
        action_dim=7,
        dim=64,
        ffn_dim=128,
        num_heads=4,
        num_layers=2,
        video_dim=128,
        bridge_layers=(0, 1),
        variant="joint_cross_attn",
    )
    assert not hasattr(dit, "pos_encoding")
    assert hasattr(dit, "freqs") and dit.freqs.shape == (1024, 64 // 4 // 2)

    actions = torch.randn(2, 5, 7)
    bridges = {bid: torch.randn(2, 10, 128) for bid in (0, 1)}
    timestep = torch.tensor([0.5, 0.8])
    out = dit(actions, bridges, timestep)
    assert out.shape == (2, 5, 7)


def test_action_dit_rope_freqs_preserve_complex_dtype_on_dtype_to():
    """ActionDiT RoPE cache must not be cast to real by dtype-only Module.to()."""
    from openwam.model.action_backbone.separate_action_dit import ActionDiT

    dit = ActionDiT(
        action_dim=7,
        dim=64,
        ffn_dim=128,
        num_heads=4,
        num_layers=2,
        video_dim=128,
        bridge_layers=(0, 1),
        variant="joint_cross_attn",
    )
    original_dtype = dit.freqs.dtype

    dit.to(dtype=torch.bfloat16)

    assert dit.freqs.dtype == original_dtype
    assert dit.freqs.is_complex()
    assert "freqs" not in dit.state_dict()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for ActionDiT RoPE device migration check")
def test_action_dit_rope_freqs_follow_cuda_to_without_dtype_cast():
    """ActionDiT.to(cuda, bf16) should move RoPE freqs to CUDA but keep them complex."""
    from openwam.model.action_backbone.separate_action_dit import ActionDiT

    dit = ActionDiT(
        action_dim=7,
        dim=64,
        ffn_dim=128,
        num_heads=4,
        num_layers=2,
        video_dim=64,
        bridge_layers=(0, 1),
        variant="joint_self_attn",
        text_dim=16,
    ).to(device="cuda", dtype=torch.bfloat16)

    assert dit.freqs.device.type == "cuda"
    assert dit.freqs.is_complex()
    assert dit.freqs.dtype.is_complex
    assert "freqs" not in dit.state_dict()

    context = torch.randn(2, 4, 16, device="cuda", dtype=torch.bfloat16)
    context_mask = torch.ones(2, 4, dtype=torch.bool, device="cuda")
    astate = dit.prepare_state(
        torch.randn(2, 5, 7, device="cuda", dtype=torch.bfloat16),
        torch.tensor([0.5, 0.8], device="cuda", dtype=torch.bfloat16),
        context=context,
        context_mask=context_mask,
    )
    assert astate.payload.action_freqs.device.type == "cuda"
    assert astate.payload.action_freqs.is_complex()


def test_action_dit_joint_self_attn_uses_only_rope():
    """joint_self_attn relies solely on RoPE (no learned absolute PE)."""
    from openwam.model.action_backbone.separate_action_dit import ActionDiT

    dit = ActionDiT(
        action_dim=7,
        dim=64,
        ffn_dim=128,
        num_heads=4,
        num_layers=2,
        video_dim=64,
        bridge_layers=(0, 1),
        variant="joint_self_attn",
    )
    assert not hasattr(dit, "pos_encoding")

    context, context_mask = _action_context(dit, 2)
    astate = dit.prepare_state(
        torch.randn(2, 5, 7), torch.tensor([0.5, 0.8]), context=context, context_mask=context_mask
    )
    payload = astate.payload
    # Embedded action tokens ride the hidden width (dim) at the input seq len.
    assert payload.x_action.shape == (2, 5, 64)
    # RoPE freqs on the action stream are pre-computed and stashed for
    # consumption by pre_attn_at_layer; their length equals the (proprio +
    # action) prefix that the attention sees.
    assert payload.action_freqs is not None
    assert payload.action_freqs.shape[0] == payload.x_action.shape[1]
    assert payload.action_freqs.device == payload.x_action.device


def test_dual_system_joint_self_attn_pre_post_attn_round_trip():
    """joint_self_attn pre/post_attn_at_layer round trip applies RoPE on Q/K."""
    from openwam.model import build_architecture

    cfg = {
        "framework": "dual_system",
        "variant": "joint_self_attn",
        "action_dim": 7,
        "dim": 32,
        "ffn_dim": 64,
        "num_heads": 4,
        "video_dim": 32,
        "bridge_layers": (0,),
    }
    arch = build_architecture("DualSystemSelfAttnArchitecture", cfg)
    arch.eval()

    noisy_actions = torch.randn(2, 5, 7)
    timestep = torch.tensor([0.5, 0.8])
    context, context_mask = _action_context(arch.action_backbone, 2)
    astate = arch.action_backbone.prepare_state(noisy_actions, timestep, context=context, context_mask=context_mask)

    q, k, v, post = arch.action_backbone.pre_attn_at_layer(0, astate)
    # Q/K go through RoPE (different from V even when the same input feeds q/k/v):
    assert not torch.allclose(q, v)
    assert not torch.allclose(k, v)
    # Q/K/V are in (B, S, H*D) layout, ready for the driver to concat with
    # the video stream.
    B, S = noisy_actions.shape[0], noisy_actions.shape[1]
    assert q.shape == (B, S, arch.action_backbone.num_heads * arch.action_backbone.head_dim)

    # Round-trip through post_attn so we know the slot is wired.
    astate2 = arch.action_backbone.post_attn_at_layer(0, astate, torch.randn_like(q), post)
    assert astate2 is astate
    pred = arch.action_backbone.extract_prediction(astate2)
    assert pred.shape == (2, 5, 7)


def test_dual_system_joint_cross_attn_passes_appended_proprio_context_to_action():
    """cross_attn architecture should pass raw text+proprio context to ActionDiT."""
    from openwam.model import build_architecture
    from tests.train.test_openwam_trainer import _MockVideoBackbone

    cfg = {
        "framework": "dual_system",
        "variant": "joint_cross_attn",
        "detach_bridge": False,
        "action_dim": 7,
        "dim": 32,
        "ffn_dim": 64,
        "num_heads": 4,
        "video_dim": 32,
        "bridge_layers": (0,),
        "use_proprioception": True,
        "state_dim": 7,
        "text_dim": 16,
    }
    arch = build_architecture("DualSystemCrossAttnArchitecture", cfg)
    arch.video_backbone = _MockVideoBackbone(dim=32, num_layers=1, num_heads=4)
    arch.eval()

    seen = {}
    orig_forward = arch.action_backbone.forward

    def _capture(*args, **kwargs):
        seen["context"] = kwargs.get("context")
        seen["context_mask"] = kwargs.get("context_mask")
        return orig_forward(*args, **kwargs)

    arch.action_backbone.forward = _capture

    B = 1
    with torch.no_grad():
        video_pred, action_pred = arch(
            torch.randn(B, 5, 7),
            torch.tensor([0.5]),
            proprio=torch.randn(B, 7),
            latents=torch.randn(B, 16, 1, 2, 2),
            timestep=torch.tensor([0.5]),
            context=torch.randn(B, 3, 16),
            seq_lens=torch.tensor([2]),
        )

    assert video_pred.shape[0] == B
    assert action_pred.shape == (B, 5, 7)
    assert seen["context"].shape == (B, 4, 16)
    assert seen["context_mask"].shape == (B, 4)
    assert seen["context_mask"].tolist() == [[True, True, False, True]]


def test_action_dit_cross_attn_bridge_tuple_matches_dict():
    """Ordered bridge tuple path should preserve the existing dict-path result."""

    arch = _make_dual_system_cross_attn_architecture_fixture()
    ab = arch.action_backbone
    actions, bridges, timestep, context, context_mask = _dual_system_cross_attn_architecture_inputs(arch, 7)
    bridge_tuple = ab.bridge_tuple_from_dict(bridges)

    with torch.no_grad():
        dict_out = ab(actions, bridges, timestep, context=context, context_mask=context_mask)
        tuple_out = ab.forward_with_bridge_tuple(
            actions,
            bridge_tuple,
            timestep,
            context=context,
            context_mask=context_mask,
        )

    assert torch.allclose(tuple_out, dict_out, atol=1e-6)


def _identity_compile(fn, **_kwargs):
    return fn


def _build_dual_system_compile_arch(variant: str):
    """Dual-system arch with a mock video backbone and a built MOT driver —
    the wiring the self_attn/idm compile-dispatch cases rely on."""
    from openwam.model import build_architecture
    from tests.train.test_openwam_trainer import _MockVideoBackbone

    cfg = {
        "framework": "dual_system",
        "variant": variant,
        "action_dim": 7,
        "dim": 32,
        "ffn_dim": 64,
        "num_heads": 4,
        "video_dim": 32,
        "bridge_layers": (0, 1),
        "text_dim": 16,
    }
    registry_name = {
        "self_attn": "DualSystemSelfAttnArchitecture",
        "idm": "DualSystemIDMArchitecture",
    }[variant]
    arch = build_architecture(registry_name, cfg)
    arch.video_backbone = _MockVideoBackbone(dim=32, num_layers=2, num_heads=4)
    arch.build_mot_driver()
    return arch


def _build_tri_system_compile_arch():
    from openwam.model.architectures.tri_system.joint_self_attn import TriSystemJointSelfAttnArchitecture

    class _Driver:
        def run_joint_loop(self, vstate, astate, ustate, **_kwargs):
            raise AssertionError("eager tri-system loop should not run through the compiled wrapper")

        def run_joint_loop_for_compile(self, vstate, astate, ustate, *, attn_mask):
            assert attn_mask == "mask"
            return vstate, astate, ustate

    arch = TriSystemJointSelfAttnArchitecture(cfg=None)
    arch.video_backbone = torch.nn.Module()
    arch.action_backbone = torch.nn.Module()
    arch.understanding_expert = torch.nn.Module()
    arch._mot_driver = _Driver()
    return arch


@pytest.mark.parametrize(
    "build_arch, compile_cfg, compiled_attr, expect_compile, wrapper_check",
    [
        pytest.param(
            _make_dual_system_cross_attn_architecture_fixture,
            {"mode": "none"},
            "_compiled_action_forward",
            False,
            None,
            id="cross_attn_mode_none_stays_eager",
        ),
        pytest.param(
            _make_dual_system_cross_attn_architecture_fixture,
            {"mode": "auto", "cross_attn": {"torch_mode": "reduce-overhead", "dynamic": False}},
            "_compiled_action_forward",
            True,
            None,
            id="cross_attn_mode_auto_sets_action_forward",
        ),
        pytest.param(
            lambda: _build_dual_system_compile_arch("self_attn"),
            {"mode": "auto", "self_attn": {}},
            "_compiled_mot_run_joint_loop",
            True,
            None,
            id="self_attn_mode_auto_sets_mot_loop",
        ),
        pytest.param(
            lambda: _build_dual_system_compile_arch("idm"),
            {"mode": "auto", "idm": {"action_cache": {}}},
            "_compiled_idm_action_cache_loop",
            True,
            None,
            id="idm_mode_auto_sets_action_cache_loop",
        ),
        pytest.param(
            _build_tri_system_compile_arch,
            {"mode": "auto", "tri_system": {}},
            "_compiled_mot_run_joint_loop",
            True,
            (("v", "a", "u", "mask"), ("v", "a", "u")),
            id="tri_system_mode_auto_sets_mot_loop",
        ),
    ],
)
def test_apply_compile_optimizations_dispatch(build_arch, compile_cfg, compiled_attr, expect_compile, wrapper_check):
    """apply_compile_optimizations dispatches each variant's compile section to
    the right compiled-wrapper attr; mode "none" keeps everything eager."""
    from omegaconf import OmegaConf

    arch = build_arch()

    with patch("torch.compile", side_effect=_identity_compile) as mock_compile:
        arch.apply_compile_optimizations(OmegaConf.create(compile_cfg))

    if not expect_compile:
        mock_compile.assert_not_called()
        assert getattr(arch, compiled_attr) is None
        return

    mock_compile.assert_called_once()
    assert mock_compile.call_args.kwargs == {"dynamic": False, "mode": "reduce-overhead"}
    compiled = getattr(arch, compiled_attr)
    assert compiled is not None
    if wrapper_check is not None:
        args, expected = wrapper_check
        assert compiled(*args) == expected


def test_dual_system_joint_cross_attn_compiled_action_path_matches_eager():
    from omegaconf import OmegaConf

    arch = _make_dual_system_cross_attn_architecture_fixture()
    actions, bridges, timestep, context, context_mask = _dual_system_cross_attn_architecture_inputs(arch, 11)

    with torch.no_grad():
        eager_out = arch._predict_actions_from_bridges(
            actions,
            bridges,
            timestep,
            context=context,
            context_mask=context_mask,
        )

    calls = {"n": 0}

    def _counting_compile(fn, **_kwargs):
        def _wrapped(*args, **kwargs):
            calls["n"] += 1
            return fn(*args, **kwargs)

        return _wrapped

    with patch("torch.compile", side_effect=_counting_compile):
        arch.apply_compile_optimizations(OmegaConf.create({"mode": "auto", "cross_attn": {}}))

    with torch.no_grad():
        compiled_out = arch._predict_actions_from_bridges(
            actions,
            bridges,
            timestep,
            context=context,
            context_mask=context_mask,
        )

    assert calls["n"] == 1
    assert torch.allclose(compiled_out, eager_out, atol=1e-6)


def test_dual_system_joint_cross_attn_compile_skips_checkpointed_path():
    from omegaconf import OmegaConf

    arch = _make_dual_system_cross_attn_architecture_fixture()
    arch.action_backbone.eval()
    actions, bridges, timestep, context, context_mask = _dual_system_cross_attn_architecture_inputs(arch, 11)
    calls = {"n": 0}

    def _counting_compile(fn, **_kwargs):
        def _wrapped(*args, **kwargs):
            calls["n"] += 1
            return fn(*args, **kwargs)

        return _wrapped

    with patch("torch.compile", side_effect=_counting_compile):
        arch.apply_compile_optimizations(OmegaConf.create({"mode": "auto", "cross_attn": {}}))

    with torch.no_grad():
        out = arch._predict_actions_from_bridges(
            actions,
            bridges,
            timestep,
            context=context,
            context_mask=context_mask,
            use_gradient_checkpointing=True,
        )

    assert calls["n"] == 0
    assert out.shape == actions.shape


def test_dual_system_idm_architecture_action_cache_tensor_loop_matches_eager_full_mask_path():
    from openwam.model import build_architecture
    from openwam.model.video_backbone.base import BlockLoopState
    from tests.train.test_openwam_trainer import _MockVideoBackbone

    cfg = {
        "framework": "dual_system",
        "variant": "idm",
        "action_dim": 7,
        "dim": 32,
        "ffn_dim": 64,
        "num_heads": 4,
        "video_dim": 32,
        "bridge_layers": (0, 1),
        "text_dim": 16,
    }
    arch = build_architecture("DualSystemIDMArchitecture", cfg)
    arch.video_backbone = _MockVideoBackbone(dim=32, num_layers=2, num_heads=4)
    driver = arch.build_mot_driver()
    arch.eval()

    ab = arch.action_backbone
    g = torch.Generator().manual_seed(123)
    batch_size = 2
    video_seq_len = 5
    action_seq_len = 4
    action_latents = torch.randn(batch_size, action_seq_len, ab.action_dim, generator=g)
    action_timestep = torch.tensor([0.25, 0.75])
    context = torch.randn(batch_size, 3, ab.text_dim, generator=g)
    context_mask = torch.ones(batch_size, 3, dtype=torch.bool)
    vstate = BlockLoopState(
        hidden_states=torch.randn(batch_size, video_seq_len, 32, generator=g),
        time_mod=torch.zeros(batch_size, video_seq_len, 6, 32),
        rope_freqs=torch.zeros(video_seq_len, 1, 1),
        context=torch.randn(batch_size, 4, 32, generator=g),
        context_mask=torch.ones(batch_size, 4, dtype=torch.bool),
        grid_frames=video_seq_len,
        grid_height=1,
        grid_width=1,
        extras={},
    )
    video_kv_cache, _, _ = driver.prefill_video_cache(vstate)

    with torch.no_grad():
        eager_state = ab.prepare_state(
            action_latents,
            action_timestep,
            context=context,
            context_mask=context_mask,
        )
        eager_state = driver.run_action_with_video_cache(
            eager_state,
            video_kv_cache=video_kv_cache,
            video_seq_len=video_seq_len,
        )
        eager_x = eager_state.payload.x_action
        eager_pred = ab.extract_prediction(eager_state)

        x_action = ab._embed_actions(action_latents)
        prepared_timestep = ab._prepare_timestep(action_timestep, batch_size)
        t_mod = ab.time_projection(ab.time_embedding(prepared_timestep))
        action_freqs = ab._get_rope_freqs(action_seq_len).to(device=x_action.device)
        context_emb, context_attn_mask = ab._prepare_context(
            context,
            context_mask,
            batch_size=batch_size,
            seq_len=action_seq_len,
            dtype=x_action.dtype,
            device=x_action.device,
        )
        video_k_tuple, video_v_tuple = driver.video_kv_cache_to_tuples(video_kv_cache)
        action_mask = torch.ones(
            (action_seq_len, video_seq_len + action_seq_len),
            dtype=torch.bool,
            device=x_action.device,
        )
        tensor_x = driver.run_action_with_video_cache_tensor_loop(
            x_action,
            t_mod,
            action_freqs,
            context_emb,
            context_attn_mask,
            action_mask,
            video_k_tuple,
            video_v_tuple,
        )
        tensor_pred = ab.action_decoder(tensor_x)

    assert torch.allclose(tensor_x, eager_x, atol=1e-6)
    assert torch.allclose(tensor_pred, eager_pred, atol=1e-6)


@pytest.mark.parametrize(
    "architecture, action_backbone, video_dim, expected_registry, expected_params",
    [
        pytest.param(
            {
                "name": "DualSystemCrossAttnArchitecture",
                "detach_bridge": True,
                "action_dim": 20,
            },
            {"dim": 128, "num_heads": 4},
            256,
            "DualSystemCrossAttnArchitecture",
            {"detach_bridge": True, "video_dim": 256, "dim": 128},
            id="dual_system_cross_attn",
        ),
        pytest.param(
            {
                "name": "SingleSystemMoEArchitecture",
                "action_dim": 20,
                "expert_ffn_dim": 512,
            },
            {},
            192,
            "SingleSystemMoEArchitecture",
            {"action_dim": 20, "expert_ffn_dim": 512, "video_dim": 192},
            id="single_system_moe",
        ),
    ],
)
def test_resolve_architecture_config_by_name(
    architecture, action_backbone, video_dim, expected_registry, expected_params
):
    from types import SimpleNamespace

    from openwam.model.architectures.registry import resolve_architecture_config

    model_cfg = SimpleNamespace(architecture=architecture, action_backbone=action_backbone)
    resolved = resolve_architecture_config(model_cfg, video_dim=video_dim)

    assert resolved.registry_name == expected_registry
    assert "name" not in resolved.params
    for key, value in expected_params.items():
        assert resolved.params[key] == value


def test_register_custom_architecture():
    """Verify that custom architectures can be registered."""
    from openwam.model.architectures.base import BaseWAMArchitecture
    from openwam.model.architectures.registry import ARCHITECTURE_REGISTRY, ARCHITECTURE_SUPPORT, register_architecture

    @register_architecture("test_custom")
    class TestArch(BaseWAMArchitecture):
        def __init__(self, cfg=None):
            super().__init__(cfg)

        def forward(self, noisy_actions, action_timestep, **_kw):
            return None, noisy_actions

        @property
        def action_dim(self):
            return 7

        @property
        def bridge_layers(self):
            return ()

    assert "test_custom" in ARCHITECTURE_REGISTRY
    assert ARCHITECTURE_SUPPORT["test_custom"].supported

    # Cleanup
    del ARCHITECTURE_REGISTRY["test_custom"]
    del ARCHITECTURE_SUPPORT["test_custom"]


def _make_freeze_stub_arch(**modules):
    """Build a minimal BaseWAMArchitecture stub exposing caller-named
    ``nn.Module`` children, so freeze_modules tests can attach arbitrary
    subtree shapes without repeating the stub-class boilerplate."""
    from openwam.model.architectures.base import BaseWAMArchitecture

    class _Arch(BaseWAMArchitecture):
        def __init__(self):
            super().__init__(cfg=None)
            for name, module in modules.items():
                setattr(self, name, module)

        def forward(self, *args, **kwargs):  # pragma: no cover - unused stub
            raise NotImplementedError

    return _Arch()


def test_freeze_modules_disables_grad_and_wrap_adds_no_grad():
    """``freeze_modules`` disables parameter ``requires_grad`` (for modules or
    individual parameters) while ``wrap_frozen_in_no_grad`` adds ``torch.no_grad``.

    Separating the two lets frozen weights pass gradients back to upstream
    trainable params (e.g. ``trajectory_embed`` / LoRA), while ``wrap_frozen_in_no_grad``
    explicitly or automatically drops backward graphs when no grad path exists.
    """
    from torch import nn

    arch = _make_freeze_stub_arch(frozen_mod=nn.Linear(3, 4), trainable_mod=nn.Linear(3, 4))
    arch.top_param = nn.Parameter(torch.randn(2, 3))
    frozen = arch.freeze_modules(["frozen_mod", "trainable_mod.bias", "top_param"])
    assert frozen == ["frozen_mod", "trainable_mod.bias", "top_param"]

    # 1) Module + individual parameter paths no longer require grad
    assert not any(p.requires_grad for p in arch.frozen_mod.parameters())
    assert arch.trainable_mod.weight.requires_grad is True
    assert arch.trainable_mod.bias.requires_grad is False
    assert arch.top_param.requires_grad is False

    # 2) Without no_grad wrapper, frozen module still passes grad from grad-tracking input
    x = torch.randn(2, 3, requires_grad=True)
    assert arch.frozen_mod(x).requires_grad is True

    # 3) Explicit wrap_frozen_in_no_grad wraps forward in no_grad + eval mode
    wrapped = arch.wrap_frozen_in_no_grad(["frozen_mod"])
    assert wrapped == ["frozen_mod"]
    assert arch.frozen_mod(x).requires_grad is False
    assert arch.frozen_mod.training is False
    assert arch.trainable_mod(x).requires_grad is True

    # 4) Idempotent — second call doesn't double-wrap
    wrapped_forward = arch.frozen_mod.forward
    arch.wrap_frozen_in_no_grad(["frozen_mod"])
    out = arch.frozen_mod(x)
    assert out.requires_grad is False
    assert arch.frozen_mod.forward is wrapped_forward


def test_freeze_modules_skips_unknown_and_empty_paths():
    """Freeze/no_grad lists silently skip missing or empty paths."""
    from torch import nn

    arch = _make_freeze_stub_arch(real=nn.Linear(2, 2))
    frozen = arch.freeze_modules(["", "real", "vlm_backbone.vlm_model", "does.not.exist"])
    assert frozen == ["real"]
    assert not any(p.requires_grad for p in arch.real.parameters())


def test_wrap_frozen_in_no_grad_covers_all_descendants():
    """Explicit ``wrap_frozen_in_no_grad`` must wrap forward on every submodule in
    the subtree, so calls that bypass the root (e.g. ``self.vlm_model.model(...)``)
    also see ``no_grad``.
    """
    from torch import nn

    class _Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(3, 4)

        def forward(self, x):
            return self.lin(x)

    class _Outer(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = _Inner()
            self.head = nn.Linear(4, 5)

        def forward(self, x):
            return self.head(self.inner(x))

    arch = _make_freeze_stub_arch(outer=_Outer())
    arch.freeze_modules(["outer"])
    arch.wrap_frozen_in_no_grad(["outer"])
    x = torch.randn(2, 3, requires_grad=True)
    # Top-level call: wrapped
    assert arch.outer(x).requires_grad is False
    # Nested submodule called directly (bypasses outer.forward): also wrapped
    assert arch.outer.inner(x).requires_grad is False
    # Leaf submodule called directly: also wrapped
    assert arch.outer.inner.lin(x).requires_grad is False


def test_wrap_no_grad_parent_blocks_trainable_child_grad():
    """Explicit subtree-level ``no_grad`` blocks descendants; auto mode skips them."""
    trunk = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))
    trunk.adapter = torch.nn.Linear(8, 4)

    arch = _make_freeze_stub_arch(trunk=trunk)
    assert any(p.requires_grad for p in arch.trunk.adapter.parameters())

    arch.wrap_frozen_in_no_grad(["trunk"])
    x = torch.randn(1, 8, requires_grad=True)
    out = arch.trunk.adapter(x)
    assert not out.requires_grad


def test_auto_wrap_no_grad_analyzes_grad_paths_dynamically(caplog):
    """``wrap_frozen_in_no_grad(None)`` keeps autograd alive when frozen weights sit
    downstream of trainable params (e.g. ``trajectory_embed -> frozen LLM``) while
    wrapping frozen branches receiving non-grad data (e.g. ``visual -> frozen ViT``).
    """
    import logging
    from torch import nn

    class _ProbeLinear(nn.Linear):
        def __init__(self, in_f: int, out_f: int):
            super().__init__(in_f, out_f)
            self.grad_enabled_calls: list[bool] = []

        def forward(self, input):
            self.grad_enabled_calls.append(torch.is_grad_enabled())
            return super().forward(input)

    arch = _make_freeze_stub_arch(
        vision=_ProbeLinear(4, 4),
        llm=_ProbeLinear(4, 4),
        head=nn.Linear(4, 2),
    )
    arch.query = nn.Parameter(torch.randn(1, 4))

    arch.freeze_modules(["vision", "llm"])
    maximal = arch.wrap_frozen_in_no_grad(None)
    assert set(maximal) == {"vision", "llm"}

    with caplog.at_level(logging.DEBUG, logger="openwam.model.architectures.base"):
        # Raw image (no grad) -> vision runs under torch.no_grad()
        img = torch.randn(1, 4)
        vis_out = arch.vision(img)
        assert vis_out.requires_grad is False
        assert arch.vision.training is False
        assert arch.vision.grad_enabled_calls == [False]
        assert "Auto no_grad [vision]: no_grad" in caplog.text

        # Trainable query (requires_grad) -> frozen llm passes gradient through
        mm = vis_out + arch.query
        llm_out = arch.llm(mm)
        assert llm_out.requires_grad is True
        assert arch.llm.training is True
        assert arch.llm.grad_enabled_calls == [True]
        assert "Auto no_grad [llm]: grad_passthrough" in caplog.text

        loss = arch.head(llm_out).sum()
        loss.backward()
        assert arch.query.grad is not None and arch.query.grad.abs().sum() > 0
        assert all(p.grad is None for p in arch.llm.parameters())
        assert all(p.grad is None for p in arch.vision.parameters())

        # Freeze query too + re-analyze -> llm also runs in no_grad on raw inputs
        caplog.clear()
        arch.freeze_modules(["vision", "llm", "query"])
        arch.wrap_frozen_in_no_grad(None)
        llm_out2 = arch.llm(arch.vision(img) + arch.query)
        assert llm_out2.requires_grad is False
        assert arch.llm.training is False
        assert arch.llm.grad_enabled_calls == [True, False]
        assert "Auto no_grad [llm]: no_grad" in caplog.text


class _GenerateStubScheduler:
    """Analytic flow-matching step shared by the generate() stub backbones."""

    num_train_timesteps = 1000

    @staticmethod
    def flow_step(model_output, sigma, sigma_next, sample):
        return sample + model_output * (sigma_next - sigma)


class _GenerateStubVideoBackbone(torch.nn.Module):
    scheduler = _GenerateStubScheduler()
    external_encoder = None

    @staticmethod
    def preprocess_input_for_inference(**_kwargs):
        return {"latents": torch.zeros(1, 1, 1, 1, 1)}


def _make_generate_stub_action_backbone(dim: int):
    class _GenerateStubActionBackbone(torch.nn.Module):
        scheduler = _GenerateStubScheduler()
        action_dim = dim
        bridge_layers = ()
        uses_proprioception = False

    return _GenerateStubActionBackbone


def _make_generate_stub_arch(*, forward, action_dim: int = 3):
    """Assemble a BaseWAMArchitecture stub around the generate() stub trio
    shared by the four base-generate tests. ``forward(arch, noisy_actions,
    action_timestep, **kwargs)`` lets each test record inputs or synthesize
    predictions."""
    from openwam.model.architectures.base import BaseWAMArchitecture

    action_cls = _make_generate_stub_action_backbone(action_dim)

    class _Arch(BaseWAMArchitecture):
        def __init__(self):
            super().__init__(cfg=None)
            self._device = torch.device("cpu")
            self._dtype = torch.float32
            self.video_backbone = _GenerateStubVideoBackbone()
            self.action_backbone = action_cls()

        def forward(self, noisy_actions, action_timestep, **kwargs):
            return forward(self, noisy_actions, action_timestep, **kwargs)

    return _Arch()


def test_base_generate_dit_cache_reuses_joint_action_prediction(monkeypatch):
    """A joint cache hit must skip the whole video/action forward."""

    from openwam.deploy.optimizations.dit_cache import DiTVelocityCache

    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", lambda: None)

    def _counting_forward(arch, noisy_actions, _action_timestep, **kwargs):
        arch.forward_calls += 1
        return torch.ones_like(kwargs["latents"]), torch.ones_like(noisy_actions) * 2

    arch = _make_generate_stub_arch(forward=_counting_forward)
    arch.forward_calls = 0
    cache = DiTVelocityCache(cosine_threshold=0.0)
    schedule = [(1000, 1000), (800, 800), (600, 600), (400, 400)]

    result = arch.generate(
        schedule=schedule,
        prompt="",
        num_frames=4,
        action_num_frames=4,
        seed=0,
        dit_cache=cache,
        decode_video=False,
    )

    assert arch.forward_calls == 2
    assert cache.stats["total_steps"] == 3
    assert cache.stats["total_skips"] == 1
    assert result["actions"].shape == (3, 3)


def test_base_generate_frozen_lag_stream_stays_in_forward_context(monkeypatch):
    """A sigma plateau (linear_offset delay) freezes a stream's *update* only: its
    tokens/timestep must stay in every forward, because v→a-visible attention
    masks (mutual / video_sees_action) read them."""

    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", lambda: None)

    forward_inputs = []
    flow_steps = []

    class _RecordingScheduler(_GenerateStubScheduler):
        @staticmethod
        def flow_step(model_output, sigma, sigma_next, sample):
            flow_steps.append((sigma, sigma_next))
            return _GenerateStubScheduler.flow_step(model_output, sigma, sigma_next, sample)

    def _recording_forward(arch, noisy_actions, action_timestep, **kwargs):
        forward_inputs.append((noisy_actions is not None, float(action_timestep.item())))
        return torch.zeros_like(kwargs["latents"]), torch.zeros_like(noisy_actions)

    arch = _make_generate_stub_arch(forward=_recording_forward)
    # Both stub backbones ride the recording scheduler, mirroring the shared
    # stub class the original test wired on either side (only the action
    # stream's flow_step is actually invoked by the denoising loop).
    arch.video_backbone.scheduler = _RecordingScheduler()
    arch.action_backbone.scheduler = _RecordingScheduler()

    class _RecordingCache:
        def __init__(self):
            self.action_updates = []

        def should_recompute(self, sigma, *, require_action=False):  # noqa: ARG002
            return True

        def update(self, velocity, sigma, action_velocity=None):  # noqa: ARG002
            self.action_updates.append(action_velocity is not None)

    # linear_offset=0.5 shape: sigma_a plateaus at 1.0 for the first
    # two transitions, then catches up.
    schedule = [(1000.0, 1000.0), (750.0, 1000.0), (500.0, 1000.0), (250.0, 500.0), (0.0, 0.0)]
    cache = _RecordingCache()

    result = arch.generate(
        schedule=schedule,
        prompt="",
        num_frames=4,
        action_num_frames=4,
        seed=0,
        dit_cache=cache,
        decode_video=False,
    )

    # Every step is a joint forward with action tokens present; the frozen
    # head rides t_a=1000 (the training grid's sigma=1 endpoint).
    assert forward_inputs == [(True, 1000.0), (True, 1000.0), (True, 1000.0), (True, 500.0)]
    # The plateau gates only the update: action flow_steps once it moves.
    assert flow_steps == [(1.0, 0.5), (0.5, 0.0)]
    # Plateau-step predictions are cached with the action branch present.
    assert cache.action_updates == [True, True, True, True]
    assert result["actions"].shape == (3, 3)


_PIN_ACTION_DIM = 8
_PIN_ACTIVE_IDX = [0, 2, 5]  # non-contiguous, mimics a unify_action scatter map
_PIN_INACTIVE_IDX = [1, 3, 4, 6, 7]


def _make_inactive_dim_probe_arch():
    """Fake arch whose forward emits huge garbage flow on the non-active action
    channels — an adversarial stand-in for the unsupervised padding-dim flow of
    a unify_action checkpoint. Records every action forward input."""

    def _probe_forward(arch, noisy_actions, _action_timestep, **kwargs):
        arch.seen_action_inputs.append(noisy_actions.detach().clone())
        pred = torch.empty_like(noisy_actions)
        pred[..., _PIN_ACTIVE_IDX] = 1.0
        pred[..., _PIN_INACTIVE_IDX] = 1000.0
        return torch.ones_like(kwargs["latents"]), pred

    arch = _make_generate_stub_arch(forward=_probe_forward, action_dim=_PIN_ACTION_DIM)
    arch.seen_action_inputs = []
    return arch


def test_base_generate_pins_inactive_action_dims_on_noise_path(monkeypatch):
    """Unsupervised (non-scattered) unified-action dims must ride the analytic
    sigma * eps0 noise path through the denoising loop instead of integrating
    unconstrained flow back into the next forward."""
    import numpy as np

    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", lambda: None)

    schedule = [(1000.0, 1000.0), (750.0, 750.0), (500.0, 500.0), (250.0, 250.0), (0.0, 0.0)]
    sigmas = [t_a / 1000.0 for _, t_a in schedule]
    gen_kwargs = dict(schedule=schedule, prompt="", num_frames=5, action_num_frames=5, seed=7, decode_video=False)
    eps0 = torch.randn(1, 4, _PIN_ACTION_DIM, generator=torch.Generator(device="cpu").manual_seed(7))

    baseline = _make_inactive_dim_probe_arch().generate(**gen_kwargs)["actions"]
    # Unpinned, the garbage flow drags inactive dims far off the noise path.
    assert np.abs(baseline[:, _PIN_INACTIVE_IDX]).max() > 100

    mask = torch.zeros(_PIN_ACTION_DIM, dtype=torch.bool)
    mask[_PIN_ACTIVE_IDX] = True
    pinned_arch = _make_inactive_dim_probe_arch()
    pinned = pinned_arch.generate(**gen_kwargs, active_action_mask=mask)["actions"]

    # Every forward saw inactive dims exactly on sigma_k * eps0 ...
    for k, seen in enumerate(pinned_arch.seen_action_inputs):
        torch.testing.assert_close(
            seen[..., _PIN_INACTIVE_IDX], sigmas[k] * eps0[..., _PIN_INACTIVE_IDX], rtol=0, atol=1e-7
        )
    # ... the final state lands exactly on 0 (sigma_end == 0) ...
    assert np.abs(pinned[:, _PIN_INACTIVE_IDX]).max() == 0.0
    # ... and active dims are untouched by the pin (input-independent fake pred).
    np.testing.assert_array_equal(pinned[:, _PIN_ACTIVE_IDX], baseline[:, _PIN_ACTIVE_IDX])


def test_base_generate_infers_inactive_dims_from_unify_normalizer(monkeypatch):
    """The pin auto-enables from the attached unify normalizer's scatter map and
    stays off for plain (non-unify) normalizers or width mismatches."""
    import numpy as np

    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", lambda: None)

    schedule = [(1000.0, 1000.0), (500.0, 500.0), (0.0, 0.0)]
    gen_kwargs = dict(schedule=schedule, prompt="", num_frames=5, action_num_frames=5, seed=7, decode_video=False)

    class _UnifyNormalizer:  # duck-types _UnifyAwareNormalizer's private surface
        _dst_index = np.asarray(_PIN_ACTIVE_IDX, dtype=np.int64)
        _unify_dim = _PIN_ACTION_DIM

        @staticmethod
        def unnormalize(x):
            return x  # keep the unified width so inactive dims stay observable

    baseline = _make_inactive_dim_probe_arch().generate(**gen_kwargs)["actions"]

    mask = torch.zeros(_PIN_ACTION_DIM, dtype=torch.bool)
    mask[_PIN_ACTIVE_IDX] = True
    explicit = _make_inactive_dim_probe_arch().generate(**gen_kwargs, active_action_mask=mask)["actions"]

    auto_arch = _make_inactive_dim_probe_arch()
    auto_arch.attach_normalizer(_UnifyNormalizer())
    np.testing.assert_array_equal(auto_arch.generate(**gen_kwargs)["actions"], explicit)

    class _PlainNormalizer:
        @staticmethod
        def unnormalize(x):
            return x

    plain_arch = _make_inactive_dim_probe_arch()
    plain_arch.attach_normalizer(_PlainNormalizer())
    np.testing.assert_array_equal(plain_arch.generate(**gen_kwargs)["actions"], baseline)

    class _MismatchNormalizer(_UnifyNormalizer):
        _unify_dim = _PIN_ACTION_DIM + 1

    mismatch_arch = _make_inactive_dim_probe_arch()
    mismatch_arch.attach_normalizer(_MismatchNormalizer())
    np.testing.assert_array_equal(mismatch_arch.generate(**gen_kwargs)["actions"], baseline)
