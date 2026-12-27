"""Unit and integration tests for kinematics, AlonDyaw heads, and trailing-tokens connector."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from openwam.contracts.model_contract import BackboneOutput
from openwam.model.action_backbone.vla_heads import AlonDyawActionHead, build_vla_action_head
from openwam.model.architectures.connectors.last_hidden_trailing_tokens import (
    LastHiddenTrailingTokensConnector,
)
from openwam.model.vlm_backbone.qwen3_vl.modeling import Qwen3VLConfig, Qwen3VLForConditionalGeneration
from openwam.model.vlm_backbone.vision_encoders import QwenStandardVisionEncoder
from openwam.utils.kinematics import (
    body_axay_from_traj,
    body_vel_from_traj,
    integrate_state as integrate_state_np,
    integrate_state_torch,
)


@pytest.mark.parametrize("use_trapezoidal_dyaw", [False, True])
def test_integrate_state_torch_matches_numpy_reference(use_trapezoidal_dyaw: bool):
    rng = np.random.default_rng(42)
    bsz, horizon, dt = 3, 60, 0.1
    alon_np = rng.uniform(-2.0, 2.0, size=(bsz, horizon, 1)).astype(np.float32)
    dyaw_np = rng.uniform(-0.3, 0.3, size=(bsz, horizon, 1)).astype(np.float32)
    ego_np = rng.uniform(-1.0, 1.0, size=(bsz, 6)).astype(np.float32)
    ego_np[:, 3] = np.abs(ego_np[:, 3]) + 5.0  # positive forward speed

    out_torch = integrate_state_torch(
        torch.from_numpy(alon_np),
        torch.from_numpy(dyaw_np),
        torch.from_numpy(ego_np),
        dt,
        use_trapezoidal_dyaw=use_trapezoidal_dyaw,
    ).numpy()

    for b in range(bsz):
        ref = integrate_state_np(
            alon_np[b, :, 0],
            dyaw_np[b, :, 0],
            ego_np[b],
            dt,
            use_trapezoidal_dyaw=use_trapezoidal_dyaw,
            dtype=np.float32,
        )
        np.testing.assert_allclose(out_torch[b], ref, rtol=1e-4, atol=1e-4)


def test_integrate_state_torch_is_differentiable_without_inplace_errors():
    alon = torch.randn(2, 12, 1, requires_grad=True)
    dyaw = torch.randn(2, 12, 1, requires_grad=True)
    ego = torch.tensor(
        [
            [0.0, 0.0, 0.0, 8.0, 0.1, 0.02],
            [0.0, 0.0, 0.0, 5.0, -0.2, -0.01],
        ]
    )
    traj = integrate_state_torch(alon, dyaw, ego, delta_t=0.1, use_trapezoidal_dyaw=True)
    future = traj[:, 1:, :]
    vel = body_vel_from_traj(future)
    axay = body_axay_from_traj(future, alon)
    loss = future[:, :, :2].sum() + vel.sum() + axay.sum()
    loss.backward()
    assert alon.grad is not None and torch.isfinite(alon.grad).all() and alon.grad.abs().sum() > 0
    assert dyaw.grad is not None and torch.isfinite(dyaw.grad).all() and dyaw.grad.abs().sum() > 0


@pytest.mark.parametrize("model_type", ["AlonDyawMLP", "AlonDyawLightning"])
def test_alondyaw_head_forward_loss_backward_and_missing_gt_fail_fast(model_type: str):
    torch.manual_seed(0)
    bsz, horizon, hidden = 2, 12, 64
    head = build_vla_action_head(
        {
            "action_model_type": model_type,
            "input_channels": hidden,
            "action_horizon": horizon,
            "trajectory_frequency": 10.0,
            "use_trapezoidal_dyaw": True,
            "dyaw_output_scale": 0.1,
            "num_heads": 8,
            "num_decoder_layer": 2,
            "traj_decay_start_step": 6,
            "traj_decay_gamma": 0.976,
        }
    )
    assert head.outputs_physical_units is True
    assert head.requires_kinematic_supervision is True

    embeds = torch.randn(bsz, horizon, hidden, requires_grad=True)
    ego = torch.zeros(bsz, 6)
    ego[:, 3] = 6.0
    gt_alon = torch.randn(bsz, horizon, 1) * 0.5
    gt_dyaw = torch.randn(bsz, horizon, 1) * 0.05
    gt_traj = integrate_state_torch(gt_alon, gt_dyaw, ego, 0.1, use_trapezoidal_dyaw=True)[:, 1:, :]
    gt_xy = gt_traj[:, :, :2]
    gt_vxvy = body_vel_from_traj(gt_traj)
    mask = torch.ones(bsz, horizon, dtype=torch.bool)
    mask[0, -2:] = False

    full = head.predict_full(embeds, ego_current_state=ego)
    assert full["traj"].shape == (bsz, horizon, 3)
    assert full["waypoints"].shape == (bsz, horizon, 2)
    assert full["vxvy"].shape == (bsz, horizon, 2)
    assert full["vlon"].shape == (bsz, horizon, 1)
    assert full["yaw"].shape == (bsz, horizon, 1)
    assert full["alon"].shape == (bsz, horizon, 1)
    assert full["dyaw"].shape == (bsz, horizon, 1)
    assert full["axay"].shape == (bsz, horizon, 2)
    assert full["state8"].shape == (bsz, horizon, 8)
    torch.testing.assert_close(full["yaw"], full["state8"][:, :, 2:3])
    torch.testing.assert_close(full["dyaw"], full["state8"][:, :, 3:4])

    loss = head.compute_loss(
        embeds,
        gt_xy,
        action_mask=mask,
        gt_future_trajectory=gt_xy,
        gt_future_vxvy=gt_vxvy,
        gt_future_alon=gt_alon,
        gt_future_dyaw=gt_dyaw,
        ego_current_state=ego,
    )
    assert torch.isfinite(loss)
    assert set(head.last_loss_components.keys()) == {"loss_traj", "loss_vxvy", "loss_alon", "loss_dyaw"}
    loss.backward()
    assert embeds.grad is not None and torch.isfinite(embeds.grad).all() and embeds.grad.abs().sum() > 0

    with pytest.raises(ValueError, match="gt_future_vxvy"):
        head.compute_loss(
            embeds.detach(),
            gt_xy,
            gt_future_trajectory=gt_xy,
            gt_future_alon=gt_alon,
            gt_future_dyaw=gt_dyaw,
            ego_current_state=ego,
        )


def test_alondyaw_dyaw_output_scale_and_traj_decay():
    head = AlonDyawActionHead(
        input_channels=16,
        action_horizon=10,
        num_decoder_layer=0,
        dyaw_output_scale=0.1,
        traj_decay_start_step=6,
        traj_decay_gamma=0.5,
    )
    sw = head._build_traj_step_weights(10, torch.device("cpu"))
    assert sw is not None
    expected = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.25, 0.125]
    torch.testing.assert_close(sw, torch.tensor(expected))
    assert len(head.blocks) == 0


def test_qwen_backbones_stay_pure_without_query_kwargs():
    import inspect

    from openwam.model.vlm_backbone.qwen2_5_vl_backbone import Qwen2_5VLBackbone
    from openwam.model.vlm_backbone.qwen3_5_backbone import Qwen3_5Backbone
    from openwam.model.vlm_backbone.qwen3_vl_backbone import Qwen3VLBackbone
    from openwam.model.vlm_backbone.qwen_vl_base_backbone import QwenBaseVLMBackbone

    for cls in (QwenBaseVLMBackbone, Qwen2_5VLBackbone, Qwen3_5Backbone, Qwen3VLBackbone):
        for fn_name in ("forward_hidden_states", "forward_hidden_states_and_loss"):
            params = inspect.signature(getattr(cls, fn_name)).parameters
            assert "extra_query_embeds" not in params


def test_last_hidden_trailing_tokens_connector():
    conn = LastHiddenTrailingTokensConnector(action_horizon=4)
    assert conn.required_backbone_layers is None
    hidden = torch.arange(2 * 7 * 3, dtype=torch.float32).view(2, 7, 3)
    out = conn(BackboneOutput(last_hidden_state=hidden, context_mask=torch.ones(2, 7, dtype=torch.bool)))
    torch.testing.assert_close(out.condition_tokens[0], hidden[:, -4:, :])
    assert out.condition_mask.shape == (2, 4)

    with pytest.raises(ValueError, match="smaller than action_horizon"):
        conn(BackboneOutput(last_hidden_state=hidden[:, :2, :], context_mask=torch.ones(2, 2, dtype=torch.bool)))

    # Appended-query invariant: ids without exactly action_horizon appended query
    # positions must fail fast instead of silently conditioning on real tokens.
    ids = torch.zeros(2, 7, dtype=torch.long)
    appended_ids = torch.zeros(2, 7 + 4, dtype=torch.long)
    ok = conn(
        BackboneOutput(last_hidden_state=hidden, context_mask=torch.ones(2, 7, dtype=torch.bool)),
        input_ids=appended_ids,
        orig_input_ids=ids,
    )
    torch.testing.assert_close(ok.condition_tokens[0], hidden[:, -4:, :])
    with pytest.raises(ValueError, match="appended query tokens"):
        conn(
            BackboneOutput(last_hidden_state=hidden, context_mask=torch.ones(2, 7, dtype=torch.bool)),
            input_ids=ids,
            orig_input_ids=ids,
        )


def test_qwen3_vl_native_with_left_padding_and_appended_query_embeds():
    torch.manual_seed(0)
    cfg = Qwen3VLConfig(
        image_token_id=4,
        video_token_id=5,
        vision_start_token_id=2,
        vision_end_token_id=3,
        tie_word_embeddings=False,
        _attn_implementation="eager",
        text_config={
            "vocab_size": 256,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rope_parameters": {
                "mrope_section": [4, 6, 6],
                "mrope_interleaved": True,
                "rope_theta": 10000.0,
            },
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
            "deepstack_visual_indexes": [0],
            "_attn_implementation": "eager",
        },
    )
    model = Qwen3VLForConditionalGeneration(cfg).to(dtype=torch.float32)
    vis = QwenStandardVisionEncoder(model.model.visual).pack_multiview_frames(
        pixel_values_by_cam={"cam_front": torch.rand(2, 4, 3, 32, 32)},
    )
    input_ids = torch.tensor(
        [
            [0, 0, 10, 2, 4, 4, 3, 11],
            [10, 11, 12, 2, 4, 4, 3, 13],
        ],
        dtype=torch.long,
    )
    attn_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    q_len = 5
    queries = torch.randn(2, q_len, 128, requires_grad=True)
    text_embeds = model.get_input_embeddings()(input_ids)
    inputs_embeds = torch.cat([text_embeds, queries], dim=1)
    padded_ids = torch.cat([input_ids, torch.zeros(2, q_len, dtype=torch.long)], dim=1)
    padded_mask = torch.cat([attn_mask, torch.ones(2, q_len, dtype=torch.long)], dim=1)
    mm_types = (padded_ids == 4).to(torch.int32)

    out = model.model(
        input_ids=padded_ids,
        inputs_embeds=inputs_embeds,
        attention_mask=padded_mask,
        pixel_values=vis.pixel_values,
        image_grid_thw=vis.grid_thw,
        mm_token_type_ids=mm_types,
        use_cache=False,
    )
    assert out.last_hidden_state.shape == (2, 8 + q_len, 128)
    loss = out.last_hidden_state[:, -q_len:, :].sum()
    loss.backward()
    assert queries.grad is not None and torch.isfinite(queries.grad).all() and queries.grad.abs().sum() > 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN/Inf grad in {name}"
