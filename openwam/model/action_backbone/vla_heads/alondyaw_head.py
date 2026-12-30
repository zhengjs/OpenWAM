"""Alon/Dyaw kinematic control head with optional Lightning Attention layers."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from openwam.model.action_backbone.vla_heads.base import VLAActionHead
from openwam.utils.kinematics import (
    body_axay_from_traj,
    body_vel_from_traj,
    integrate_state_torch,
)

__all__ = [
    "DynamicTanh",
    "NaiveLightningAttention",
    "LightningAttentionBlock",
    "AlonDyawActionHead",
    "masked_smooth_l1_loss",
]


def masked_smooth_l1_loss(
    prediction: Tensor,
    target: Tensor,
    *,
    beta: float = 0.1,
    mask: Optional[Tensor] = None,
    step_weights: Optional[Tensor] = None,
    sample_weights: Optional[Tensor] = None,
) -> Tensor:
    """Mean SmoothL1 over valid elements with optional per-step and per-sample weights."""
    pred_f = prediction.float()
    tgt_f = target.to(device=pred_f.device, dtype=torch.float32)
    if pred_f.shape != tgt_f.shape:
        raise ValueError(f"Prediction shape {tuple(pred_f.shape)} != target shape {tuple(tgt_f.shape)}")

    error = F.smooth_l1_loss(pred_f, tgt_f, beta=float(beta), reduction="none")
    weights = torch.ones_like(error)
    if mask is not None:
        valid = mask.to(device=error.device, dtype=torch.float32)
        if valid.dim() == error.dim() - 1:
            valid = valid.unsqueeze(-1).expand_as(error)
        elif valid.shape != error.shape:
            # Support per-dim masks whose trailing width exceeds target width (e.g. [B, T, 3] vs [B, T, 2]).
            if valid.dim() == error.dim() and valid.shape[:-1] == error.shape[:-1] and valid.shape[-1] > error.shape[-1]:
                valid = valid[..., : error.shape[-1]]
            else:
                raise ValueError(f"action_mask shape {tuple(valid.shape)} != tensor shape {tuple(error.shape)}")
        if not bool((valid > 0).any()):
            raise ValueError("action_mask contains no valid targets")
        weights = weights * valid

    if step_weights is not None:
        sw = step_weights.to(device=error.device, dtype=torch.float32).view(1, -1, 1)
        weights = weights * sw

    if sample_weights is None:
        return (error * weights).sum() / weights.sum().clamp(min=1.0)

    from openwam.model.architectures.utils.common import reduce_weighted_loss

    per_sample_num = (error * weights).sum(dim=(1, 2))
    per_sample_den = weights.sum(dim=(1, 2)).clamp(min=1.0)
    per_sample = per_sample_num / per_sample_den
    return reduce_weighted_loss(per_sample, sample_weights)


class DynamicTanh(nn.Module):
    """Learnable elementwise tanh normalization layer."""

    def __init__(self, channels: int, alpha_init: float = 0.5, eps: float = 1e-5):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init)
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return self.weight * torch.tanh(self.alpha * x) + self.bias


class NaiveLightningAttention(nn.Module):
    """Linear attention block using SiLU-activated QKV and gated output projection."""

    def __init__(self, dim: int, num_heads: int = 8) -> None:
        super().__init__()
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")

        self.num_heads = int(num_heads)
        self.head_dim = int(dim) // self.num_heads
        self.qkv_proj = nn.Linear(dim, dim * 3, bias=False)
        self.output_gate = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.norm = DynamicTanh(dim)
        self.act = nn.SiLU()
        self.register_buffer("qk_scale", torch.tensor(1.0 / math.sqrt(self.head_dim)))

    def forward(self, hidden_states: Tensor) -> Tensor:
        bsz, seq_len, dim = hidden_states.size()
        qkv = self.act(self.qkv_proj(hidden_states))
        qkv = qkv.view(bsz, seq_len, self.num_heads, 3 * self.head_dim)
        q, k, v = torch.split(qkv, self.head_dim, dim=3)
        q = q.permute(0, 2, 1, 3).contiguous()
        k = k.permute(0, 2, 1, 3).contiguous()
        v = v.permute(0, 2, 1, 3).contiguous()

        scale = self.qk_scale.to(dtype=q.dtype)
        q = q * scale
        k = k * scale

        kv = torch.matmul(k.transpose(-1, -2), v)
        output = torch.matmul(q, kv)
        output = output.permute(0, 2, 1, 3).reshape(bsz, seq_len, dim)
        output = self.norm(output)
        output = torch.sigmoid(self.output_gate(hidden_states)) * output
        return self.out_proj(output)


class LightningAttentionBlock(nn.Module):
    """Pre-norm Lightning Attention layer followed by a SiLU feedforward block."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = NaiveLightningAttention(dim, num_heads=num_heads)
        self.linear1 = nn.Linear(dim, dim, bias=True)
        self.linear2 = nn.Linear(dim, dim, bias=True)
        self.norm1 = DynamicTanh(dim)
        self.norm2 = DynamicTanh(dim)
        self.resid_dropout1 = nn.Dropout(dropout)
        self.resid_dropout2 = nn.Dropout(dropout)
        self.ffd_dropout = nn.Dropout(dropout)
        self.activation = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        attn_out = self.attn(self.norm1(x))
        x = x + self.resid_dropout1(attn_out)
        ffn_out = self.linear2(self.ffd_dropout(self.activation(self.linear1(self.norm2(x)))))
        x = x + self.resid_dropout2(ffn_out)
        return x


class AlonDyawActionHead(VLAActionHead):
    """Predict physical ``(a_lon, dyaw)`` controls and integrate to ego-frame trajectories.

    Set ``num_decoder_layer=0`` for a pure MLP head, or ``> 0`` to prepend
    pre-norm Lightning Attention blocks before the MLP projection.
    """

    outputs_physical_units: bool = True
    requires_kinematic_supervision: bool = True

    def __init__(
        self,
        *,
        input_channels: int = 1536,
        action_horizon: int = 60,
        channels_list: Optional[Sequence[int]] = None,
        num_heads: int = 8,
        num_decoder_layer: int = 5,
        dropout: float = 0.1,
        dyaw_output_scale: float = 0.1,
        trajectory_frequency: float = 10.0,
        use_trapezoidal_dyaw: bool = True,
        use_fp32_traj_head: bool = False,
        smooth_l1_beta: float = 0.1,
        loss_weight_traj: float = 1.5,
        loss_weight_vxvy: float = 0.2,
        loss_weight_alon: float = 1.0,
        loss_weight_dyaw: float = 20.0,
        traj_decay_start_step: int = 6,
        traj_decay_gamma: float = 0.976,
        output_head_logits: bool = False,
        normalize_input: bool = False,
    ) -> None:
        super().__init__()
        self._input_channels = int(input_channels)
        self._action_horizon = int(action_horizon)
        self._action_dim = 3  # integrated ego-frame (x, y, yaw)
        self.num_decoder_layer = int(num_decoder_layer)
        if self.num_decoder_layer < 0:
            raise ValueError(f"num_decoder_layer must be >= 0, got {num_decoder_layer}")
        self.dyaw_output_scale = float(dyaw_output_scale)
        self.trajectory_frequency = float(trajectory_frequency)
        if self.trajectory_frequency <= 0.0:
            raise ValueError(f"trajectory_frequency must be positive, got {trajectory_frequency}")
        self.time_diff = 1.0 / self.trajectory_frequency
        self.use_trapezoidal_dyaw = bool(use_trapezoidal_dyaw)
        self.use_fp32_traj_head = bool(use_fp32_traj_head)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.loss_weight_traj = float(loss_weight_traj)
        self.loss_weight_vxvy = float(loss_weight_vxvy)
        self.loss_weight_alon = float(loss_weight_alon)
        self.loss_weight_dyaw = float(loss_weight_dyaw)
        self.traj_decay_start_step = int(traj_decay_start_step)
        self.traj_decay_gamma = float(traj_decay_gamma)
        self.output_head_logits = bool(output_head_logits)
        # LayerNorm on the raw backbone hidden states before the MLP. The frozen-VLM
        # query features have norm ~100+ per token with a large sample-independent
        # component; feeding them raw makes the ReLU layer die (all units off ->
        # exactly-zero output and gradient) after any large early step, and slows
        # the readout by ~10x. Off by default so existing checkpoints load strict.
        self.normalize_input = bool(normalize_input)
        self.last_loss_components: Dict[str, Tensor] = {}
        self.last_prediction: Dict[str, Tensor] = {}

        self.blocks = nn.ModuleList(
            [
                LightningAttentionBlock(dim=self._input_channels, num_heads=num_heads, dropout=dropout)
                for _ in range(self.num_decoder_layer)
            ]
        )

        widths = list(channels_list) if channels_list is not None else [self._input_channels]
        hidden_layers: List[nn.Module] = []
        prev_channels = self._input_channels
        for width in widths:
            hidden_layers.append(nn.Linear(prev_channels, int(width), bias=True))
            hidden_layers.append(nn.ReLU(inplace=True))
            prev_channels = int(width)
        self.hidden_layers = nn.Sequential(*hidden_layers)
        self.output_layer = nn.Linear(prev_channels, 2, bias=False)
        self.input_norm: nn.Module = nn.LayerNorm(self._input_channels) if self.normalize_input else nn.Identity()

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def action_horizon(self) -> int:
        return self._action_horizon

    def _predict_controls(self, encoder_hidden_states: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        embeds = encoder_hidden_states
        if embeds.shape[-1] != self._input_channels:
            raise ValueError(
                f"{type(self).__name__} input dim mismatch: got {embeds.shape[-1]}, "
                f"expected input_channels={self._input_channels}."
            )
        if self.normalize_input:
            # In the module dtype: trainable params stay fp32 under autocast in
            # training, while a bf16 eval / deploy build needs bf16 input for the blocks.
            embeds = self.input_norm(embeds.to(self.input_norm.weight.dtype))
        for blk in self.blocks:
            embeds = blk(embeds)

        device = embeds.device
        device_type = device.type if device.type in ("cuda", "cpu", "mps") else "cpu"
        if self.use_fp32_traj_head:
            with torch.amp.autocast(device_type=device_type, enabled=False):
                hiddens = self.hidden_layers(embeds.float())
                raw = self.output_layer(hiddens)
        else:
            hiddens = self.hidden_layers(embeds)
            raw = self.output_layer(hiddens)
        pred_alon = raw[..., 0:1]
        pred_dyaw = raw[..., 1:2] * self.dyaw_output_scale
        return hiddens, pred_alon, pred_dyaw

    def _build_traj_step_weights(self, horizon: int, device: torch.device) -> Optional[Tensor]:
        if self.traj_decay_gamma >= 1.0 or horizon <= self.traj_decay_start_step:
            return None
        steps = torch.arange(horizon, device=device, dtype=torch.float32)
        exponents = (steps - float(self.traj_decay_start_step)).clamp(min=0.0)
        return self.traj_decay_gamma ** exponents

    def predict_full(
        self,
        encoder_hidden_states: Tensor,
        *,
        ego_current_state: Optional[Tensor] = None,
        state: Optional[Tensor] = None,
        encoder_attention_mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Run control prediction and fp32 kinematic rollout; return all physical outputs."""
        if ego_current_state is None:
            raise ValueError(f"{type(self).__name__} requires `ego_current_state` ([B, 6] or [B, 1, 6]).")
        hiddens, pred_alon, pred_dyaw = self._predict_controls(encoder_hidden_states)
        state8_full = integrate_state_torch(
            pred_alon,
            pred_dyaw,
            ego_current_state,
            self.time_diff,
            use_trapezoidal_dyaw=self.use_trapezoidal_dyaw,
        )
        state8 = state8_full[:, 1:, :]  # drop current frame index 0 -> [B, T, 8]
        waypoints = state8[:, :, :2]
        yaw = state8[:, :, 2:3]
        vlon = state8[:, :, 4:5]
        vxvy = body_vel_from_traj(state8)
        alon_f32 = pred_alon.to(torch.float32)
        dyaw_f32 = pred_dyaw.to(torch.float32)
        axay = body_axay_from_traj(state8, alon_f32)
        outputs: Dict[str, Tensor] = {
            "traj": torch.cat([waypoints, yaw], dim=-1),
            "waypoints": waypoints,
            "vxvy": vxvy,
            "vlon": vlon,
            "yaw": yaw,
            "alon": alon_f32,
            "dyaw": dyaw_f32,
            "axay": axay,
            "state8": state8,
        }
        if self.output_head_logits:
            outputs["logits"] = hiddens
        return outputs

    def predict_action(
        self,
        encoder_hidden_states: Union[Tensor, list[Tensor]],
        *,
        state: Optional[Tensor] = None,
        encoder_attention_mask: Optional[Tensor] = None,
        ego_current_state: Optional[Tensor] = None,
    ) -> Tensor:
        """Return physical ego-frame trajectory ``[B, T, 3]`` ``(x, y, yaw)``."""
        assert isinstance(encoder_hidden_states, Tensor)
        return self.predict_full(
            encoder_hidden_states,
            ego_current_state=ego_current_state,
            state=state,
            encoder_attention_mask=encoder_attention_mask,
        )["traj"]

    def compute_loss(
        self,
        encoder_hidden_states: Union[Tensor, list[Tensor]],
        actions: Tensor,
        *,
        state: Optional[Tensor] = None,
        encoder_attention_mask: Optional[Tensor] = None,
        action_mask: Optional[Tensor] = None,
        sample_weights: Optional[Tensor] = None,
        gt_future_trajectory: Optional[Tensor] = None,
        gt_future_vxvy: Optional[Tensor] = None,
        gt_future_alon: Optional[Tensor] = None,
        gt_future_dyaw: Optional[Tensor] = None,
        ego_current_state: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute weighted SmoothL1 loss over physical ``(xy, vxvy, a_lon, dyaw)``."""
        assert isinstance(encoder_hidden_states, Tensor)
        missing = [
            name
            for name, val in (
                ("gt_future_trajectory", gt_future_trajectory),
                ("gt_future_vxvy", gt_future_vxvy),
                ("gt_future_alon", gt_future_alon),
                ("gt_future_dyaw", gt_future_dyaw),
                ("ego_current_state", ego_current_state),
            )
            if val is None
        ]
        if missing:
            raise ValueError(
                f"{type(self).__name__}.compute_loss missing required physical supervision fields: {missing}"
            )

        out = self.predict_full(
            encoder_hidden_states,
            ego_current_state=ego_current_state,
            state=state,
            encoder_attention_mask=encoder_attention_mask,
        )
        horizon = out["waypoints"].shape[1]
        step_weights = self._build_traj_step_weights(horizon, out["waypoints"].device)

        loss_traj = masked_smooth_l1_loss(
            out["waypoints"],
            gt_future_trajectory,
            beta=self.smooth_l1_beta,
            mask=action_mask,
            step_weights=step_weights,
            sample_weights=sample_weights,
        )
        loss_vxvy = masked_smooth_l1_loss(
            out["vxvy"],
            gt_future_vxvy,
            beta=self.smooth_l1_beta,
            mask=action_mask,
            sample_weights=sample_weights,
        )
        loss_alon = masked_smooth_l1_loss(
            out["alon"],
            gt_future_alon,
            beta=self.smooth_l1_beta,
            mask=action_mask,
            sample_weights=sample_weights,
        )
        loss_dyaw = masked_smooth_l1_loss(
            out["dyaw"],
            gt_future_dyaw,
            beta=self.smooth_l1_beta,
            mask=action_mask,
            sample_weights=sample_weights,
        )
        self.last_loss_components = {
            "loss_traj": loss_traj.detach(),
            "loss_vxvy": loss_vxvy.detach(),
            "loss_alon": loss_alon.detach(),
            "loss_dyaw": loss_dyaw.detach(),
        }
        # Detached per-step predictions of the last forward (visualizers / diagnostics).
        self.last_prediction = {
            "waypoints": out["waypoints"].detach(),
            "alon": out["alon"].detach(),
            "dyaw": out["dyaw"].detach(),
        }
        return (
            self.loss_weight_traj * loss_traj
            + self.loss_weight_vxvy * loss_vxvy
            + self.loss_weight_alon * loss_alon
            + self.loss_weight_dyaw * loss_dyaw
        )
