"""Arc-length kinematic rollout shared by data validation and model heads.

Implements 10-point Gauss-Legendre quadrature over piecewise-linear speed
profiles in both NumPy (``integrate_state``) and differentiable out-of-place
PyTorch (``integrate_state_torch``). State layout ``[..., T+1, 8]`` is
``(x, y, yaw, dyaw, v, a, dkappa, j)`` in the current ego frame with initial
pose at the origin.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    import torch
    from torch import Tensor

__all__ = [
    "GAUSS_ORDER",
    "integrate_state",
    "integrate_state_torch",
    "body_vel_from_traj",
    "body_axay_from_traj",
]

GAUSS_ORDER = 10

_GAUSS_X = (
    1.48874338981631210881e-01,
    -1.48874338981631210881e-01,
    4.33395394129247190794e-01,
    -4.33395394129247190794e-01,
    6.79409568299024406207e-01,
    -6.79409568299024406207e-01,
    8.65063366688984510759e-01,
    -8.65063366688984510759e-01,
    9.73906528517171720066e-01,
    -9.73906528517171720066e-01,
)

_GAUSS_W = (
    2.95524224714752870187e-01,
    2.95524224714752870187e-01,
    2.69266719309996355105e-01,
    2.69266719309996355105e-01,
    2.19086362515982044000e-01,
    2.19086362515982044000e-01,
    1.49451349150580593150e-01,
    1.49451349150580593150e-01,
    6.66713443086881375920e-02,
    6.66713443086881375920e-02,
)

_GAUSS_X_NP = np.array(_GAUSS_X, dtype=np.float64)
_GAUSS_W_NP = np.array(_GAUSS_W, dtype=np.float64)


def integrate_state(
    alon: np.ndarray,
    dyaw: np.ndarray,
    ego_current_state: np.ndarray,
    delta_t: float,
    use_trapezoidal_dyaw: bool = False,
    dtype: Optional[np.dtype] = None,
) -> np.ndarray:
    """Roll a future ``(a_lon, dyaw)`` control sequence out to a trajectory (NumPy).

    Args:
        alon: ``[T]`` future longitudinal accelerations (m/s^2).
        dyaw: ``[T]`` future yaw rates (rad/s).
        ego_current_state: ``[6]`` ``(x, y, yaw, v, a, dyaw)`` at the current frame.
            Only ``v``, ``a``, and ``dyaw`` seed the rollout; pose starts at zero.
        delta_t: Interval length in seconds.
        use_trapezoidal_dyaw: Linearly interpolate ``dyaw`` across each interval.
        dtype: Output dtype (default ``float32``).

    Returns:
        ``[T + 1, 8]`` ``(x, y, yaw, dyaw, v, a, dkappa, j)``.
    """
    out_dtype = np.float32 if dtype is None else dtype
    alon = np.asarray(alon, dtype=np.float64).reshape(-1)
    dyaw = np.asarray(dyaw, dtype=np.float64).reshape(-1)
    current = np.asarray(ego_current_state, dtype=np.float64).reshape(-1)
    if current.shape[0] != 6:
        raise ValueError(f"kinematics: ego_current_state must be [6] (x, y, yaw, v, a, dyaw), got {current.shape}")
    if alon.shape != dyaw.shape:
        raise ValueError(f"kinematics: alon {alon.shape} and dyaw {dyaw.shape} must have the same length")
    dt = float(delta_t)
    if dt <= 0.0:
        raise ValueError(f"kinematics: delta_t must be positive, got {delta_t}")

    horizon = alon.shape[0]
    traj = np.zeros((horizon + 1, 8), dtype=np.float64)
    traj[0, 3] = current[5]  # dyaw0
    traj[0, 4] = current[3]  # v0
    traj[0, 5] = current[4]  # a0
    if horizon == 0:
        return traj.astype(out_dtype)
    traj[1:, 5] = alon
    traj[1:, 3] = dyaw

    # Jerk per interval aligned with interval start index.
    acc_knots = np.concatenate([[current[4]], alon])
    jerk = (acc_knots[1:] - acc_knots[:-1]) / dt
    traj[:-1, 7] = jerk

    a = traj[:-1, 5]
    j = traj[:-1, 7]
    rate = traj[:-1, 3]
    drate = (traj[1:, 3] - rate) / dt

    dv = a * dt + 0.5 * j * dt * dt
    v0 = traj[0, 4]
    v_start = np.concatenate([[v0], v0 + np.cumsum(dv)[:-1]])
    v_next = v_start + dv

    dtheta = rate * dt
    if use_trapezoidal_dyaw:
        dtheta = dtheta + 0.5 * drate * dt * dt
    theta0 = traj[0, 2]
    theta_start = np.concatenate([[theta0], theta0 + np.cumsum(dtheta)[:-1]])
    theta_next = theta_start + dtheta

    half_dt = 0.5 * dt
    nodes = half_dt * _GAUSS_X_NP + half_dt  # [G] in [0, dt]
    vel_nodes = v_start[:, None] + a[:, None] * nodes + 0.5 * j[:, None] * nodes**2
    theta_nodes = theta_start[:, None] + rate[:, None] * nodes
    if use_trapezoidal_dyaw:
        theta_nodes = theta_nodes + 0.5 * drate[:, None] * nodes**2

    dx = (vel_nodes * np.cos(theta_nodes) * _GAUSS_W_NP).sum(axis=-1) * half_dt
    dy = (vel_nodes * np.sin(theta_nodes) * _GAUSS_W_NP).sum(axis=-1) * half_dt

    traj[1:, 4] = v_next
    traj[1:, 2] = theta_next
    traj[:, 0] = np.concatenate([[traj[0, 0]], traj[0, 0] + np.cumsum(dx)])
    traj[:, 1] = np.concatenate([[traj[0, 1]], traj[0, 1] + np.cumsum(dy)])
    return traj.astype(out_dtype)


def _normalize_ego_state_torch(ego_current_state: "Tensor") -> "Tensor":
    """Normalize ``ego_current_state`` to shape ``[B, 6]``."""
    if ego_current_state.ndim == 3:
        if ego_current_state.shape[1] != 1:
            raise ValueError(
                f"Expected ego_current_state shape [B, 6] or [B, 1, 6], got {tuple(ego_current_state.shape)}"
            )
        ego_current_state = ego_current_state[:, 0, :]
    if ego_current_state.ndim != 2 or ego_current_state.shape[1] != 6:
        raise ValueError(
            f"Expected ego_current_state shape [B, 6] or [B, 1, 6], got {tuple(ego_current_state.shape)}"
        )
    return ego_current_state


def integrate_state_torch(
    alon: "Tensor",
    dyaw: "Tensor",
    ego_current_state: "Tensor",
    delta_t: float,
    use_trapezoidal_dyaw: bool = False,
) -> "Tensor":
    """Differentiable out-of-place fp32 kinematic rollout (PyTorch).

    Args:
        alon: ``[B, T, 1]`` future longitudinal accelerations (m/s^2).
        dyaw: ``[B, T, 1]`` future yaw rates (rad/s).
        ego_current_state: ``[B, 6]`` or ``[B, 1, 6]`` ``(x, y, yaw, v, a, dyaw)``.
        delta_t: Interval duration in seconds (must be positive).
        use_trapezoidal_dyaw: Linearly interpolate ``dyaw`` across each interval.

    Returns:
        ``[B, T + 1, 8]`` float32 tensor with layout ``(x, y, yaw, dyaw, v, a, dkappa, j)``.
    """
    import torch

    if alon.ndim != 3 or alon.shape[-1] != 1:
        raise ValueError(f"Expected alon shape [B, T, 1], got {tuple(alon.shape)}")
    if dyaw.shape != alon.shape:
        raise ValueError(f"Expected dyaw shape {tuple(alon.shape)}, got {tuple(dyaw.shape)}")
    dt = float(delta_t)
    if dt <= 0.0:
        raise ValueError(f"delta_t must be positive, got {delta_t}")

    ego = _normalize_ego_state_torch(ego_current_state)
    if ego.shape[0] != alon.shape[0]:
        raise ValueError(f"Batch mismatch: alon B={alon.shape[0]} vs ego_current_state B={ego.shape[0]}")

    device = alon.device
    device_type = device.type if device.type in ("cuda", "cpu", "mps") else "cpu"
    with torch.amp.autocast(device_type=device_type, enabled=False):
        a_fut = alon[:, :, 0].to(dtype=torch.float32)  # [B, T]
        r_fut = dyaw[:, :, 0].to(dtype=torch.float32)  # [B, T]
        ego_f = ego.to(device=device, dtype=torch.float32)

        bsz, horizon = a_fut.shape
        v0 = ego_f[:, 3:4]
        a0 = ego_f[:, 4:5]
        r0 = ego_f[:, 5:6]
        zeros_1 = torch.zeros((bsz, 1), device=device, dtype=torch.float32)

        a_all = torch.cat([a0, a_fut], dim=1)  # [B, T+1]
        r_all = torch.cat([r0, r_fut], dim=1)  # [B, T+1]

        if horizon == 0:
            return torch.stack(
                [zeros_1, zeros_1, zeros_1, r_all, v0, a_all, zeros_1, zeros_1],
                dim=-1,
            )

        a_prev = a_all[:, :-1]
        r_prev = r_all[:, :-1]
        jerk = (a_all[:, 1:] - a_prev) / dt
        drate = (r_all[:, 1:] - r_prev) / dt
        dt2 = dt * dt
        half_dt = 0.5 * dt

        dv = a_prev * dt + 0.5 * jerk * dt2
        v_cum = v0 + dv.cumsum(dim=1)
        v_all = torch.cat([v0, v_cum], dim=1)
        v_start = v_all[:, :-1]

        dtheta = r_prev * dt
        if use_trapezoidal_dyaw:
            dtheta = dtheta + 0.5 * drate * dt2
        theta_cum = dtheta.cumsum(dim=1)
        theta_all = torch.cat([zeros_1, theta_cum], dim=1)
        theta_start = theta_all[:, :-1]

        gx = torch.tensor(_GAUSS_X, device=device, dtype=torch.float32)
        gw = torch.tensor(_GAUSS_W, device=device, dtype=torch.float32).view(1, 1, -1)
        nodes = (half_dt * gx + half_dt).view(1, 1, -1)

        vel_nodes = (
            v_start.unsqueeze(-1)
            + a_prev.unsqueeze(-1) * nodes
            + 0.5 * jerk.unsqueeze(-1) * (nodes * nodes)
        )
        theta_nodes = theta_start.unsqueeze(-1) + r_prev.unsqueeze(-1) * nodes
        if use_trapezoidal_dyaw:
            theta_nodes = theta_nodes + 0.5 * drate.unsqueeze(-1) * (nodes * nodes)

        dx = (vel_nodes * torch.cos(theta_nodes) * gw).sum(dim=-1) * half_dt
        dy = (vel_nodes * torch.sin(theta_nodes) * gw).sum(dim=-1) * half_dt

        x_all = torch.cat([zeros_1, dx.cumsum(dim=1)], dim=1)
        y_all = torch.cat([zeros_1, dy.cumsum(dim=1)], dim=1)
        dkappa_all = torch.zeros_like(a_all)
        jerk_all = torch.cat([jerk, zeros_1], dim=1)

        return torch.stack(
            [x_all, y_all, theta_all, r_all, v_all, a_all, dkappa_all, jerk_all],
            dim=-1,
        )


def body_vel_from_traj(pred_traj: "Tensor") -> "Tensor":
    """Compute ``(vx, vy)`` ([B, T, 2]) from trajectory tensor ([B, T, 8])."""
    import torch

    yaw = pred_traj[:, :, 2:3]
    speed = pred_traj[:, :, 4:5]
    return torch.cat([torch.cos(yaw) * speed, torch.sin(yaw) * speed], dim=-1)


def body_axay_from_traj(pred_traj: "Tensor", pred_alon: "Tensor") -> "Tensor":
    """Project longitudinal acceleration ([B, T, 1]) onto ``(ax, ay)`` ([B, T, 2])."""
    import torch

    yaw = pred_traj[:, :, 2:3]
    return torch.cat([torch.cos(yaw) * pred_alon, torch.sin(yaw) * pred_alon], dim=-1)
