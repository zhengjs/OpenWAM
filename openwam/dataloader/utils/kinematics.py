"""NumPy arc-length kinematic rollout (parity with e2e_planner).

Mirror of ``e2e_planner/alon_dyaw_utils.py::compute_state`` +
``integrate_traj_inplace`` in NumPy, so the DATA side can run the exact same
"control quantities -> trajectory" operator the model head uses at inference:

    v' = v + a*dt + 0.5*j*dt^2      (j = d(a)/dt, piecewise per interval)
    theta' = theta + dyaw*dt        (piecewise-constant yaw rate)
    x'/y' = integral of v(t)*cos/sin(theta(t)) over the interval
            (10-point Gauss-Legendre quadrature, as in e2e)

State layout ``[T+1, 8]``: ``(x, y, yaw, dyaw, v, a, dkappa, j)``.

The rollout is expressed in the CURRENT-FRAME ego frame, so the initial pose is
the origin: ``compute_state`` leaves ``traj[:, 0, 0:3]`` at zero and only seeds
``v0`` / ``a0`` / ``dyaw0`` from ``ego_current_state``. This module keeps that
convention verbatim so the two implementations stay numerically comparable.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

__all__ = ["integrate_state", "GAUSS_ORDER"]

GAUSS_ORDER = 10

# 10-point Gauss-Legendre nodes/weights on [-1, 1] (same constants as e2e).
_GAUSS_X = np.array(
    [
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
    ],
    dtype=np.float64,
)
_GAUSS_W = np.array(
    [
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
    ],
    dtype=np.float64,
)


def integrate_state(
    alon: np.ndarray,
    dyaw: np.ndarray,
    ego_current_state: np.ndarray,
    delta_t: float,
    use_trapezoidal_dyaw: bool = False,
    dtype: Optional[np.dtype] = None,
) -> np.ndarray:
    """Roll a future ``(a_lon, dyaw)`` control sequence out to a trajectory.

    Args:
        alon: ``[T]`` future longitudinal accelerations.
        dyaw: ``[T]`` future yaw rates (knot rates when ``use_trapezoidal_dyaw``,
            otherwise piecewise-constant over each interval).
        ego_current_state: ``[6]`` ``(x, y, yaw, v, a, dyaw)`` of the current
            frame. Only ``v`` / ``a`` / ``dyaw`` seed the rollout — the pose is
            the ego-frame origin, as in e2e (see module docstring).
        delta_t: interval length in seconds.
        use_trapezoidal_dyaw: linearly interpolate ``dyaw`` across each interval
            (adds the ``0.5 * ddyaw * dt^2`` heading term).
        dtype: output dtype (default ``float32``).

    Returns:
        ``[T + 1, 8]`` ``(x, y, yaw, dyaw, v, a, dkappa, j)`` — index 0 is the
        current frame, indices ``1..T`` the predicted future.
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

    # Jerk per interval: d(a)/dt over [a0, alon...].
    acc_knots = np.concatenate([[current[4]], alon])
    jerk = (acc_knots[1:] - acc_knots[:-1]) / dt
    traj[1:, 7] = jerk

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
    nodes = half_dt * _GAUSS_X + half_dt  # [G] in [0, dt]
    vel_nodes = v_start[:, None] + a[:, None] * nodes + 0.5 * j[:, None] * nodes**2
    theta_nodes = theta_start[:, None] + rate[:, None] * nodes
    if use_trapezoidal_dyaw:
        theta_nodes = theta_nodes + 0.5 * drate[:, None] * nodes**2

    dx = (vel_nodes * np.cos(theta_nodes) * _GAUSS_W).sum(axis=-1) * half_dt
    dy = (vel_nodes * np.sin(theta_nodes) * _GAUSS_W).sum(axis=-1) * half_dt

    traj[1:, 4] = v_next
    traj[1:, 2] = theta_next
    traj[:, 0] = np.concatenate([[traj[0, 0]], traj[0, 0] + np.cumsum(dx)])
    traj[:, 1] = np.concatenate([[traj[0, 1]], traj[0, 1] + np.cumsum(dy)])
    return traj.astype(out_dtype)
