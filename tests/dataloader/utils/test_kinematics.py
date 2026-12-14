"""NumPy kinematic rollout: analytic checks + numerical parity with e2e_planner.

The data-side rollout (``openwam/dataloader/utils/kinematics.py``) must be the
same operator the model head uses at inference
(``e2e_planner/alon_dyaw_utils.py::integrate_traj_inplace``), otherwise the P3
consistency check (roll ``(a_lon, dyaw)`` out and compare with the GT xy) would
measure an implementation difference instead of a data problem.

``compute_state`` / ``compute_state_inplace`` in the e2e file cannot be used as
the reference: their jerk seeding lines are broken (wrong ``cat`` dim / wrong
slice), so the reference is ``integrate_traj_inplace`` on a hand-seeded tensor.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from openwam.dataloader.utils.kinematics import integrate_state

E2E_UTILS = Path(__file__).resolve().parents[3] / "e2e_planner" / "alon_dyaw_utils.py"


def _e2e_module():
    """Load the e2e reference module by path (it is not an importable package)."""
    if not E2E_UTILS.exists():
        pytest.skip(f"e2e reference not available: {E2E_UTILS}")
    spec = importlib.util.spec_from_file_location("_e2e_alon_dyaw_utils", E2E_UTILS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seeded_e2e_traj(torch, alon, dyaw, state, dt):
    """Reproduce the e2e seeding convention (see ``compute_state`` docstring)."""
    horizon = len(alon)
    acc_knots = np.concatenate([[state[4]], alon])
    jerk = (acc_knots[1:] - acc_knots[:-1]) / dt

    traj = torch.zeros((1, horizon + 1, 8), dtype=torch.float32)
    traj[0, 0, 5] = state[4]  # a0
    traj[0, 0, 3] = state[5]  # dyaw0
    traj[0, 0, 4] = state[3]  # v0
    traj[0, 1:, 5] = torch.as_tensor(alon, dtype=torch.float32)
    traj[0, 1:, 3] = torch.as_tensor(dyaw, dtype=torch.float32)
    traj[0, 1:, 7] = torch.as_tensor(jerk, dtype=torch.float32)
    return traj


# ------------------------------------------------------------------ analytic ----


def test_constant_acceleration_matches_closed_form():
    """a = const, dyaw = 0 → x(t) = v0 t + a t² / 2, y = 0 (quadrature is exact
    for the linear velocity profile it integrates)."""
    horizon, dt, v0, acc = 20, 0.1, 3.0, 1.5
    state = np.array([0.0, 0.0, 0.0, v0, acc, 0.0])
    traj = integrate_state(np.full(horizon, acc), np.zeros(horizon), state, dt)

    t = np.arange(1, horizon + 1) * dt
    assert np.allclose(traj[1:, 0], v0 * t + 0.5 * acc * t * t, atol=1e-4)
    assert np.allclose(traj[1:, 1], 0.0, atol=1e-6)
    assert np.allclose(traj[1:, 2], 0.0, atol=1e-6)
    assert np.allclose(traj[1:, 4], v0 + acc * t, atol=1e-5)


def test_constant_yaw_rate_traces_a_circle():
    """Constant speed + constant yaw rate → circle of radius v / w."""
    horizon, dt, v0, rate = 40, 0.05, 5.0, 0.2
    state = np.array([0.0, 0.0, 0.0, v0, 0.0, rate])
    traj = integrate_state(np.zeros(horizon), np.full(horizon, rate), state, dt)

    radius = v0 / rate
    assert np.allclose(np.hypot(traj[1:, 0], traj[1:, 1] - radius), radius, atol=1e-3)
    assert np.allclose(traj[1:, 2], rate * np.arange(1, horizon + 1) * dt, atol=1e-6)
    assert np.allclose(traj[1:, 4], v0, atol=1e-6)


def test_current_row_is_the_ego_origin():
    """The rollout lives in the current-frame ego frame: the pose stays at the
    origin even when ``ego_current_state`` carries a world pose."""
    state = np.array([12.0, -7.0, 0.9, 4.0, 0.2, 0.01])
    traj = integrate_state(np.zeros(3), np.zeros(3), state, 0.1)
    assert np.array_equal(traj[0, 0:3], np.zeros(3))
    assert traj[0, 4] == pytest.approx(4.0)  # v0 seeded
    assert traj[0, 5] == pytest.approx(0.2)  # a0 seeded
    assert traj[0, 3] == pytest.approx(0.01)  # dyaw0 seeded


def test_zero_horizon_returns_only_the_current_row():
    traj = integrate_state(np.zeros(0), np.zeros(0), np.array([0, 0, 0, 2.0, 1.0, 0.1]), 0.1)
    assert traj.shape == (1, 8)
    assert traj[0, 4] == pytest.approx(2.0)


def test_trapezoidal_dyaw_changes_the_heading():
    """With a time-varying yaw rate the two interpretations differ."""
    dyaw = np.array([0.0, 0.4, 0.8, 0.2], dtype=np.float64)
    alon = np.zeros(4)
    state = np.array([0.0, 0.0, 0.0, 6.0, 0.0, 0.0])

    piecewise = integrate_state(alon, dyaw, state, 0.1, use_trapezoidal_dyaw=False)
    trapezoid = integrate_state(alon, dyaw, state, 0.1, use_trapezoidal_dyaw=True)

    assert not np.allclose(piecewise[1:, 2], trapezoid[1:, 2])
    # trapezoidal integration of a rising rate yields a larger heading at step 2
    assert trapezoid[2, 2] > piecewise[2, 2]
    # the trapezoidal extra term only exists while the rate changes
    assert trapezoid[1, 2] == pytest.approx(piecewise[1, 2], abs=1e-7)


def test_jerk_column_is_the_acceleration_difference():
    alon = np.array([1.0, 2.0, 0.0], dtype=np.float64)
    state = np.array([0.0, 0.0, 0.0, 5.0, 0.5, 0.0])
    traj = integrate_state(alon, np.zeros(3), state, 0.1)
    assert np.allclose(traj[1:, 7], np.array([(1.0 - 0.5) / 0.1, 1.0 / 0.1, -2.0 / 0.1]), atol=1e-5)
    assert np.allclose(traj[1:, 5], alon, atol=1e-6)  # control channels pass through


def test_output_dtype_is_configurable():
    state = np.zeros(6)
    assert integrate_state(np.zeros(2), np.zeros(2), state, 0.1).dtype == np.float32
    assert integrate_state(np.zeros(2), np.zeros(2), state, 0.1, dtype=np.float64).dtype == np.float64


def test_invalid_arguments_raise():
    with pytest.raises(ValueError, match="ego_current_state must be"):
        integrate_state(np.zeros(2), np.zeros(2), np.zeros(4), 0.1)
    with pytest.raises(ValueError, match="same length"):
        integrate_state(np.zeros(2), np.zeros(3), np.zeros(6), 0.1)
    with pytest.raises(ValueError, match="delta_t must be positive"):
        integrate_state(np.zeros(2), np.zeros(2), np.zeros(6), 0.0)


# --------------------------------------------------------------- e2e parity ----


@pytest.mark.parametrize("use_trapezoidal_dyaw", [False, True])
def test_matches_e2e_integrate_traj_inplace(use_trapezoidal_dyaw):
    """Same seeds → same trajectory as the model-side rollout."""
    torch = pytest.importorskip("torch")
    module = _e2e_module()

    rng = np.random.default_rng(0)
    horizon, dt = 30, 0.1
    alon = rng.normal(scale=1.5, size=horizon)
    dyaw = rng.normal(scale=0.15, size=horizon)
    state = np.array([3.0, -2.0, 0.4, 9.0, 0.7, 0.05])

    reference = module.integrate_traj_inplace(
        _seeded_e2e_traj(torch, alon, dyaw, state, dt), dt, use_trapezoidal_dyaw
    )[0].numpy()
    actual = integrate_state(alon, dyaw, state, dt, use_trapezoidal_dyaw=use_trapezoidal_dyaw)

    assert actual.shape == reference.shape
    for column in (0, 1, 2, 4):  # x, y, yaw, v
        assert np.allclose(actual[:, column], reference[:, column], atol=1e-4), f"column {column}"
    # control channels are pure pass-through in both implementations
    assert np.allclose(actual[1:, 5], reference[1:, 5], atol=1e-6)
    assert np.allclose(actual[1:, 3], reference[1:, 3], atol=1e-6)
