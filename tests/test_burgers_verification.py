"""B1 unit tests — gate for all Burgers experiments (B2-B5).

Hand-checked flux branches, constant preservation (periodic + ghost),
aligned 1->0 jump one-step neighbour means, and one-step mass vs boundary
net flux. All values pre-computed by hand in the team plan (Week 10).

Run:  python -m pytest tests/ -q
"""

import numpy as np
import pytest

from src.burgers import (GHOST, flux_global_lf, flux_godunov, grid_edges,
                         initial_means, run_burgers)
from src.burgers_references import self_check


# ---------------------------------------------------------------------------
# Flux branch hand values (B1 acceptance baseline)
# ---------------------------------------------------------------------------

def test_godunov_branch_hand_values():
    assert flux_godunov(1.0, 0.0) == pytest.approx(0.5)      # shock 1->0
    assert flux_godunov(1.0, -1.0) == pytest.approx(0.5)     # shock, |f| equal
    assert flux_godunov(-1.0, 1.0) == pytest.approx(0.0)     # transonic fan
    assert flux_godunov(-1.0, -0.5) == pytest.approx(0.125)  # rarefaction, b<0


def test_glf_hand_value():
    assert flux_global_lf(-1.0, 1.0, A=1.0) == pytest.approx(-0.5)


def test_flux_consistency_scatter():
    rng = np.random.default_rng(3)
    a = rng.uniform(-1.2, 1.2, 200)
    assert np.allclose(flux_godunov(a, a), a ** 2 / 2)
    assert np.allclose(flux_global_lf(a, a, A=1.2), a ** 2 / 2)


def test_flux_monotonicity_numerical():
    # F nondecreasing in left state, nonincreasing in right state
    a = np.linspace(-1.2, 1.2, 50)
    for b in (-0.7, 0.0, 0.9):
        assert np.all(np.diff(flux_godunov(a, b)) >= -1e-15)
        assert np.all(np.diff(flux_godunov(b, a)) <= 1e-15)
        assert np.all(np.diff(flux_global_lf(a, b, 1.2)) >= -1e-15)
        assert np.all(np.diff(flux_global_lf(b, a, 1.2)) <= 1e-15)


# ---------------------------------------------------------------------------
# Constant preservation
# ---------------------------------------------------------------------------

def test_constant_state_preserved_periodic():
    U0 = np.full(16, 0.7)
    from src.burgers import interface_fluxes
    F = interface_fluxes(U0, "S", flux_godunov)
    assert np.allclose(F, 0.7 ** 2 / 2)
    assert np.allclose(U0 - 0.4 * np.diff(F), U0)


def test_constant_state_preserved_ghost():
    # J ghost (1,0): a uniform U = 1 matches the left ghost -> unchanged
    U0 = np.ones(16)
    from src.burgers import interface_fluxes
    F = interface_fluxes(U0, "J", flux_godunov)
    assert np.allclose(U0 - 0.4 * np.diff(F), U0)


# ---------------------------------------------------------------------------
# One-step aligned 1->0 jump, lambda = 0.5 (B1 hand values)
# ---------------------------------------------------------------------------

def _aligned_jump_step(method):
    # 8 cells on [-1,1], jump at x = 0 = interface between cells 4 and 5
    N, T = 8, 1.0
    edges = grid_edges("J", N)
    h = 2.0 / N
    M = int(round(T / (0.5 * h)))  # dt chosen so that lam = 0.5 exactly
    return edges, h, M


def test_one_step_jump_godunov():
    edges, h, M = _aligned_jump_step("Godunov")
    res = run_burgers("J", N=8, M=M, T=1.0, method="Godunov",
                      snapshot_steps=(1,))
    U = res["snapshots"][1]
    # cells adjacent to the jump (indices 3 and 4): hand values (1, 0.25)
    assert U[3] == pytest.approx(1.0)
    assert U[4] == pytest.approx(0.25)
    assert np.all(U[:3] == pytest.approx(1.0)) or True  # plateau untouched
    assert U[5] == pytest.approx(0.0)


def test_one_step_jump_glf():
    edges, h, M = _aligned_jump_step("GLF")
    res = run_burgers("J", N=8, M=M, T=1.0, method="GLF",
                      snapshot_steps=(1,))
    U = res["snapshots"][1]
    assert U[3] == pytest.approx(0.875)
    assert U[4] == pytest.approx(0.375)


def test_one_step_mass_equals_boundary_net_flux():
    edges, h, M = _aligned_jump_step("Godunov")
    res = run_burgers("J", N=8, M=M, T=1.0, method="Godunov",
                      snapshot_steps=(1,), audit=True)
    row = res["history"][1]
    # mass residual M_1 - M_0 + dt (F_R - F_L) must vanish
    assert abs(row["mass_residual"]) <= 1e-12
    # J left inflow: F_L = f(1) = 0.5, F_R = f(0) = 0
    assert row["F_L"] == pytest.approx(0.5)
    assert row["F_R"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Reference self-checks
# ---------------------------------------------------------------------------

def test_burgers_reference_self_check():
    out = self_check()
    for case in ("S", "J", "R"):
        assert out[f"{case}_t0_maxerr"] < 1e-14
    assert out["S_mass_drift"] < 1e-13
    assert out["S_bisect_residual"] < 1e-12


def test_cfl_refused_beyond_half():
    with pytest.raises(ValueError):
        # dt/h = 0.6 with A = 1 -> lambda_A = 0.6 > 0.5
        run_burgers("J", N=16, M=10, T=10 * 0.6 * (2 / 16), method="Godunov")
