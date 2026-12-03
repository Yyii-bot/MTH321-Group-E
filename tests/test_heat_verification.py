"""Mandatory unit tests for the heat baseline (gate for H1-H4).

All four must pass before any H-experiment is allowed to run:
 1. boundary & zero solution, N=2 / N=4 hand-checked single steps;
 2. tridiagonal solve backward residual rho <= 1e-12 vs independent dense solve;
 3. single-step modal amplification factor vs theory, |dG| <= 1e-10;
 4. error-norm self-checks (zero for identical fields, hand values for constants).

Run:  python -m pytest tests/ -q
"""

import numpy as np
import pytest

from src.heat import (apply_D, be_factor, cn_factor, run_heat, step_be,
                      step_cn, step_ftcs, thomas_solve)
from src.diagnostics import (amplification_theory, backward_residual,
                             modal_projection, norm_l2_h, norm_linf)
from src.references import exact_continuous, exact_semidiscrete, self_check, sine_mode

SCHEMES = ["FTCS", "BE", "CN"]


# ---------------------------------------------------------------------------
# 1. Boundary and zero-solution tests
# ---------------------------------------------------------------------------

def test_zero_initial_datum_stays_zero():
    for scheme in SCHEMES:
        res = run_heat(scheme, N=8, M=20, T=0.01, U0=np.zeros(7))
        assert res["status"] == "ok"
        assert np.all(res["U_final"] == 0.0)


def test_endpoints_implicit_zero():
    # apply_D on N=2 (single interior node) must see zero endpoints:
    # D[1] = u0 - 2 u1 + u2 = 0 - 2*1 + 0 = -2
    U = np.array([1.0])
    assert apply_D(U)[0] == pytest.approx(-2.0)


def test_N2_single_step_hand_values():
    r = 0.4
    U = np.array([1.0])
    # FTCS: 1 - 2r
    assert step_ftcs(U, r)[0] == pytest.approx(1.0 - 2.0 * r)
    # BE: (1+2r) U^1 = 1
    assert step_be(U, r, be_factor(1, r))[0] == pytest.approx(1.0 / (1 + 2 * r))
    # CN: (1+r) U^1 = 1 - r
    assert step_cn(U, r, cn_factor(1, r))[0] == pytest.approx((1 - r) / (1 + r))


def test_N4_matches_independent_dense_solve():
    rng = np.random.default_rng(20261203)
    N, r = 4, 0.3
    U0 = rng.standard_normal(N - 1)
    D = np.diag(-2.0 * np.ones(N - 1)) + np.diag(np.ones(N - 2), 1) \
        + np.diag(np.ones(N - 2), -1)
    U_ftcs = step_ftcs(U0, r)
    assert np.allclose(U_ftcs, (np.eye(N - 1) + r * D) @ U0, atol=1e-15)
    U_be = step_be(U0, r, be_factor(N - 1, r))
    assert np.allclose(U_be, np.linalg.solve(np.eye(N - 1) - r * D, U0), atol=1e-14)
    U_cn = step_cn(U0, r, cn_factor(N - 1, r))
    assert np.allclose(U_cn, np.linalg.solve(np.eye(N - 1) - 0.5 * r * D,
                                             (np.eye(N - 1) + 0.5 * r * D) @ U0),
                       atol=1e-14)


# ---------------------------------------------------------------------------
# 2. Tridiagonal solve residual
# ---------------------------------------------------------------------------

def test_tridiagonal_backward_residual():
    rng = np.random.default_rng(7)
    for N in (2, 4, 33, 64):
        for r in (0.1, 0.5, 5.0):
            n = N - 1
            b = rng.standard_normal(n)
            for name, lower, diag, upper, fact in (
                ("BE", -r * np.ones(n - 1) if n > 1 else np.zeros(0),
                 (1 + 2 * r) * np.ones(n),
                 -r * np.ones(n - 1) if n > 1 else np.zeros(0), be_factor(n, r)),
                ("CN", -0.5 * r * np.ones(n - 1) if n > 1 else np.zeros(0),
                 (1 + r) * np.ones(n),
                 -0.5 * r * np.ones(n - 1) if n > 1 else np.zeros(0), cn_factor(n, r)),
            ):
                U = thomas_solve(fact, b)
                rho = backward_residual(lower, diag, upper, U, b)
                assert rho <= 1e-12, f"{name} N={N} r={r}: rho={rho:.3e}"
                # independent dense cross-check
                A = np.diag(diag)
                if n > 1:
                    A += np.diag(lower, -1) + np.diag(upper, 1)
                assert np.max(np.abs(U - np.linalg.solve(A, b))) < 1e-10


# ---------------------------------------------------------------------------
# 3. Single-step modal amplification factor
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("m", [1, 31])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_modal_amplification_factor(scheme, m):
    N, r = 32, 0.4
    q = 4.0 * r * np.sin(m * np.pi / (2.0 * N)) ** 2
    phi = sine_mode(N, m)
    res1 = run_heat(scheme, N=N, M=1, r=r, U0=phi, allow_unstable=True,
                    exp_label="unit-test-G")
    G1 = modal_projection(res1["U_final"], phi)
    G_theory = amplification_theory(scheme, q)
    assert abs(G1 - G_theory) <= 1e-10
    # odd/even step sign parity: two steps must give G^2 >= 0 (sign restored)
    res2 = run_heat(scheme, N=N, M=2, r=r, U0=phi, allow_unstable=True,
                    exp_label="unit-test-G")
    a2 = modal_projection(res2["U_final"], phi)
    assert a2 == pytest.approx(G_theory**2, abs=1e-10)
    assert a2 > 0
    if G_theory < 0:  # single step flips the sign for negative G
        assert G1 < 0


# ---------------------------------------------------------------------------
# 4. Error-norm self-checks
# ---------------------------------------------------------------------------

def test_reference_against_itself_is_exactly_zero():
    x = np.linspace(0, 1, 33)[1:-1]
    u = exact_continuous(x, 0.05)
    assert norm_linf(u - u) == 0.0
    assert norm_l2_h(u - u, 1 / 32) == 0.0


def test_constant_error_vector_hand_values():
    N = 16
    h = 1.0 / N
    e = 0.375 * np.ones(N - 1)
    assert norm_linf(e) == pytest.approx(0.375)
    # L2_h = |c| * sqrt(h * (N-1))
    assert norm_l2_h(e, h) == pytest.approx(0.375 * np.sqrt((N - 1) / N))


def test_reference_self_check():
    out = self_check()
    assert out["semidiscrete_t0_maxerr"] < 1e-15
    assert out["continuous_t0_maxerr"] == 0.0
    assert out["semidiscrete_modal_ratio_spread"] < 1e-12


# ---------------------------------------------------------------------------
# Backend equivalence (self-written Thomas vs declared LAPACK diagnostic)
# ---------------------------------------------------------------------------

def test_lapack_backend_matches_thomas():
    pytest.importorskip("scipy")
    for scheme in ("BE", "CN"):
        a = run_heat(scheme, N=32, M=50, T=0.02, u0=np.sin,
                     backend="thomas")
        b = run_heat(scheme, N=32, M=50, T=0.02, u0=np.sin,
                     backend="lapack")
        assert np.max(np.abs(a["U_final"] - b["U_final"])) < 1e-12
