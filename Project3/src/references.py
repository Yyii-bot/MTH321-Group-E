"""Strictly isolated analytical & semidiscrete reference solutions for Heat and Burgers.

Governance rule:
- Neither `src/heat.py` nor `src/burgers.py` may import this module.
- Includes `self_check_references()` to verify t=0 integration, periodic mass
  conservation, and characteristic bisection precision independently.
"""
import numpy as np


# =============================================================================
# 1. Heat Equation Continuous & Semidiscrete References (Homogeneous Dirichlet)
# =============================================================================

def sine_mode(N: int, m: int) -> np.ndarray:
    """Discrete sine eigenmode phi_m at interior nodes x_j = j / N, j = 1..N-1."""
    if not 1 <= m < N:
        raise ValueError("Mode m must satisfy 1 <= m <= N - 1.")
    return np.sin(m * np.pi * np.arange(1, N, dtype=np.float64) / N)


def exact_heat(N: int, t: float, *, modes=((1, 1.0),), kappa: float = 1.0, semidiscrete: bool = False) -> np.ndarray:
    """Continuous or semidiscrete exact solution for multi-mode sine initial data."""
    values = np.zeros(N - 1, dtype=np.float64)
    for m, coefficient in modes:
        wavenumber = 2.0 * N * np.sin(m * np.pi / (2.0 * N)) if semidiscrete else m * np.pi
        values += coefficient * np.exp(-kappa * t * wavenumber**2) * sine_mode(N, m)
    return values


def mode_gain(scheme: str, q: float) -> float:
    """Theoretical one-step amplification factor G(q) for FTCS, BE, or CN."""
    if scheme == "FTCS":
        return 1.0 - q
    if scheme == "BE":
        return 1.0 / (1.0 + q)
    if scheme == "CN":
        return (1.0 - 0.5 * q) / (1.0 + 0.5 * q)
    raise ValueError(f"Unknown scheme: {scheme}")


# =============================================================================
# 2. Inviscid Burgers Continuum Entropy References (S, J, R)
# =============================================================================

def _smooth_initial_point(x):
    return 1.0 + 0.2 * np.sin(2.0 * np.pi * x)


def characteristic_feet(x, t: float) -> np.ndarray:
    """Invert x = xi + t * u0(xi) on the real line before wave breaking via bisection."""
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(t) or t < 0.0 or 0.4 * np.pi * t >= 1.0:
        raise ValueError("Smooth Burgers reference requires 0 <= t < 1 / (0.4 * pi).")
    if t == 0.0:
        return x.copy()
    lo, hi = x - 1.2 * t, x - 0.8 * t
    tolerance = 16.0 * np.finfo(float).eps * np.maximum(1.0, np.abs(x))
    if np.any(lo + t * _smooth_initial_point(lo) > x + tolerance) or np.any(
        hi + t * _smooth_initial_point(hi) < x - tolerance
    ):
        raise ArithmeticError("Characteristic foot root not bracketed.")
    for _ in range(56):
        mid = 0.5 * (hi + lo)
        below = mid + t * _smooth_initial_point(mid) < x
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    feet = 0.5 * (hi + lo)
    if np.any(np.abs(feet + t * _smooth_initial_point(feet) - x) > tolerance):
        raise ArithmeticError("Characteristic inversion residual exceeded tolerance.")
    return feet


def exact_burgers(case: str, edges, t: float) -> np.ndarray:
    """Exact cell-average entropy solution for Burgers cases S, J, and R."""
    edges = np.asarray(edges, dtype=np.float64)
    widths = np.diff(edges)
    if t < 0.0 or not np.isfinite(t) or np.any(widths <= 0.0):
        raise ValueError("Expected nonnegative finite time and strictly increasing cell edges.")
    if case == "S":
        feet = characteristic_feet(edges, t)
        if np.any(np.diff(feet) <= 0.0):
            raise ArithmeticError("Smooth characteristic feet lost monotonicity.")
        primitive = (
            feet
            - (0.2 / (2.0 * np.pi)) * np.cos(2.0 * np.pi * feet)
            + 0.5 * t * _smooth_initial_point(feet) ** 2
        )
        return np.diff(primitive) / widths
    if case == "J":
        return np.clip((0.5 * t - edges[:-1]) / widths, 0.0, 1.0)
    if case == "R":
        if t == 0.0:
            primitive = np.abs(edges)
        else:
            primitive = np.where(np.abs(edges) <= t, edges**2 / (2.0 * t), np.abs(edges) - 0.5 * t)
        return np.diff(primitive) / widths
    raise ValueError(f"Unknown Burgers case: {case}")


def self_check_references() -> dict:
    """Self-check t=0 integration, periodic mass conservation, and bisection precision."""
    edges_s = np.linspace(0.0, 1.0, 98, dtype=np.float64)
    widths_s = np.diff(edges_s)
    centers_s = edges_s[:-1] + 0.5 * widths_s
    init_s = 1.0 + 0.2 * np.sin(2.0 * np.pi * centers_s) * np.sinc(widths_s)
    t0_diff = float(np.max(np.abs(exact_burgers("S", edges_s, 0.0) - init_s)))
    feet = characteristic_feet(edges_s, 0.25)
    bisection_res = float(np.max(np.abs(feet + 0.25 * _smooth_initial_point(feet) - edges_s)))
    periodic_mass_err = abs(float(np.dot(exact_burgers("S", edges_s, 0.25), widths_s)) - 1.0)
    if t0_diff > 1e-13 or bisection_res > 1e-14 or periodic_mass_err > 1e-13:
        raise ArithmeticError(
            f"Reference self-check failed: t0={t0_diff}, bisection={bisection_res}, mass={periodic_mass_err}"
        )
    return dict(t0_diff=t0_diff, bisection_residual=bisection_res, periodic_mass_error=periodic_mass_err)
