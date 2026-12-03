"""Independent exact references for the inviscid Burgers benchmarks.

Written independently of the solver loop (no solver imports here):

- S (smooth periodic): inverts the characteristic map x = xi + t u0(xi) by
  bisection on the REAL line (initial bracket [x-1.2t, x-0.8t], bracketing
  and residual checked), then takes differences of the primitive
      P(xi,t) = xi - (0.2/2pi) cos(2 pi xi) + t u0(xi)^2 / 2
  between the two foot points of a cell, divided by h.
- J (single shock): exact cell mean clip((x_s - x_left)/h, 0, 1), x_s = 0.5 t.
- R (transonic rarefaction): even primitive
      P(x,t) = x^2/(2t) for |x| <= t,  |x| - t/2 for |x| >= t
  (t = 0: P(x,0) = |x|, i.e. the step averaged by coverage length).

self_check() verifies the t = 0 integrals against initial cell means, the
periodic mass, and the bisection residuals.
"""

from __future__ import annotations

import numpy as np

T_BREAK_S = 1.0 / (0.4 * np.pi)  # ~ 0.796; all S runs use T = 1/4 < T_BREAK


def _u0_smooth(x):
    return 1.0 + 0.2 * np.sin(2 * np.pi * x)


def smooth_footpoints(x, t: float, tol_factor: float = 16.0):
    """Bisection inversion of x = xi + t u0(xi) on the real line."""
    x = np.asarray(x, dtype=float)
    if t < 0 or 0.4 * np.pi * t >= 1:
        raise ValueError("smooth reference requires 0 <= t < 1/(0.4 pi)")
    if t == 0:
        return x.copy()
    lo, hi = x - 1.2 * t, x - 0.8 * t
    tol = tol_factor * np.finfo(float).eps * np.maximum(1.0, np.abs(x))
    if np.any(lo + t * _u0_smooth(lo) > x + tol) or \
       np.any(hi + t * _u0_smooth(hi) < x - tol):
        raise ArithmeticError("characteristic root not bracketed")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        below = mid + t * _u0_smooth(mid) < x
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    feet = 0.5 * (lo + hi)
    if np.any(np.abs(feet + t * _u0_smooth(feet) - x) > 100 * tol):
        raise ArithmeticError("characteristic inversion residual too large")
    return feet


def exact_cell_means(case: str, edges, t: float) -> np.ndarray:
    """Exact cell averages of the entropy solution at time t."""
    e = np.asarray(edges, dtype=float)
    w = np.diff(e)
    if t < 0 or np.any(w <= 0):
        raise ValueError("t >= 0 and increasing edges required")
    if case == "S":
        feet = smooth_footpoints(e, t)
        if t > 0 and np.any(np.diff(feet) <= 0):
            raise ArithmeticError("characteristic map lost monotonicity")
        P = feet - (0.2 / (2 * np.pi)) * np.cos(2 * np.pi * feet) \
            + t * _u0_smooth(feet) ** 2 / 2
    elif case == "J":
        x_s = 0.5 * t
        return np.clip((x_s - e[:-1]) / w, 0.0, 1.0)
    elif case == "R":
        if t == 0:
            P = np.abs(e)
        else:
            P = np.where(np.abs(e) <= t, e ** 2 / (2 * t), np.abs(e) - t / 2)
    else:
        raise ValueError(f"unknown case {case!r}")
    return np.diff(P) / w


def self_check() -> dict:
    """Reference self-checks (run from the unit-test gate)."""
    from src.burgers import grid_edges, initial_means
    out = {}
    for case in ("S", "J", "R"):
        edges = grid_edges(case, 64)
        # t = 0: exact means must reproduce the initial cell means
        out[f"{case}_t0_maxerr"] = float(np.max(np.abs(
            exact_cell_means(case, edges, 0.0) - initial_means(case, edges))))
    # periodic mass of the S reference stays 1 over time
    edges = grid_edges("S", 64)
    h = 1.0 / 64
    out["S_mass_drift"] = float(abs(h * exact_cell_means("S", edges, 0.25).sum() - 1.0))
    # bisection residual at a nontrivial time
    x = np.linspace(0.03, 0.97, 25)
    feet = smooth_footpoints(x, 0.25)
    out["S_bisect_residual"] = float(np.max(np.abs(
        feet + 0.25 * _u0_smooth(feet) - x)))
    return out
