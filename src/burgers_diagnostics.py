"""Verification diagnostics for the Burgers finite-volume benchmarks.

L1 error against exact cell means, discrete mass budget, extrema, total
variation (periodic wrap for S; ghost end jumps for J/R), Kruzhkov discrete
entropy residuals, and shock location/thickness from the unique-crossing
rule (non-unique crossings are flagged, never silently dropped).
"""

from __future__ import annotations

import numpy as np

from src.burgers import GHOST, interface_fluxes

ENTROPY_LEVELS = (-0.5, 0.0, 0.5)


def l1_error(U, ref, h) -> float:
    """L1 = h * sum |U_j - ref_j| over cell means."""
    return float(h * np.sum(np.abs(np.asarray(U) - np.asarray(ref))))


def total_variation(U, case: str) -> float:
    U = np.asarray(U, dtype=float)
    tv = float(np.sum(np.abs(np.diff(U))))
    ghost = GHOST[case]
    if ghost is None:                       # periodic: include wrap jump
        return tv + abs(U[0] - U[-1])
    return tv + abs(U[0] - ghost[0]) + abs(U[-1] - ghost[1])


def kruzhkov_positive_residual(U_old, U_new, lam, case, flux,
                               levels=ENTROPY_LEVELS) -> float:
    """Max positive part of the discrete Kruzhkov entropy residual.

    For each constant k:  |U_new - k| - |U_old - k| + lam (Q_R - Q_L) <= 0
    with Q_k(a,b) = F(a v k, b v k) - F(a ^ k, b ^ k) on every interface
    (ghost states included). Returns the largest positive residual over all
    cells and levels; ~0 (round-off) for a monotone scheme.
    """
    ghost = GHOST[case]
    old_ext = np.concatenate(([ghost[0]], U_old, [ghost[1]])) if ghost \
        else np.concatenate(([U_old[-1]], U_old, [U_old[0]]))
    worst = 0.0
    for k in levels:
        Q = flux(np.maximum(old_ext[:-1], k), np.maximum(old_ext[1:], k)) \
            - flux(np.minimum(old_ext[:-1], k), np.minimum(old_ext[1:], k))
        res = np.abs(U_new - k) - np.abs(U_old - k) + lam * np.diff(Q)
        worst = max(worst, float(np.max(res)))
    return max(0.0, worst)


def unique_crossing(x, U, level):
    """Linear-interpolation crossing of `level`; flags missing/multiple."""
    x = np.asarray(x, dtype=float)
    U = np.asarray(U, dtype=float)
    d = U - level
    exact_hits = np.flatnonzero(d == 0)
    brackets = np.flatnonzero(d[:-1] * d[1:] < 0)
    if len(exact_hits) + len(brackets) != 1:
        return np.nan, "missing" if not (len(exact_hits) or len(brackets)) \
            else "multiple"
    if len(exact_hits):
        return float(x[exact_hits[0]]), "ok"
    i = int(brackets[0])
    return float(x[i] + (x[i + 1] - x[i]) * (level - U[i]) / (U[i + 1] - U[i])), "ok"


def shock_metrics(centers, U) -> dict:
    """Shock position (0.5 crossing) and 0.9-0.1 transition thickness."""
    x90, s90 = unique_crossing(centers, U, 0.9)
    x50, s50 = unique_crossing(centers, U, 0.5)
    x10, s10 = unique_crossing(centers, U, 0.1)
    flags = [f"{lv}:{st}" for lv, st in ((0.9, s90), (0.5, s50), (0.1, s10))
             if st != "ok"]
    h = float(centers[1] - centers[0])
    width = x10 - x90
    return dict(x_shock=x50, thickness=width, thickness_cells=width / h,
                crossing_status=",".join(flags) if flags else "ok")
