"""Verification diagnostics for the heat-equation baseline.

Error norms, tridiagonal backward residual, modal projection.
These are the Verification lead's measuring instruments; they are shared by
the unit tests and by experiments H1-H4.

Norm convention (locked): errors are measured on interior nodes only,
  L_inf(e) = max_i |e_i|
  L2_h(e)  = sqrt( h * sum_i e_i^2 ),  h = 1/N.
"""

from __future__ import annotations

import numpy as np


def norm_linf(e: np.ndarray) -> float:
    return float(np.max(np.abs(e)))


def norm_l2_h(e: np.ndarray, h: float) -> float:
    return float(np.sqrt(h * np.sum(np.asarray(e, dtype=float) ** 2)))


def rel_l2_h(e: np.ndarray, ref: np.ndarray, h: float) -> float:
    """Relative interior-node L2_h error."""
    denom = norm_l2_h(ref, h)
    return norm_l2_h(e, h) / denom if denom > 0 else norm_l2_h(e, h)


def tridiag_matvec(lower, diag, upper, x: np.ndarray) -> np.ndarray:
    """Dense-free matvec for a tridiagonal matrix (audit use)."""
    y = diag * x
    y[:-1] += upper * x[1:]
    y[1:] += lower * x[:-1]
    return y


def backward_residual(lower, diag, upper, U, b) -> float:
    """Relative backward residual rho = ||A U - b||_inf / (||A||_inf ||U||_inf + ||b||_inf).

    Falls back to the absolute residual when the denominator vanishes.
    """
    r = tridiag_matvec(lower, diag, upper, U) - b
    num = float(np.max(np.abs(r))) if r.size else 0.0
    normA = float(np.max(np.abs(diag) +
                         np.abs(np.concatenate(([0.0], lower))) +
                         np.abs(np.concatenate((upper, [0.0])))))
    den = normA * float(np.max(np.abs(U))) + float(np.max(np.abs(b)))
    return num / den if den > 0 else num


def modal_projection(U: np.ndarray, phi: np.ndarray) -> float:
    """a_n = (phi^T U^n) / (phi^T phi)."""
    return float(np.dot(phi, U) / np.dot(phi, phi))


def amplification_theory(scheme: str, q: float) -> float:
    """Single-step amplification factor G(q), q = 4 r sin^2(m pi / 2N)."""
    if scheme == "FTCS":
        return 1.0 - q
    if scheme == "BE":
        return 1.0 / (1.0 + q)
    if scheme == "CN":
        return (1.0 - q / 2.0) / (1.0 + q / 2.0)
    if scheme == "semi":  # semi-discrete exact, independent fidelity baseline
        return float(np.exp(-q))
    raise ValueError(scheme)
