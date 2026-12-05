"""Diagnostics for Heat (norms, backward residual, modal projection/ratio) & Burgers (TV, entropy, shocks)."""
from math import isfinite, log
import numpy as np


def heat_norms(u: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    """Return interior-node discrete L2_h and L_inf error norms."""
    difference = np.asarray(u, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    l2h = float(np.linalg.norm(difference) / np.sqrt(len(difference) + 1))
    linf = float(np.max(np.abs(difference)))
    return l2h, linf


def l1_error(u: np.ndarray, reference: np.ndarray, h: float) -> float:
    """Return cell-average L1 error h * sum |U_j - u_bar_j|."""
    return float(h * np.sum(np.abs(np.asarray(u, dtype=np.float64) - np.asarray(reference, dtype=np.float64))))


def tridiagonal_backward_residual(matrix_dense: np.ndarray, u: np.ndarray, b: np.ndarray) -> float:
    """Normalized backward residual ||Au - b||_inf / (||A||_inf ||u||_inf + ||b||_inf), or absolute if zero scale."""
    res = float(np.linalg.norm(matrix_dense @ u - b, np.inf))
    scale = float(np.linalg.norm(matrix_dense, np.inf) * np.linalg.norm(u, np.inf) + np.linalg.norm(b, np.inf))
    return res / scale if scale > 0.0 else res


def modal_projection(u: np.ndarray, mode: np.ndarray) -> float:
    """Signed discrete Fourier-sine modal projection a_n = (phi^T U^n) / (phi^T phi)."""
    return float(np.dot(u, mode) / np.dot(mode, mode))


def modal_step_ratio(prev_amplitude: float | None, curr_amplitude: float, floor: float = 1e-12) -> tuple[float | None, str]:
    """Adjacent amplitude ratio a_n / a_{n-1}, disabled once |a_{n-1}| enters roundoff noise."""
    if prev_amplitude is None:
        return None, "initial"
    if not isfinite(prev_amplitude) or not isfinite(curr_amplitude):
        return float("nan"), "nonfinite"
    if abs(prev_amplitude) < floor:
        return float("nan"), "roundoff_disabled"
    return float(curr_amplitude / prev_amplitude), "ok"


def observed_order(coarse_scale: float, fine_scale: float, coarse_error: float, fine_error: float) -> float:
    """Observed order p = log(E_coarse / E_fine) / log(h_coarse / h_fine) for arbitrary refinement ratios."""
    if not all(isfinite(v) and v > 0.0 for v in (coarse_scale, fine_scale, coarse_error, fine_error)):
        raise ValueError("Order needs strictly positive finite scales and errors.")
    if coarse_scale <= fine_scale:
        raise ValueError("Refinement must strictly reduce the mesh or time step.")
    return (log(coarse_error) - log(fine_error)) / (log(coarse_scale) - log(fine_scale))


def total_variation(u: np.ndarray, ghost) -> float:
    """Total variation including periodic wrap jump (S) or ghost endpoint jumps (J/R)."""
    jumps = float(np.sum(np.abs(np.diff(u))))
    if ghost is None:
        return jumps + float(abs(u[0] - u[-1]))
    return jumps + float(abs(u[0] - ghost[0]) + abs(u[-1] - ghost[1]))


def kruzhkov_entropy_residuals(old: np.ndarray, new: np.ndarray, dt_over_h: float, ghost, flux, levels=(-0.5, 0.0, 0.5)) -> list[float]:
    """Positive part of max local Kruzhkov discrete entropy residual per level k."""
    extended = np.concatenate(([ghost[0]], old, [ghost[1]]))
    a, b = extended[:-1], extended[1:]
    result = []
    for k in levels:
        q = flux(np.maximum(a, k), np.maximum(b, k)) - flux(np.minimum(a, k), np.minimum(b, k))
        residual = np.abs(new - k) - np.abs(old - k) + dt_over_h * np.diff(q)
        result.append(max(0.0, float(np.max(residual))))
    return result


def _unique_crossing(x: np.ndarray, u: np.ndarray, level: float) -> tuple[float, str]:
    delta = u - level
    exact_hits = np.flatnonzero(delta == 0.0)
    brackets = np.flatnonzero(delta[:-1] * delta[1:] < 0.0)
    if len(exact_hits) + len(brackets) != 1:
        return float("nan"), "missing" if not (len(exact_hits) or len(brackets)) else "multiple"
    if len(exact_hits):
        return float(x[exact_hits[0]]), "ok"
    i = brackets[0]
    return float(x[i] + (x[i + 1] - x[i]) * (level - u[i]) / (u[i + 1] - u[i])), "ok"


def shock_metrics(centers: np.ndarray, u: np.ndarray) -> dict:
    """Linear cell-center interpolation for 0.5 shock position & 0.9-0.1 thickness with anomaly flagging."""
    x, u = np.asarray(centers, dtype=np.float64), np.asarray(u, dtype=np.float64)
    values = [_unique_crossing(x, u, level) for level in (0.9, 0.5, 0.1)]
    high, middle, low = (value for value, _ in values)
    flags = [f"{level}:{status}" for level, (_, status) in zip((0.9, 0.5, 0.1), values) if status != "ok"]
    width = float(low - high)
    return dict(
        x_shock=middle,
        width=width,
        width_cells=float(width / (x[1] - x[0])),
        crossing_status=",".join(flags) if flags else "ok",
    )
