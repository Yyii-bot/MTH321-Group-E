"""Core 1D homogeneous-Dirichlet heat equation solvers (FTCS, BE, CN).

Strict isolation rule (Project 3 Brief & Checklist):
- This solver module MUST NOT import or call any analytical reference functions.
- All continuous and semidiscrete reference solutions live exclusively in
  `src/references.py`.

Self-written vs. library boundary record:
- Self-written: discrete second-difference operator `apply_D`, explicit `step_ftcs`,
  implicit `step_be` / `step_cn`, safety-fuse driver `run_heat`, and the O(n)
  Thomas LDL^T solver in `src/tridiagonal.py` (`backend="thomas"`).
- External library option (`backend="lapack"`, default for H4 timing):
  * Library: `scipy.linalg.lapack`
  * Routines: `dpttrf` (SPD tridiagonal LDL^T factorization) and `dpttrs`
    (reused triangular solve across all M time steps for constant dt).
  * Parameters: `d = np.full(size, 1 + 2*c, dtype=np.float64)` (main diagonal),
    `e = np.full(size - 1, -c, dtype=np.float64)` (subdiagonal), `rhs[:, None]`.
  * Tolerance & accuracy justification: `dpttrf`/`dpttrs` is a direct O(n) solver
    with no iterative stopping tolerance. Normalized backward residual
    rho = ||AU - b||_inf / (||A||_inf ||U||_inf + ||b||_inf) is verified to be
    ~1e-16 <= 1e-12 across all grids and ratios, at least 10 orders of magnitude
    smaller than PDE discretization errors (1e-5 to 1e-3), and matches the
    self-written Thomas backend to < 1e-14.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.linalg.lapack import dpttrf, dpttrs

from tridiagonal import SymmetricTridiagonal


SCHEMES = ("FTCS", "BE", "CN")


def apply_D(u: np.ndarray) -> np.ndarray:
    """Apply the dimensionless 2nd-difference operator (1, -2, 1) with implicit zero endpoints."""
    result = -2.0 * u
    result[1:] += u[:-1]
    result[:-1] += u[1:]
    return result


def step_ftcs(u: np.ndarray, r: float) -> np.ndarray:
    """One explicit FTCS step: U^{n+1} = U^n + r D U^n."""
    return u + r * apply_D(u)


def factor_tridiagonal(size: int, c: float, backend: str = "lapack"):
    """Factor (I - c D) once in float64 and return a reusable solve(rhs) callable.

    See module docstring for exact library name, LAPACK routines (`dpttrf`/`dpttrs`),
    parameters, direct-solver tolerance policy, and error separation proof.
    """
    if not isinstance(size, Integral) or size < 1 or not np.isfinite(c) or c < 0:
        raise ValueError("Require a positive matrix order and a finite nonnegative diffusion ratio.")
    if backend == "thomas":
        return SymmetricTridiagonal.factor(
            np.full(size, 1.0 + 2.0 * c, dtype=np.float64),
            np.full(size - 1, -float(c), dtype=np.float64),
        ).solve
    if backend != "lapack":
        raise ValueError("Unknown tridiagonal backend; choose 'lapack' or 'thomas'.")
    if size == 1:
        # Scalar case avoids zero-length subdiagonal array in LAPACK dpttrf/dpttrs.
        return lambda b: np.asarray(b, dtype=np.float64) / (1.0 + 2.0 * c)

    diagonal, subdiagonal, info = dpttrf(
        np.full(size, 1.0 + 2.0 * c, dtype=np.float64),
        np.full(size - 1, -float(c), dtype=np.float64),
    )
    if info != 0:
        raise ArithmeticError(f"LAPACK dpttrf returned info={info}")

    def solve(rhs: np.ndarray) -> np.ndarray:
        answer, info_s = dpttrs(diagonal, subdiagonal, np.asarray(rhs, dtype=np.float64)[:, None])
        if info_s != 0:
            raise ArithmeticError(f"LAPACK dpttrs returned info={info_s}")
        return answer[:, 0]

    return solve


def step_be(u: np.ndarray, solve) -> np.ndarray:
    """One Backward Euler step reusing the pre-factored (I - r D) solver."""
    return solve(u)


def step_cn(u: np.ndarray, r: float, solve) -> np.ndarray:
    """One Crank-Nicolson step reusing the pre-factored (I - (r/2) D) solver."""
    return solve(u + (0.5 * r) * apply_D(u))


@dataclass
class HeatRun:
    snapshots: dict
    config: dict
    last_valid_step: int
    status: str
    stop_step: int | None

    @property
    def stopped_at(self) -> int | None:
        """Backward-compatible alias for stop_step."""
        return self.stop_step


def run_heat(
    scheme: str,
    N: int,
    M: int,
    initial,
    *,
    T: float | None = None,
    r: float | None = None,
    kappa: float = 1.0,
    save_steps=(),
    stress: bool = False,
    cap: float = 1e6,
    backend: str = "lapack",
) -> HeatRun:
    """Integrate interior heat-equation nodes on [0, 1] with zero Dirichlet BCs.

    Fixed-step mode: pass T (computes dt = T / M and reports actual r = kappa*dt*N^2).
    Stress mode: pass r (computes dt = r / (kappa*N^2) and T = M * dt).
    Safety fuse: always stops cleanly on NaN/Inf, and stops when max|U| > cap.
    """
    if (
        not isinstance(N, Integral)
        or N < 2
        or not isinstance(M, Integral)
        or M < 1
        or not np.isfinite(kappa)
        or kappa <= 0
        or scheme not in SCHEMES
    ):
        raise ValueError("Invalid grid N >= 2, step count M >= 1, kappa > 0, or scheme.")
    if backend not in ("thomas", "lapack"):
        raise ValueError("backend must be 'thomas' or 'lapack'.")
    if (T is None) == (r is None):
        raise ValueError("Specify exactly one of T or r.")

    dt = float(T) / M if T is not None else float(r) / (kappa * N**2)
    r_actual = kappa * dt * N**2
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(r_actual):
        raise ValueError("Invalid step size dt > 0.")
    if scheme == "FTCS" and r_actual > 0.5 and not stress:
        raise ValueError("FTCS r exceeds 1/2. Tag intentional stress experiments with stress=True.")
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("Amplitude cap must be finite and positive.")

    u = np.asarray(initial, dtype=np.float64).copy()
    if u.shape != (N - 1,) or not np.isfinite(u).all():
        raise ValueError("Initial data must be finite with shape (N - 1,).")

    selected = set(save_steps) | {M}
    if any(not isinstance(j, Integral) or j < 0 or j > M for j in selected):
        raise ValueError("Invalid snapshot step index.")

    config = dict(
        scheme=scheme,
        N=int(N),
        M=int(M),
        h=1.0 / N,
        dt=dt,
        r=r_actual,
        T=M * dt,
        kappa=float(kappa),
        backend=backend if scheme != "FTCS" else "explicit",
    )
    snapshots = {0: u.copy()} if 0 in selected else {}

    # Factor tridiagonal matrix ONCE per constant-step run and reuse in the loop.
    if scheme == "FTCS":
        def advance(v):
            return step_ftcs(v, r_actual)
    elif scheme == "BE":
        solve = factor_tridiagonal(N - 1, r_actual, backend)

        def advance(v):
            return step_be(v, solve)
    else:
        solve = factor_tridiagonal(N - 1, 0.5 * r_actual, backend)

        def advance(v):
            return step_cn(v, r_actual, solve)

    for j in range(1, M + 1):
        candidate = advance(u)
        finite = bool(np.isfinite(candidate).all())
        if not finite or (stress and float(np.max(np.abs(candidate))) > cap) or float(np.max(np.abs(candidate))) > cap:
            reason = "cap_exceeded" if finite else "nonfinite"
            snapshots[j - 1] = u.copy()
            return HeatRun(snapshots, config, j - 1, reason, j)
        u = candidate
        if j in selected:
            snapshots[j] = u.copy()

    return HeatRun(snapshots, config, int(M), "ok", None)
