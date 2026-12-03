"""Heat equation baseline solvers: FTCS / BE / CN.

Model: u_t = kappa * u_xx on (0,1), homogeneous Dirichlet u(0,t)=u(1,t)=0.

Notation (locked, per team checklist): N = number of spatial intervals,
h = 1/N, interior unknowns U[0..N-2] correspond to x_i = i*h, i = 1..N-1.
Endpoints are implicitly zero and never stored.

Library boundary statement (Brief hard requirement):
- All discrete operators, time-stepping and boundary handling are self-written.
- Implicit tridiagonal solves, TWO documented backends (run_heat backend=...):
  * "thomas" (DEFAULT): self-written Thomas algorithm (thomas_factor /
    thomas_solve below); direct solve, no parameters/tolerances.
  * "lapack": LAPACK dpttrf/dpttrs via scipy.linalg.lapack (symmetric
    positive-definite tridiagonal LDL^T factor + solve; direct, no
    tolerances) — same choice as the team implementation package, used here
    for the backend-sensitivity timing study (experiments/run_H4_backend.py).
  The matrices involved are strictly diagonally dominant (BE: diag 1+2r,
  off -r; CN LHS: diag 1+r, off -r/2), so both backends are stable without
  pivoting; the algebraic solve error is verified in tests (relative
  backward residual rho <= 1e-12), far below the PDE discretisation error
  we measure (>= 1e-6). All H1-H4 verification results use the default
  self-written backend; the LAPACK backend is used ONLY for the labelled
  backend-timing diagnostic, never for error tables.
"""

from __future__ import annotations

import numpy as np

BLOW_LIMIT = 1.0e6


def apply_D(U: np.ndarray) -> np.ndarray:
    """Second-difference operator D = tridiag(1,-2,1) on interior nodes.

    Values outside the array are implicitly zero (homogeneous Dirichlet).
    """
    d = -2.0 * U
    d[:-1] += U[1:]
    d[1:] += U[:-1]
    return d


# ---------------------------------------------------------------------------
# Self-written Thomas algorithm (factor once, reuse for every time step)
# ---------------------------------------------------------------------------

def thomas_factor(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray):
    """Factor a tridiagonal matrix. Returns (l, d, u) reusable representation.

    lower: length n-1 (sub-diagonal), diag: length n, upper: length n-1.
    """
    n = diag.size
    l = lower.astype(float).copy()
    d = diag.astype(float).copy()
    u = upper.astype(float).copy()
    for i in range(1, n):
        l[i - 1] /= d[i - 1]
        d[i] -= l[i - 1] * u[i - 1]
    return l, d, u


def thomas_solve(fact, b: np.ndarray) -> np.ndarray:
    l, d, u = fact
    n = d.size
    y = np.empty(n)
    y[0] = b[0]
    for i in range(1, n):
        y[i] = b[i] - l[i - 1] * y[i - 1]
    x = np.empty(n)
    x[-1] = y[-1] / d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (y[i] - u[i] * x[i + 1]) / d[i]
    return x


def be_factor(n: int, r: float):
    return thomas_factor(-r * np.ones(n - 1), (1 + 2 * r) * np.ones(n),
                         -r * np.ones(n - 1))


def cn_factor(n: int, r: float):
    return thomas_factor(-0.5 * r * np.ones(n - 1), (1 + r) * np.ones(n),
                         -0.5 * r * np.ones(n - 1))


def make_implicit_solve(n: int, c: float, backend: str = "thomas"):
    """Reusable solver for (I - c D) x = b, factored ONCE and reused.

    backend "thomas": self-written Thomas (default for all verification).
    backend "lapack": LAPACK dpttrf/dpttrs via scipy (declared library use;
    labelled backend-timing diagnostic only).
    """
    if backend == "thomas":
        fact = thomas_factor(-c * np.ones(max(n - 1, 0)),
                             (1 + 2 * c) * np.ones(n),
                             -c * np.ones(max(n - 1, 0)))
        return lambda b: thomas_solve(fact, b)
    if backend == "lapack":
        from scipy.linalg.lapack import dpttrf, dpttrs
        if n == 1:  # LAPACK needs zero-length subdiagonal storage avoided
            return lambda b: b / (1 + 2 * c)
        d, e, info = dpttrf((1 + 2 * c) * np.ones(n), -c * np.ones(n - 1))
        if info != 0:
            raise ArithmeticError(f"LAPACK dpttrf info={info}")

        def solve(b):
            x, info = dpttrs(d, e, np.asarray(b, dtype=float)[:, None])
            if info != 0:
                raise ArithmeticError(f"LAPACK dpttrs info={info}")
            return x[:, 0]

        return solve
    raise ValueError(f"unknown backend {backend!r}")


def step_ftcs(U: np.ndarray, r: float) -> np.ndarray:
    return U + r * apply_D(U)


def step_be(U: np.ndarray, r: float, fact) -> np.ndarray:
    return thomas_solve(fact, U)


def step_cn(U: np.ndarray, r: float, fact) -> np.ndarray:
    return thomas_solve(fact, U + 0.5 * r * apply_D(U))


# ---------------------------------------------------------------------------
# Unified runner
# ---------------------------------------------------------------------------

def run_heat(scheme: str, N: int, M: int, kappa: float = 1.0,
             T: float | None = None, r: float | None = None,
             u0=None, U0: np.ndarray | None = None,
             snapshot_times=(), keep_history: bool = False,
             allow_unstable: bool = False, exp_label: str = "",
             backend: str = "thomas"):
    """Run one heat-equation experiment.

    Fixed-step mode: give T and M -> dt = T/M (actual r is reported).
    Stress mode: give r -> dt = r*h^2/kappa (step numbers and actual times
    are recorded).

    scheme: 'FTCS' | 'BE' | 'CN'. FTCS requires r <= 1/2 unless
    allow_unstable=True is passed with an explicit experiment label.
    backend: implicit-solve backend, 'thomas' (default, self-written) or
    'lapack' (declared library diagnostic use).

    Returns a dict with snapshots, times, status ('ok'|'blowup'|'nan'),
    stop_step, and the actual r, dt, h used.
    """
    if N < 2:
        raise ValueError("config check: N >= 2 required")
    if kappa <= 0:
        raise ValueError("config check: kappa > 0 required")
    h = 1.0 / N
    n = N - 1
    if r is not None:
        dt = r * h * h / kappa
    else:
        if T is None:
            raise ValueError("give either T (fixed-step mode) or r (stress mode)")
        dt = T / M
        r = kappa * dt / h**2
    if dt <= 0:
        raise ValueError("config check: dt > 0 required")
    if scheme == "FTCS" and r > 0.5 and not allow_unstable:
        raise ValueError(
            f"FTCS safety fuse: r={r:.6g} > 1/2. Pass allow_unstable=True with "
            f"an experiment label to override (got label {exp_label!r}).")

    if U0 is None:
        x = np.arange(1, N) * h
        U = np.asarray(u0(x), dtype=float)
    else:
        U = np.asarray(U0, dtype=float).copy()
    if U.size != n:
        raise ValueError(f"config check: interior array length must be N-1={n}")

    solve = None
    if scheme == "BE":
        solve = make_implicit_solve(n, r, backend)        # I - r D
    elif scheme == "CN":
        solve = make_implicit_solve(n, 0.5 * r, backend)  # I - (r/2) D
    elif scheme != "FTCS":
        raise ValueError(f"unknown scheme {scheme!r}")

    snap_idx = {}
    if T is not None and len(snapshot_times):
        for ts in snapshot_times:
            k = int(round(ts / dt))
            if 0 <= k <= M:
                snap_idx[k] = ts
    snaps = {0.0: U.copy()} if 0 in snap_idx else {}
    history = [U.copy()] if keep_history else None

    status, stop_step, stop_reason = "ok", M, ""
    for k in range(1, M + 1):
        if scheme == "FTCS":
            U = step_ftcs(U, r)
        elif scheme == "BE":
            U = solve(U)
        else:
            U = solve(U + 0.5 * r * apply_D(U))
        if not np.all(np.isfinite(U)):
            status, stop_step, stop_reason = "nan", k, "NaN/Inf encountered"
            break
        if np.max(np.abs(U)) > BLOW_LIMIT:
            status, stop_step, stop_reason = "blowup", k, \
                f"amplitude exceeded {BLOW_LIMIT:.0e}"
            break
        if k in snap_idx:
            snaps[float(k * dt)] = U.copy()
        if keep_history:
            history.append(U.copy())

    return {
        "scheme": scheme, "N": N, "M": M, "h": h, "dt": dt, "r": r, "T": T,
        "backend": backend if scheme != "FTCS" else "explicit",
        "status": status, "stop_step": stop_step, "stop_reason": stop_reason,
        "snapshots": snaps, "history": history, "U_final": U if status == "ok" else None,
        "t_final": stop_step * dt,
    }
