"""Completed course scaffold for the fixed-end 1-D heat equation.

Public size n is the number of interior nodes. The H-series experiments use
N = n + 1 intervals. The core solver accepts both full blocks and a short end step.
"""
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy.sparse import diags

from heat import run_heat
from heat_experiments import experiment_h2


def initial_data(x):
    return np.sin(np.pi * x)


def exact_solution(x, t):
    return np.exp(-np.pi**2 * t) * np.sin(np.pi * x)


def laplacian_matrix(n, h):
    """Interior matrix L_h approximating +d^2/dx^2."""
    return diags((np.ones(n - 1), -2 * np.ones(n), np.ones(n - 1)), (-1, 0, 1), format="csc") / h**2


def _solve(scheme, n, dt, final_time, stress=False):
    if not isinstance(n, Integral) or n < 1:
        raise ValueError("n must count at least one interior node")
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(final_time) or final_time < 0:
        raise ValueError("require finite dt > 0 and final_time >= 0")
    N = n + 1
    x = np.arange(1, N) / N
    u = np.asarray(initial_data(x), dtype=float)
    if u.shape != x.shape or not np.isfinite(u).all():
        raise ValueError("initial_data must return a finite value per interior node")
    full = int(final_time // dt)
    remainder = final_time - full * dt
    tolerance = 8 * np.finfo(float).eps * final_time
    if abs(remainder - dt) <= tolerance and remainder > 0:
        full += 1
        remainder = 0.0
    for count, step in ((full, dt), (int(remainder > tolerance), remainder)):
        if count:
            result = run_heat(scheme, N, count, u, r=step * N**2, stress=stress)
            if result.status != "ok":
                raise FloatingPointError(f"Stress experiment stopped: {result.status}")
            u = result.snapshots[count]
    return x, u, final_time


def solve_ftcs(n, dt, final_time, *, stress=False):
    return _solve("FTCS", n, dt, final_time, stress=stress)


def solve_backward_euler(n, dt, final_time):
    return _solve("BE", n, dt, final_time)


def solve_crank_nicolson(n, dt, final_time):
    return _solve("CN", n, dt, final_time)


def error_at_final_time(method, n, dt, final_time=0.1, tol=None):
    if not np.isfinite(final_time) or final_time < 0.0:
        raise ValueError(f"final_time must be finite and nonnegative, got final_time={final_time!r}")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be finite and positive, got dt={dt!r}")
    if tol is None:
        n_steps = int(np.ceil(final_time / dt)) + 1
        tol = max(1e-12 * final_time, 8.0 * np.finfo(float).eps * final_time * n_steps)
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tol must be finite and nonnegative, got tol={tol!r}")
    x, u, t = method(n, dt, final_time)
    if not np.isfinite(t) or abs(t - final_time) > tol:
        raise ValueError(f"solver returned t={t!r}, not final_time={final_time} within tol={tol}")
    u = np.asarray(u)
    x = np.asarray(x)
    if u.shape != (n,) or not np.isfinite(u).all():
        raise ValueError(f"solver returned u of shape {u.shape}, expected ({n},) with finite entries")
    x_grid = np.arange(1, n + 1) / (n + 1)
    if x.shape != (n,) or not np.isfinite(x).all() or not np.allclose(x, x_grid, rtol=1e-10, atol=1e-12):
        raise ValueError(f"solver returned x of shape {x.shape}, expected interior grid x_j = j/(n+1)")
    err = np.sqrt((1.0 / (n + 1)) * np.sum((u - exact_solution(x, final_time)) ** 2))
    if not np.isfinite(err):
        raise ValueError(f"computed error is not finite ({err!r})")
    return err


def semidiscrete_exact(x, t, h):
    lam = -(4.0 / h**2) * np.sin(np.pi * h / 2.0) ** 2
    return np.exp(lam * t) * np.sin(np.pi * x)


def separated_refinement_protocol(output="refinement"):
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    experiment_h2(folder)
    return folder / "heat_h2.csv"
