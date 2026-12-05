"""Core uniform-grid finite-volume solvers for 1D inviscid Burgers equation.

Strict isolation rule (Project 3 Brief & Checklist):
- This solver module MUST NOT import or compute continuum analytical reference
  solutions (`characteristic_feet`, `exact_burgers`). All exact reference
  solutions live exclusively in `src/references.py`.

Four decoupled core components:
  1. Uniform finite-volume grid and cell-average initialization (`grid`, `initial`).
  2. Periodic wrap / fixed far-field ghost boundary interfaces (`interface_fluxes`).
  3. Numerical fluxes: `flux_godunov(a, b)` and `flux_global_lf(a, b, A)`.
  4. Synchronous conservative updater (`step`, `run`) computing all interface
     fluxes once from the old time level so adjacent cells share the exact same
     face flux, returning boundary fluxes (F_L, F_R) and explicit `is_ref` tag.

Auxiliary controls strictly separated from the two FE conservative solvers:
  - Same-flux RK4 time integrator (`integrator="RK4"`, tagged `is_ref=True`),
    restricted strictly to B2 smooth time-reference runs.
  - Non-conservative upwind negative control (`method="nonconservative"`),
    restricted strictly to B3 J-case shock verification.
"""
import math
from numbers import Integral

import numpy as np

from diagnostics import kruzhkov_entropy_residuals, total_variation


SPEED = {"S": 1.2, "J": 1.0, "R": 1.0}
GHOST = {"S": None, "J": (1.0, 0.0), "R": (-1.0, 1.0)}
ENTROPY_LEVELS = (-0.5, 0.0, 0.5)


def grid(case: str, N: int) -> np.ndarray:
    """Return N+1 cell edges (S on [0, 1], J/R on [-1, 1])."""
    if case not in SPEED or not isinstance(N, Integral) or N < 2:
        raise ValueError("Expected case S/J/R and an integer N >= 2.")
    return np.linspace(0.0 if case == "S" else -1.0, 1.0, N + 1, dtype=np.float64)


def riemann_steps(N: int, T: float = 0.4) -> int:
    """Smallest multiple of 4 satisfying the common CFL condition A*dt/h <= 0.5."""
    if not isinstance(N, Integral) or N < 2 or not np.isfinite(T) or T <= 0:
        raise ValueError("N must be an integer >= 2 and T must be positive.")
    return 4 * math.ceil(T * N / 4)


def initial(case: str, edges: np.ndarray) -> np.ndarray:
    """Exact cell-average initial condition for S, J, and R cases."""
    edges = np.asarray(edges, dtype=np.float64)
    widths = np.diff(edges)
    if case == "S":
        centers = edges[:-1] + 0.5 * widths
        return 1.0 + 0.2 * np.sin(2.0 * np.pi * centers) * np.sinc(widths)
    if case not in GHOST:
        raise ValueError(f"Unknown Burgers case: {case}")
    left, right = GHOST[case]
    left_fraction = np.clip(-edges[:-1] / widths, 0.0, 1.0)
    return right + (left - right) * left_fraction


def flux_godunov(a, b):
    """Exact convex-flux Godunov Riemann flux for f(u) = u^2 / 2."""
    return 0.5 * np.maximum(np.maximum(np.asarray(a, dtype=np.float64), 0.0),
                            np.maximum(-np.asarray(b, dtype=np.float64), 0.0)) ** 2


def flux_global_lf(a, b, A: float):
    """Global Lax-Friedrichs (Rusanov) flux with fixed case-wide bound A."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return 0.25 * (a * a + b * b) - 0.5 * float(A) * (b - a)


def interface_fluxes(u: np.ndarray, ghost, flux) -> np.ndarray:
    """Compute all N+1 interface fluxes once from old state; periodic reuses face 0."""
    n = u.size
    if ghost is None:
        faces = np.empty(n + 1, dtype=np.float64)
        faces[:-1] = flux(np.roll(u, 1), u)
        faces[-1] = faces[0]
        return faces
    extended = np.empty(n + 2, dtype=np.float64)
    extended[1:-1] = u
    extended[0], extended[-1] = ghost
    return flux(extended[:-1], extended[1:])


def _select_flux(method: str, A: float):
    if method == "Godunov":
        return flux_godunov
    if method == "GLF":
        return lambda a, b: flux_global_lf(a, b, A)
    raise ValueError("Numerical flux must be 'Godunov' or 'GLF'.")


def step(u, case: str, method: str, dt_over_h: float, ghost=None, *, speed_bound=None):
    """One synchronous conservative Forward Euler step returning (U^{n+1}, faces)."""
    u = np.asarray(u, dtype=np.float64)
    if case not in SPEED or u.ndim != 1 or not u.size or not np.isfinite(u).all():
        raise ValueError("Supply a finite 1-D array of cell means and a known boundary case.")
    A = SPEED[case] if speed_bound is None else float(speed_bound)
    if not np.isfinite(A) or A <= 0:
        raise ValueError("A must be a finite positive upper bound on the wave speeds.")
    if not np.isfinite(dt_over_h) or dt_over_h <= 0 or A * dt_over_h > 0.5 + 1e-14:
        raise ValueError("Require 0 < A*dt/h <= 0.5.")

    boundary = GHOST[case] if ghost is None else ghost
    max_speed = float(np.max(np.abs(u)))
    if boundary is not None:
        boundary = np.asarray(boundary, dtype=np.float64)
        if boundary.shape != (2,) or not np.isfinite(boundary).all():
            raise ValueError("Far-field boundaries require two finite states.")
        max_speed = max(max_speed, float(np.max(np.abs(boundary))))
    if max_speed > A + 16 * np.finfo(float).eps * A:
        raise ValueError("A must cover internal and ghost wave speeds.")

    faces = interface_fluxes(u, boundary, _select_flux(method, A))
    return u - dt_over_h * np.diff(faces), faces


def _rk4_step(u: np.ndarray, dt_over_h: float, boundary, flux) -> np.ndarray:
    """Classical RK4 step for the same semidiscrete spatial flux (B2 reference only)."""
    def increment(v):
        return -dt_over_h * np.diff(interface_fluxes(v, boundary, flux))

    k1 = increment(u)
    k2 = increment(u + 0.5 * k1)
    k3 = increment(u + 0.5 * k2)
    k4 = increment(u + k3)
    return u + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def run(case: str, N: int, M: int, T: float, method: str, steps=None, audit: bool = False, integrator: str = "FE"):
    """Evolve Burgers FVM and return (snapshots, audit_history).

    - `method="nonconservative"` is restricted to case J with FE and audit=False.
    - `integrator="RK4"` is restricted to smooth reference case S with audit=False,
      and is explicitly tagged `is_ref=True` in caller records.
    """
    edges = grid(case, N)
    if not isinstance(M, Integral) or M < 1 or not np.isfinite(T) or T <= 0:
        raise ValueError("Expected positive integer M and finite positive T.")
    h = float((edges[-1] - edges[0]) / N)
    dt = float(T) / M
    ratio = dt / h
    if SPEED[case] * ratio > 0.5 + 1e-14:
        raise ValueError("Common CFL condition A*dt/h <= 0.5 is exceeded.")
    requested = {M} if steps is None else set(steps)
    if any(not isinstance(n, Integral) or n < 0 or n > M for n in requested):
        raise ValueError("Snapshots require integer step indices in [0, M].")

    control = method == "nonconservative"
    if control and (case != "J" or integrator != "FE" or audit):
        raise ValueError("The nonconservative control supports J with FE and no flux audit.")
    if integrator != "FE" and (integrator != "RK4" or case != "S" or audit):
        raise ValueError("RK4 is only a smooth time reference, without an FE audit.")

    flux = None if control else _select_flux(method, SPEED[case])
    ghost = GHOST[case]
    u = initial(case, edges)
    snapshots = {0: u.copy()} if 0 in requested else {}
    history = []

    if audit:
        base_mass = float(h * u.sum())
        base_l1 = float(h * np.abs(u).sum())
        base_tv = total_variation(u, ghost)
        base_min, base_max = float(u.min()), float(u.max())
        boundary_integral = 0.0
        boundary_absolute = 0.0

        def record(n, flux_left, flux_right, entropy):
            mass = float(h * u.sum())
            tv = total_variation(u, ghost)
            u_min, u_max = float(u.min()), float(u.max())
            history.append(dict(
                step=n,
                t=n * dt,
                is_ref=False,
                mass=mass,
                mass_residual=mass - base_mass + boundary_integral,
                mass_scale=max(1.0, base_l1, boundary_absolute),
                boundary_integral=boundary_integral,
                boundary_absolute_integral=boundary_absolute,
                F_L=flux_left,
                F_R=flux_right,
                u_left=float(u[0]),
                u_right=float(u[-1]),
                u_min=u_min,
                u_max=u_max,
                tv=tv,
                extrema_excess=max(0.0, base_min - u_min, u_max - base_max),
                tv_excess=max(0.0, tv - base_tv),
                entropy_k_minus_half=entropy[0],
                entropy_k_zero=entropy[1],
                entropy_k_plus_half=entropy[2],
                entropy_positive_max=max(entropy),
            ))

        record(0, np.nan, np.nan, [0.0] * 3 if case == "R" else [np.nan] * 3)

    for n in range(1, M + 1):
        old = u
        if control:
            upwind = np.concatenate(([ghost[0]], old[:-1]))
            u = old - ratio * old * (old - upwind)
        elif integrator == "RK4":
            u = _rk4_step(old, ratio, ghost, flux)
        else:
            faces = interface_fluxes(old, ghost, flux)
            u = old - ratio * np.diff(faces)
            if audit:
                boundary_integral += dt * float(faces[-1] - faces[0])
                boundary_absolute += dt * float(abs(faces[-1]) + abs(faces[0]))
                entropy = (
                    kruzhkov_entropy_residuals(old, u, ratio, ghost, flux, ENTROPY_LEVELS)
                    if case == "R"
                    else [np.nan] * 3
                )
                record(n, float(faces[0]), float(faces[-1]), entropy)
        if n in requested:
            snapshots[n] = u.copy()

    return snapshots, history
