"""Inviscid Burgers finite-volume solvers under test (verification share).

Equation: u_t + f(u)_x = 0, f(u) = u^2/2, f'(u) = u.
Cell means U_j over a uniform grid; conservative synchronous update
    U_j^{n+1} = U_j^n - lam * (F_{j+1/2} - F_{j-1/2}),  lam = dt/h,
where each interface flux is computed ONCE from the old time level and
shared by the two adjacent cells.

Cases (locked with the team plan):
    S: smooth periodic on [0,1), u0 = 1 + 0.2 sin(2 pi x), T = 1/4, A = 1.2
    J: single shock on [-1,1], u_L = 1, u_R = 0, T = 0.4, ghosts (1,0), A = 1
    R: transonic rarefaction on [-1,1], u_L = -1, u_R = 1, T = 0.4,
       ghosts (-1,1), A = 1
CFL sufficient condition (monotonicity): lambda * A <= 0.5, enforced here.

Library boundary: everything in this module is self-written numpy array
arithmetic; no library solver is called. The RK4 integrator and the
nonconservative update are REFERENCE / CONTROL tools only and are always
labelled as such in outputs (is_ref / is_control flags).
"""

from __future__ import annotations

import numpy as np

SPEED_BOUND = {"S": 1.2, "J": 1.0, "R": 1.0}
GHOST = {"S": None, "J": (1.0, 0.0), "R": (-1.0, 1.0)}


def grid_edges(case: str, N: int) -> np.ndarray:
    """N+1 uniform cell edges; S on [0,1], J/R on [-1,1]."""
    if case not in SPEED_BOUND or N < 2:
        raise ValueError("case in {S,J,R} and N >= 2 required")
    lo, hi = (0.0, 1.0) if case == "S" else (-1.0, 1.0)
    return np.linspace(lo, hi, N + 1)


def initial_means(case: str, edges: np.ndarray) -> np.ndarray:
    """Exact cell means of the initial data (analytic integration)."""
    e = np.asarray(edges, dtype=float)
    w = np.diff(e)
    if case == "S":
        c = e[:-1] + w / 2
        # cell average of sin over width w: sin(2 pi c) * sin(pi w)/(pi w)
        return 1.0 + 0.2 * np.sin(2 * np.pi * c) * np.sinc(w)
    uL, uR = GHOST[case]
    left_fraction = np.clip(-e[:-1] / w, 0.0, 1.0)  # share of cell left of x=0
    return uR + (uL - uR) * left_fraction


# ---------------------------------------------------------------------------
# Numerical fluxes
# ---------------------------------------------------------------------------

def flux_godunov(a, b):
    """Exact Riemann flux for the convex f(u) = u^2/2.

    a <= b (rarefaction): min over [a,b] -> f(a) if a >= 0, f(b) if b <= 0,
    0 if a < 0 < b.  a > b (shock): max(f(a), f(b)).
    Compact equivalent: 0.5 * max(max(a,0), max(-b,0))^2.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return 0.5 * np.maximum(np.maximum(a, 0.0), np.maximum(-b, 0.0)) ** 2


def flux_global_lf(a, b, A: float):
    """Global Lax-Friedrichs (Rusanov): [f(a)+f(b)]/2 - A(b-a)/2.

    A is FIXED per case (reachable-state bound), never adapted per step.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return 0.25 * (a * a + b * b) - 0.5 * A * (b - a)


def select_flux(method: str, A: float):
    if method == "Godunov":
        return flux_godunov
    if method == "GLF":
        return lambda a, b: flux_global_lf(a, b, A)
    raise ValueError(f"unknown flux {method!r}")


def interface_fluxes(U: np.ndarray, case: str, flux) -> np.ndarray:
    """Fluxes at all N+1 interfaces, each computed once and shared.

    S: periodic wrap (last interface duplicates the first by periodicity).
    J/R: constant far-field ghost states on both sides.
    Returns F_L = F[0] and F_R = F[-1] boundary fluxes implicitly in array.
    """
    ghost = GHOST[case]
    if ghost is None:
        F = np.empty(U.size + 1)
        F[:-1] = flux(np.roll(U, 1), U)
        F[-1] = F[0]
        return F
    ext = np.concatenate(([ghost[0]], U, [ghost[1]]))
    return flux(ext[:-1], ext[1:])


def step_fe(U, case, flux, lam):
    """Forward-Euler conservative synchronous step."""
    F = interface_fluxes(U, case, flux)
    return U - lam * np.diff(F), F


def step_rk4(U, case, flux, lam):
    """RK4 on the SAME semidiscrete flux operator.

    REFERENCE INTEGRATOR ONLY (B2 time reference). Strictly labelled and
    never mixed with the two FE solvers in outputs.
    """
    def inc(V):
        return -lam * np.diff(interface_fluxes(V, case, flux))
    k1 = inc(U)
    k2 = inc(U + k1 / 2)
    k3 = inc(U + k2 / 2)
    k4 = inc(U + k3)
    return U + (k1 + 2 * k2 + 2 * k3 + k4) / 6


def step_nonconservative(U, case, lam):
    """NEGATIVE CONTROL (B3): U_j^{n+1} = U_j - lam U_j (U_j - U_{j-1}).

    Nonconservative; on the aligned 1->0 jump the left plateau difference
    vanishes and the first right cell has U = 0, so the jump freezes.
    """
    upwind = np.concatenate(([GHOST[case][0]], U[:-1]))
    return U - lam * U * (U - upwind)


# ---------------------------------------------------------------------------
# Unified runner with per-step audit
# ---------------------------------------------------------------------------

def run_burgers(case: str, N: int, M: int, T: float, method: str,
                snapshot_steps=(), audit: bool = False):
    """Run one Burgers experiment.

    method: 'Godunov' | 'GLF' | 'RK4-Godunov' | 'RK4-GLF' (reference
    integrator) | 'nonconservative' (B3 negative control, J only).
    Returns dict with snapshots {step: U}, per-step audit rows (if audit),
    and the run configuration actually used.
    """
    if N < 2 or M < 1 or T <= 0:
        raise ValueError("config check: N >= 2, M >= 1, T > 0")
    edges = grid_edges(case, N)
    h = (edges[-1] - edges[0]) / N
    dt = T / M
    lam = dt / h
    A = SPEED_BOUND[case]
    if A * lam > 0.5 + 1e-14:
        raise ValueError(f"CFL violated: A*dt/h = {A * lam:.4f} > 0.5")

    is_ref, is_control = False, False
    if method.startswith("RK4-"):
        is_ref = True
        base = method[4:]
        flux = select_flux(base, A)
        stepper = lambda U: (step_rk4(U, case, flux, lam), None)
    elif method == "nonconservative":
        if case != "J":
            raise ValueError("negative control is defined for case J only")
        is_control = True
        stepper = lambda U: (step_nonconservative(U, case, lam), None)
    else:
        flux = select_flux(method, A)
        stepper = lambda U: step_fe(U, case, flux, lam)

    U = initial_means(case, edges)
    snaps = {0: U.copy()} if 0 in set(snapshot_steps) else {}
    history = []
    boundary_flux_sum = 0.0
    boundary_flux_abs = 0.0
    M0 = h * U.sum()
    if audit:
        from src.burgers_diagnostics import (kruzhkov_positive_residual,
                                             total_variation)
        history.append(dict(step=0, t=0.0, mass=M0, mass_residual=0.0,
                            F_L=np.nan, F_R=np.nan,
                            u_min=U.min(), u_max=U.max(),
                            tv=total_variation(U, case),
                            entropy_pos_max=0.0 if case == "R" else np.nan))
    for n in range(1, M + 1):
        old = U
        U, F = stepper(U)
        if audit and not is_control:
            boundary_flux_sum += dt * (F[-1] - F[0])
            boundary_flux_abs += dt * (abs(F[-1]) + abs(F[0]))
            from src.burgers_diagnostics import (kruzhkov_positive_residual,
                                                 total_variation)
            ent = (kruzhkov_positive_residual(old, U, lam, case, flux)
                   if case == "R" else np.nan)
            history.append(dict(
                step=n, t=n * dt, mass=h * U.sum(),
                mass_residual=h * U.sum() - M0 + boundary_flux_sum,
                F_L=float(F[0]), F_R=float(F[-1]),
                u_min=U.min(), u_max=U.max(),
                tv=total_variation(U, case), entropy_pos_max=ent))
        if n in set(snapshot_steps):
            snaps[n] = U.copy()

    return dict(case=case, method=method, N=N, M=M, h=h, dt=dt, lam=lam,
                A=A, lambda_A=A * lam, T=T, is_ref=is_ref,
                is_control=is_control, snapshots=snaps, history=history,
                boundary_flux_sum=boundary_flux_sum)
