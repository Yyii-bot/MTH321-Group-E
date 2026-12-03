"""Independent reference solutions for the 1-D heat equation.

These functions are the verification lead's reference objects. They are
written independently of the solver loop (no solver code is imported here),
so they can act as an audit baseline:

- continuous exact solution  u(x,t) = sum_m A_m exp(-kappa m^2 pi^2 t) sin(m pi x)
- semi-discrete exact solution of the MOL system U'(t) = kappa/h^2 D U(t):
  mode m decays with exp(lambda_{h,m} t), lambda_{h,m} = -4 kappa/h^2 sin^2(m pi / 2N),
  evaluated on the interior grid x_i = i/N.

The dual-mode profile sin(pi x) + 0.4 sin(2 pi x) is the H4 timing-case
initial datum.
"""

from __future__ import annotations

import numpy as np


def exact_continuous(x: np.ndarray, t: float, kappa: float = 1.0,
                     modes=((1, 1.0),)) -> np.ndarray:
    """Continuous exact solution at arbitrary points x."""
    x = np.asarray(x, dtype=float)
    u = np.zeros_like(x)
    for m, A in modes:
        u = u + A * np.exp(-kappa * (m * np.pi) ** 2 * t) * np.sin(m * np.pi * x)
    return u


def lambda_h(m: int, N: int, kappa: float = 1.0) -> float:
    """Exact semi-discrete eigenvalue of kappa/h^2 D for sine mode m."""
    h = 1.0 / N
    return -4.0 * kappa / h**2 * np.sin(m * np.pi / (2.0 * N)) ** 2


def exact_semidiscrete(N: int, t: float, kappa: float = 1.0,
                       modes=((1, 1.0),)) -> np.ndarray:
    """Semi-discrete exact solution on the interior grid (length N-1)."""
    h = 1.0 / N
    x = np.arange(1, N) * h
    U = np.zeros(N - 1)
    for m, A in modes:
        U = U + A * np.exp(lambda_h(m, N, kappa) * t) * np.sin(m * np.pi * x)
    return U


def sine_mode(N: int, m: int) -> np.ndarray:
    """Discrete sine eigenvector phi_{m,i} = sin(m pi i / N), i = 1..N-1."""
    return np.sin(m * np.pi * np.arange(1, N) / N)


DUAL_MODES = ((1, 1.0), (2, 0.4))  # H4 initial datum sin(pi x) + 0.4 sin(2 pi x)


def u0_smooth(x: np.ndarray) -> np.ndarray:
    """Smooth baseline datum sin(pi x) (H1, H2, H3a uses sine_mode directly)."""
    return np.sin(np.pi * x)


def u0_dual(x: np.ndarray) -> np.ndarray:
    """Dual-mode datum for H4."""
    return np.sin(np.pi * x) + 0.4 * np.sin(2.0 * np.pi * x)


# --- reference self-checks (run at import time from tests / experiments) ---

def self_check() -> dict:
    """Cheap internal consistency checks of the reference objects."""
    out = {}
    N = 32
    # t=0: semi-discrete reference must reproduce the sampled initial datum
    U0 = exact_semidiscrete(N, 0.0)
    x = np.arange(1, N) / N
    out["semidiscrete_t0_maxerr"] = float(np.max(np.abs(U0 - np.sin(np.pi * x))))
    # continuous reference at t=0 equals sin(pi x)
    out["continuous_t0_maxerr"] = float(
        np.max(np.abs(exact_continuous(x, 0.0) - np.sin(np.pi * x))))
    # semi-discrete mode stays a mode: U(t) is proportional to U(0)
    U1 = exact_semidiscrete(N, 0.01)
    ratio = U1[1:] / U0[1:]
    out["semidiscrete_modal_ratio_spread"] = float(np.max(np.abs(ratio - ratio[0])))
    return out
