"""Manufactured linear systems and end-to-end implicit heat trajectory checks."""
from pathlib import Path
import numpy as np

from diagnostics import tridiagonal_backward_residual
from heat import factor_tridiagonal, run_heat
from heat_experiments import save_table
from references import sine_mode


def run(output: Path):
    rows = []
    for N in (2, 8, 32, 128):
        x = np.arange(1, N, dtype=np.float64) / N
        profiles = {
            "constant": np.ones_like(x),
            "localized": (x == 0.5).astype(float),
            "mixed": np.sin(np.pi * x) + 0.27 * np.cos(3 * np.pi * x),
        }
        for c in (0.001, 0.5, 5.0, 1000.0):
            matrix = np.diag(np.full(N - 1, 1.0 + 2.0 * c))
            if N > 2:
                matrix += np.diag(np.full(N - 2, -c), 1) + np.diag(np.full(N - 2, -c), -1)
            factor = factor_tridiagonal(N - 1, c, "thomas")
            for name, known in profiles.items():
                rhs = matrix @ known
                recovered = factor(rhs)
                solution_error = float(np.linalg.norm(recovered - known, np.inf))
                backward_error = tridiagonal_backward_residual(matrix, recovered, rhs)
                rows.append(
                    dict(N=N, c=c, profile=name, backend="thomas", forward_linf=solution_error, backward_error=backward_error)
                )
    save_table(output / "linear_manufactured.csv", rows)

    rows = []
    for N in (8, 32, 128):
        u0 = sine_mode(N, 1) + 0.3 * sine_mode(N, N - 1)
        for scheme in ("BE", "CN"):
            for r in (0.25, 5.0, 25.0):
                steps = (1, 4, 16, 32)
                own = run_heat(scheme, N, 32, u0, r=r, save_steps=steps, backend="thomas")
                library = run_heat(scheme, N, 32, u0, r=r, save_steps=steps, backend="lapack")
                modes = np.array([1, N - 1])
                q = 4.0 * r * np.sin(modes * np.pi / (2.0 * N)) ** 2
                gains = 1.0 / (1.0 + q) if scheme == "BE" else (1.0 - 0.5 * q) / (1.0 + 0.5 * q)
                basis = np.column_stack((sine_mode(N, 1), sine_mode(N, N - 1)))
                for step in steps:
                    expected = basis @ (np.array([1.0, 0.3]) * gains**step)
                    a, b = own.snapshots[step], library.snapshots[step]
                    rows.append(
                        dict(
                            N=N,
                            r=r,
                            scheme=scheme,
                            step=step,
                            time=step * r / N**2,
                            thomas_modal_linf=float(np.max(np.abs(a - expected))),
                            lapack_modal_linf=float(np.max(np.abs(b - expected))),
                            backend_linf=float(np.max(np.abs(a - b))),
                        )
                    )
    save_table(output / "linear_trajectories.csv", rows)
