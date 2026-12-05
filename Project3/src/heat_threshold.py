"""Measure FTCS stability and positivity transitions on finite Dirichlet grids (H5)."""
from pathlib import Path
from typing import Callable

import numpy as np

from diagnostics import modal_projection
from heat import run_heat
from heat_experiments import save_table
from references import sine_mode


GRIDS = (8, 16, 32, 64, 128)
BISECTIONS = 40
PROBE_STEPS = 24


def bisect_transition(excess: Callable[[float], float], left=0.45, right=0.65):
    low_value, high_value = excess(left), excess(right)
    if not (np.isfinite([low_value, high_value]).all() and left < right and low_value <= 0 < high_value):
        raise ValueError("The interval must bracket an admissible-to-violating transition.")
    for _ in range(BISECTIONS):
        mid = 0.5 * (left + right)
        value = excess(mid)
        if not np.isfinite(value):
            raise ArithmeticError("Transition diagnostic became non-finite.")
        if value > 0:
            right = mid
        else:
            left = mid
    return left, right


def dirichlet_amplification(n_intervals: int, r: float) -> np.ndarray:
    n = n_intervals - 1
    off = np.full(n - 1, r)
    return np.diag(np.full(n, 1.0 - 2.0 * r)) + np.diag(off, 1) + np.diag(off, -1)


def advance(n: int, initial, r: float, steps: int = 1):
    solved = run_heat("FTCS", n, steps, initial, r=r, save_steps=(1,), stress=True)
    if solved.status != "ok":
        raise ArithmeticError(f"FTCS probe stopped at step {solved.stop_step}: {solved.status}")
    return solved.snapshots


def grid_experiment(n: int):
    phi = sine_mode(n, n - 1)
    pulse = np.zeros(n - 1)
    center = (n - 1) // 2
    pulse[center] = 1.0

    def modal_excess(r):
        state = advance(n, phi, r)[1]
        return abs(modal_projection(state, phi)) - 1.0

    def negativity(r):
        return -advance(n, pulse, r)[1][center]

    left, right = bisect_transition(modal_excess)
    pos_left, pos_right = bisect_transition(negativity)
    measured = 0.5 * (left + right)
    positivity = 0.5 * (pos_left + pos_right)
    gap = measured - positivity

    minimum = np.linalg.eigvalsh(dirichlet_amplification(n, 1.0))[0] - 1.0
    matrix_limit = -2.0 / minimum
    exact_limit = 0.5 / np.cos(np.pi / (2.0 * n)) ** 2
    probes = [
        ("fixed_049", 0.49),
        ("fixed_050", 0.50),
        ("fixed_051", 0.51),
        ("fixed_055", 0.55),
        ("stable_negative_pulse", positivity + 0.5 * gap),
        ("just_below", measured - 0.125 * gap),
        ("just_above", measured + 0.125 * gap),
    ]
    rows, residuals = [], []
    for name, r in probes:
        states = advance(n, phi, r, PROBE_STEPS)
        first = states[1]
        gain = modal_projection(first, phi)
        gain_residual = float(np.max(np.abs(first - gain * phi)))
        residuals.append(gain_residual)
        final_amplitude = modal_projection(states[PROBE_STEPS], phi)
        expected = gain**PROBE_STEPS
        full_matrix = dirichlet_amplification(n, r)
        eigenvalues = np.linalg.eigvalsh(full_matrix)
        pulse_state = advance(n, pulse, r)[1]
        rho = float(np.max(np.abs(eigenvalues)))
        stable = rho <= 1.0
        pulse_negative = bool(np.min(pulse_state) < 0.0)
        passed = (
            gain_residual <= 1e-12
            and abs(gain - eigenvalues[0]) <= 1e-12
            and np.max(np.abs(pulse_state - full_matrix[:, center])) <= 1e-12
            and np.isclose(final_amplitude, expected, atol=1e-12, rtol=2e-12)
            and stable == (r < measured)
            and pulse_negative == (r > 0.5)
        )
        rows.append(
            dict(
                case_id="H5",
                N=n,
                h=1.0 / n,
                probe=name,
                r=r,
                dt=r / n**2,
                steps=PROBE_STEPS,
                mode=n - 1,
                signed_gain=gain,
                amplitude_final=final_amplitude,
                amplitude_expected=expected,
                spectral_radius=rho,
                pulse_center=float(pulse_state[center]),
                pulse_minimum=float(np.min(pulse_state)),
                negative_nodes=int(np.sum(pulse_state < 0.0)),
                mode_grows=bool(abs(gain) > 1.0),
                pulse_negative=pulse_negative,
                passed=bool(passed),
            )
        )
    passed = (
        gap > 0
        and max(abs(measured - matrix_limit), abs(measured - exact_limit), abs(positivity - 0.5)) < 5e-12
        and all(row["passed"] for row in rows)
    )
    summary = dict(
        case_id="H5",
        N=n,
        h=1.0 / n,
        r_modal_measured=measured,
        r_spectral_matrix=matrix_limit,
        r_exact=exact_limit,
        r_positivity_measured=positivity,
        gap_to_half=measured - 0.5,
        grid_order=None,
        modal_bracket_width=right - left,
        bisections=BISECTIONS,
        max_gain_residual=max(residuals),
        passed=bool(passed),
    )
    return summary, rows


def run(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    summaries, probes = [], []
    for n in GRIDS:
        row, measured = grid_experiment(n)
        if summaries:
            previous = summaries[-1]
            row["grid_order"] = float(np.log(previous["gap_to_half"] / row["gap_to_half"]) / np.log(previous["h"] / row["h"]))
        summaries.append(row)
        probes.extend(measured)
    save_table(output / "heat_threshold.csv", summaries)
    save_table(output / "heat_threshold_probes.csv", probes)
    if not all(row["passed"] for row in summaries):
        raise AssertionError("H5 cross-check failed; consult heat_threshold.csv.")
