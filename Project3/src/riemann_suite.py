"""Burgers Riemann verification on unaligned jumps and both wave directions (B6)."""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from burgers import riemann_steps, step


@dataclass(frozen=True)
class RiemannCase:
    name: str
    left: float
    right: float
    origin: float

    @property
    def kind(self):
        return "shock" if self.left > self.right else "fan"

    @property
    def feature_speed(self):
        return 0.5 * (self.left + self.right)


CASES = (
    RiemannCase("shock_right", 0.9, 0.1, 0.0713),
    RiemannCase("shock_left", -0.1, -0.9, -0.0713),
    RiemannCase("shock_mixed_left", 0.25, -0.75, 0.0713),
    RiemannCase("shock_stationary", 0.8, -0.8, 0.0713),
    RiemannCase("fan_right", 0.15, 0.85, 0.0713),
    RiemannCase("fan_left", -0.85, -0.15, 0.0713),
    RiemannCase("fan_transonic", -0.75, 0.4, 0.0713),
)
GRIDS = (64, 128, 256)
FINAL_TIME = 0.3


def exact_cell_means(edges, t, left, right, origin=0.0):
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("expected finite, strictly increasing cell edges")
    if not np.isfinite([t, left, right, origin]).all() or t < 0:
        raise ValueError("expected finite states, origin, and nonnegative time")
    widths = np.diff(edges)
    a, b = edges[:-1] - origin, edges[1:] - origin
    if left == right:
        return np.full_like(widths, left)
    if t == 0 or left > right:
        jump = t * (left + right) / 2
        left_fraction = np.clip((jump - a) / widths, 0, 1)
        return right + (left - right) * left_fraction

    lo, hi = t * left, t * right
    left_width = np.clip(lo - a, 0, widths)
    right_width = np.clip(b - hi, 0, widths)
    fan_left, fan_right = np.maximum(a, lo), np.minimum(b, hi)
    fan_width = np.maximum(0, fan_right - fan_left)
    integral = left * left_width + right * right_width
    inside = fan_width > 0
    integral[inside] += fan_width[inside] * ((fan_left[inside] + fan_right[inside]) / (2 * t))
    return integral / widths


def midpoint_position(centers, state, left, right):
    d = state - 0.5 * (left + right)
    hits = np.flatnonzero(d == 0)
    crossings = np.flatnonzero((d[:-1] < 0) & (d[1:] > 0) | (d[:-1] > 0) & (d[1:] < 0))
    if len(hits) + len(crossings) != 1:
        raise ArithmeticError("The midpoint is absent or has multiple crossings")
    if len(hits):
        return float(centers[hits[0]])
    i = crossings[0]
    return float(centers[i] - d[i] * (centers[i + 1] - centers[i]) / (d[i + 1] - d[i]))


def discontinuity_residuals(left, right, speed):
    flux_jump = (right**2 - left**2) / 2
    rh = flux_jump - speed * (right - left)
    quadratic = (right**3 - left**3) / 3 - speed * flux_jump
    k0 = (right * abs(right) - left * abs(left)) / 2 - speed * (abs(right) - abs(left))
    return rh, quadratic, k0


def stationary_controls():
    edges = np.linspace(-1, 1, 257)
    widths = np.diff(edges)
    rows = []
    for name, left, right in (("stationary_expansion", -1.0, 1.0), ("stationary_compression", 1.0, -1.0)):
        rh, quadratic, k0 = discontinuity_residuals(left, right, 0.0)
        frozen = exact_cell_means(edges, 0, left, right)
        admissible = exact_cell_means(edges, FINAL_TIME, left, right)
        rows.append(
            dict(
                case_id=name,
                u_left=left,
                u_right=right,
                speed=0.0,
                N=256,
                T=FINAL_TIME,
                rh_defect=rh,
                quadratic_entropy_production=quadratic,
                k0_entropy_production=k0,
                mass_difference=float(widths @ (frozen - admissible)),
                l1_error_vs_entropy_solution=float(widths @ np.abs(frozen - admissible)),
            )
        )
    return rows


def evolve(case, n, method, t_end=FINAL_TIME):
    edges = np.linspace(-1, 1, n + 1)
    h = 2.0 / n
    centers = (edges[1:] + edges[:-1]) / 2
    m = riemann_steps(n, t_end)
    dt = t_end / m
    states = case.left, case.right
    if max(map(abs, states)) > 1:
        raise ValueError("These two production fluxes use A=1")
    u = exact_cell_means(edges, 0, *states, case.origin)
    initial_mass = h * u.sum()
    net_out = max_mass = max_extrema = max_tv_growth = 0.0
    tv = abs(case.right - case.left)
    run_id = dict(case_id=case.name, kind=case.kind, flux=method, N=n, M=m, h=h, dt=dt, u_left=case.left, u_right=case.right, x0=case.origin)
    traces = []
    for k in range(1, m + 1):
        u, faces = step(u, "J", method, dt / h, ghost=states)
        net_out += dt * (faces[-1] - faces[0])
        max_mass = max(max_mass, abs(h * u.sum() - initial_mass + net_out))
        max_extrema = max(max_extrema, float(u.max() - max(states)), float(min(states) - u.min()))
        new_tv = float(np.sum(np.abs(np.diff(u))) + abs(case.left - u[0]) + abs(case.right - u[-1]))
        max_tv_growth = max(max_tv_growth, new_tv - tv)
        tv = new_tv
        if k % (m // 4) == 0:
            t = dt * k
            measured = midpoint_position(centers, u, *states)
            predicted = case.origin + case.feature_speed * t
            traces.append(dict(**run_id, step=k, t=t, x_exact=predicted, x_numerical=measured, error_h=abs(measured - predicted) / h))
    exact = exact_cell_means(edges, t_end, *states, case.origin)
    fitted, _ = np.polyfit([r["t"] for r in traces], [r["x_numerical"] for r in traces], 1)
    initial_phase = ((case.origin - edges[0]) / h) % 1
    result = dict(
        **run_id,
        T=t_end,
        initial_cell_fraction=float(initial_phase),
        err_l1=float(h * np.sum(np.abs(u - exact))),
        err_linf=float(np.max(np.abs(u - exact))),
        feature_speed_exact=case.feature_speed,
        feature_speed_fit=float(fitted),
        max_feature_error_h=max(r["error_h"] for r in traces),
        max_mass_residual=float(max_mass),
        max_tv_increase=float(max_tv_growth),
        max_extrema_excess=float(max_extrema),
    )
    profile = [dict(**run_id, T=t_end, x=float(x), numerical=float(num), exact=float(ref)) for x, num, ref in zip(centers, u, exact)]
    return result, traces, profile


def _save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    summary, positions, profiles = [], [], []
    for case in CASES:
        for method in ("Godunov", "GLF"):
            for n in GRIDS:
                result, traces, profile = evolve(case, n, method)
                summary.append(result)
                positions.extend(traces)
                if n == GRIDS[-1]:
                    profiles.extend(profile)
    controls = stationary_controls()
    for stem, records in (
        ("riemann_suite", summary),
        ("riemann_positions", positions),
        ("riemann_profiles", profiles),
        ("entropy_counterexample", controls),
    ):
        _save(output / f"{stem}.csv", records)
    for row in summary:
        if not all(row[key] <= 1e-11 for key in ("max_mass_residual", "max_tv_increase", "max_extrema_excess")):
            raise ArithmeticError(f"Riemann invariant failed: {row}")
        if row["N"] == GRIDS[-1] and abs(row["feature_speed_fit"] - row["feature_speed_exact"]) > 0.055:
            raise ArithmeticError(f"Riemann feature speed outside tolerance: {row}")
    for coarse, fine in zip(summary[:: len(GRIDS)], summary[len(GRIDS) - 1 :: len(GRIDS)]):
        if fine["err_l1"] > max(1e-13, coarse["err_l1"]):
            raise ArithmeticError(f"Riemann fine-grid error failed to improve: {fine}")
    expansion, compression = controls
    if not (
        expansion["quadratic_entropy_production"] > 0 > compression["quadratic_entropy_production"]
        and abs(expansion["l1_error_vs_entropy_solution"] - FINAL_TIME) < 1e-13
    ):
        raise ArithmeticError("Stationary expansion counterexample failed")
