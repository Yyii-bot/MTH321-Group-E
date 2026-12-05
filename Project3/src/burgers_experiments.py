"""B1-B5 numerical experiments for the verified finite-volume Burgers solvers."""
import csv
from functools import partial
from pathlib import Path

import numpy as np

import burgers as core
from config_loader import CONFIG
from diagnostics import l1_error, observed_order, shock_metrics
from references import exact_burgers, self_check_references
from timing import benchmark, summarize_timings


FLUXES = ("Godunov", "GLF")
SETTINGS = CONFIG["burgers"]
GRIDS = SETTINGS["refinement_N"]
SMOOTH_T = SETTINGS["S_final_time"]
RIEMANN_T = SETTINGS["J_R_final_time"]
TARGETS = SETTINGS["B5"]["targets"]


def save(output: Path, name: str, rows: list[dict]) -> None:
    with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def metadata(case_id: str, case: str, flux: str, n: int, m: int, end_time: float, *, is_ref: bool = False) -> dict:
    h = (1.0 if case == "S" else 2.0) / n
    a = 1.2 if case == "S" else 1.0
    return dict(
        case_id=case_id,
        case=case,
        flux=flux,
        N=n,
        M=m,
        T=end_time,
        h=h,
        dt=end_time / m,
        A=a,
        lambda_A=a * end_time / (h * m),
        is_ref=is_ref,
    )


def profile_rows(config: dict, t: float, edges: np.ndarray, numerical: np.ndarray, exact: np.ndarray) -> list[dict]:
    centers = 0.5 * (edges[:-1] + edges[1:])
    return [
        dict(**config, t=t, cell=j, x=float(x), numerical=float(value), exact=float(ref))
        for j, (x, value, ref) in enumerate(zip(centers, numerical, exact))
    ]


def b1(output: Path) -> None:
    """B1: Flux branches, consistency, constant preservation, one-step jump & boundary mass budget."""
    rows = []

    def check(method, check_name, actual, expected):
        error = abs(actual - expected)
        rows.append(
            dict(
                case_id="B1",
                flux=method,
                check=check_name,
                actual=actual,
                expected=expected,
                abs_error=error,
                passed=error <= 1e-14,
            )
        )

    for a, b, expected in [(1, 0, 0.5), (1, -1, 0.5), (-1, 1, 0.0), (-1, -0.5, 0.125)]:
        check("Godunov", f"flux({a},{b})", float(core.flux_godunov(a, b)), expected)
    check("GLF", "flux(-1,1)", float(core.flux_global_lf(-1, 1, 1)), -0.5)
    for flux in FLUXES:
        for state in np.linspace(-1, 1, 17):
            actual = (
                core.flux_godunov(state, state)
                if flux == "Godunov"
                else core.flux_global_lf(state, state, 1)
            )
            check(flux, f"consistent({state})", float(actual), state**2 / 2)
        for case, ghosts in [("S", None), ("J", (0.5, 0.5))]:
            kw = {} if ghosts is None else {"ghost": ghosts}
            u = np.full(8, 0.5)
            next_u, _ = core.step(u, case, flux, 0.25, **kw)
            check(flux, f"constant_{case}", float(np.max(np.abs(next_u - u))), 0.0)
        edges = core.grid("J", 8)
        old = core.initial("J", edges)
        new, faces = core.step(old, "J", flux, 0.5)
        left, right = (1.0, 0.25) if flux == "Godunov" else (0.875, 0.375)
        check(flux, "left_cell", float(new[3]), left)
        check(flux, "right_cell", float(new[4]), right)
        h = float(edges[1] - edges[0])
        check(flux, "mass_budget", float(h * np.sum(new - old)), float(0.5 * h * (faces[0] - faces[-1])))
    save(output, "b1_checks", rows)
    if not all(row["passed"] for row in rows):
        raise AssertionError("B1 checks failed; inspect b1_checks.csv")


class Audit:
    """Save all FE steps; aggregate invariant checks per monitored run."""

    def __init__(self, output: Path):
        self.output = output
        self.all_steps = []
        self.summaries = []

    def add(self, config: dict, history: list[dict]) -> None:
        mass0 = history[0]["mass"]
        tol = 1e-11 * max(1.0, config["A"], history[0]["tv"])
        for row in history:
            self.all_steps.append({**config, **row})
        residual = max(abs(row["mass_residual"]) for row in history)
        scaled = max(abs(row["mass_residual"]) / row["mass_scale"] for row in history)
        exact_mass_error = max(
            abs(row["mass"] - (mass0 + (0.5 * row["t"] if config["case"] == "J" else 0.0)))
            for row in history
        )
        tv = max(row["tv_excess"] for row in history)
        tv_step = max(0.0, max(b["tv"] - a["tv"] for a, b in zip(history, history[1:])))
        extrema = max(row["extrema_excess"] for row in history)
        entropy = max(row["entropy_positive_max"] for row in history[1:]) if config["case"] == "R" else None
        boundary_error = None
        if config["case"] in ("J", "R"):
            left, right = (1.0, 0.0) if config["case"] == "J" else (-1.0, 1.0)
            boundary_error = max(
                max(
                    abs(row["u_left"] - left),
                    abs(row["u_right"] - right),
                    abs(row["F_L"] - left**2 / 2),
                    abs(row["F_R"] - right**2 / 2),
                )
                for row in history[1:]
            )
        passed = (
            scaled <= 1e-11
            and exact_mass_error <= 1e-11 * max(1.0, abs(mass0))
            and tv <= tol
            and tv_step <= tol
            and extrema <= tol
            and (entropy is None or entropy <= 1e-11)
            and (boundary_error is None or boundary_error <= tol)
        )
        self.summaries.append(
            dict(
                **config,
                max_mass_residual=residual,
                max_scaled_mass_residual=scaled,
                max_exact_mass_error=exact_mass_error,
                max_entropy_positive=entropy,
                max_tv_excess=tv,
                max_tv_step_increase=tv_step,
                max_extrema_excess=extrema,
                max_boundary_error=boundary_error,
                passed=passed,
            )
        )

    def write(self) -> None:
        save(self.output, "b4_audit_steps", self.all_steps)
        save(self.output, "b4_audit_summary", self.summaries)


def rk4_reference(n: int, flux: str, m: int, t: float) -> np.ndarray:
    """Same-flux RK4 time reference strictly separated from FE runs (`is_ref=True`)."""
    return core.run("S", n, m, t, flux, integrator="RK4")[0][m]


def b2(output: Path, audit: Audit) -> None:
    """B2: Smooth periodic benchmark (N=64, M=64) + separated temporal & spatial refinement."""
    self_check_references()
    b2_cfg = SETTINGS["B2"]
    temporal, spatial, profiles, baseline, rk4_records = [], [], [], [], []
    for flux in FLUXES:
        for n in GRIDS:
            h = 1.0 / n
            t = SMOOTH_T
            edges = core.grid("S", n)
            exact = exact_burgers("S", edges, t)
            observed = {}
            time_steps = b2_cfg["time_M"] if n == b2_cfg["time_N"] else ()
            ref_m = 16 * n
            ref_coarse = rk4_reference(n, flux, ref_m // 2, t)
            ref = rk4_reference(n, flux, ref_m, t)
            m_space = b2_cfg["space_M_per_N"] * n

            def evolve(m_val):
                if m_val not in observed:
                    config = metadata("B2", "S", flux, n, m_val, t, is_ref=False)
                    snapshots, history = core.run("S", n, m_val, t, flux, audit=True)
                    observed[m_val] = snapshots[m_val]
                    audit.add(config, history)
                    if n == b2_cfg["baseline_N"] and m_val == b2_cfg["baseline_M"]:
                        profiles.extend(profile_rows(config, t, edges, snapshots[m_val], exact))
                        baseline.append(
                            dict(
                                **config,
                                err_l1=l1_error(snapshots[m_val], exact, h),
                                mass=history[-1]["mass"],
                                tv=history[-1]["tv"],
                            )
                        )
                return observed[m_val]

            for m_val in (*time_steps, m_space):
                evolve(m_val)
            for _ in range(8):
                ref_delta = l1_error(ref, ref_coarse, h)
                err_space = l1_error(ref, exact, h)
                space_time_error = l1_error(evolve(m_space), ref, h)
                smallest = min(l1_error(u, ref, h) for u in observed.values())
                if ref_delta > b2_cfg.get("max_rk4_ref_ratio", 0.01) * smallest:
                    ref_m *= 2
                    ref_coarse, ref = ref, rk4_reference(n, flux, ref_m, t)
                elif space_time_error > b2_cfg.get("max_time_space_ratio", 0.05) * err_space:
                    m_space *= 2
                    evolve(m_space)
                else:
                    break
            else:
                raise ArithmeticError(f"B2 separation/reference tolerance failed for {flux}, N={n}")

            rk4_records.append(
                dict(
                    **metadata("B2_rk4_ref", "S", flux, n, ref_m, t, is_ref=True),
                    integrator="RK4",
                    ref_coarse_M=ref_m // 2,
                    ref_difference=ref_delta,
                    min_observed_time_error=smallest,
                    err_space=err_space,
                )
            )
            common = dict(
                ref_scheme="same_flux_RK4",
                ref_M=ref_m,
                ref_coarse_M=ref_m // 2,
                ref_difference=ref_delta,
                min_observed_time_error=smallest,
                err_space=err_space,
            )
            prev_time = None
            for m_val in time_steps:
                err_time = l1_error(observed[m_val], ref, h)
                temporal.append(
                    dict(
                        **metadata("B2_time", "S", flux, n, m_val, t, is_ref=False),
                        **common,
                        err_time=err_time,
                        err_total=l1_error(observed[m_val], exact, h),
                        p_time=observed_order(prev_time[0], t / m_val, prev_time[1], err_time)
                        if prev_time
                        else None,
                    )
                )
                prev_time = (t / m_val, err_time)
            prev = spatial[-1] if spatial and spatial[-1]["flux"] == flux else None
            err_total_space = l1_error(observed[m_space], exact, h)
            spatial.append(
                dict(
                    **metadata("B2_space", "S", flux, n, m_space, t, is_ref=False),
                    **common,
                    err_time=space_time_error,
                    err_total=err_total_space,
                    time_space_ratio=space_time_error / err_space,
                    p_space=observed_order(prev["h"], h, prev["err_space"], err_space) if prev else None,
                    p_total=observed_order(prev["h"], h, prev["err_total"], err_total_space) if prev else None,
                )
            )

    for name, rows in [
        ("b2_temporal", temporal),
        ("b2_spatial", spatial),
        ("b2_profiles", profiles),
        ("b2_baseline", baseline),
        ("b2_rk4_reference", rk4_records),
    ]:
        save(output, name, rows)


def checkpoints(m: int) -> tuple[int, ...]:
    return tuple(q * m // 4 for q in (1, 2, 3, 4))


def b3_b4(output: Path, audit: Audit) -> None:
    """B3 (single shock, speed/width/L1 + nonconservative negative control) & B4 (transonic rarefaction)."""
    neg_n = SETTINGS["B3"]["negative_control_N"]
    sample_xs = SETTINGS["B4"]["sample_x"]
    for case, ident in [("J", "B3"), ("R", "B4")]:
        measurements, convergence, profiles, fits, samples = [], [], [], [], []
        for n in GRIDS:
            h, t = 2.0 / n, RIEMANN_T
            m = core.riemann_steps(n, t)
            steps = checkpoints(m)
            edges = core.grid(case, n)
            centers = 0.5 * (edges[:-1] + edges[1:])
            methods = (*FLUXES, "nonconservative") if case == "J" and n == neg_n else FLUXES
            refs = {s: exact_burgers(case, edges, t * s / m) for s in steps}
            for flux in methods:
                conservative = flux in FLUXES
                config = metadata(ident, case, flux, n, m, t, is_ref=False)
                states, history = core.run(case, n, m, t, flux, steps=steps, audit=conservative)
                if conservative:
                    audit.add(config, history)
                series = []
                for s in steps:
                    time = t * s / m
                    state = states[s]
                    row = dict(**config, step=s, t=time, err_l1=l1_error(state, refs[s], h))
                    if case == "J":
                        metrics = shock_metrics(centers, state)
                        position_error = abs(metrics["x_shock"] - 0.5 * time)
                        row.update(
                            **metrics,
                            x_exact=0.5 * time,
                            position_error=position_error,
                            within_2h=bool(position_error <= 2.0 * h),
                        )
                    series.append(row)
                measurements.extend(series)
                profiles.extend(profile_rows(config, t, edges, states[m], refs[m]))
                if conservative:
                    max_error = max(row["err_l1"] for row in series)
                    prev = next((row for row in reversed(convergence) if row["flux"] == flux), None)
                    convergence.append(
                        dict(
                            **config,
                            max_l1=max_error,
                            final_l1=series[-1]["err_l1"],
                            p_l1=observed_order(prev["h"], h, prev["max_l1"], max_error) if prev else None,
                        )
                    )
                if case == "J":
                    xs = np.array([row["x_shock"] for row in series])
                    if np.all(np.isfinite(xs)):
                        speed, intercept = np.polyfit([row["t"] for row in series], xs, 1)
                    else:
                        speed, intercept = np.nan, np.nan
                    fits.append(
                        dict(
                            **config,
                            speed=float(speed),
                            intercept=float(intercept),
                            speed_error=float(abs(speed - 0.5)),
                            threshold_applicable=bool(n >= 256 and conservative),
                            within_002=bool(abs(speed - 0.5) <= 0.02),
                            expected_negative_control=not conservative,
                        )
                    )
                else:
                    for x in sample_xs:
                        j = int(np.searchsorted(edges, x, side="right") - 1)
                        samples.append(
                            dict(
                                **config,
                                target_x=x,
                                cell=j,
                                x=float(centers[j]),
                                numerical=float(states[m][j]),
                                exact=float(refs[m][j]),
                                abs_error=float(abs(states[m][j] - refs[m][j])),
                            )
                        )
        tag = ident.lower()
        save(output, f"{tag}_convergence", convergence)
        save(output, f"{tag}_profiles", profiles)
        if case == "J":
            save(output, "b3_shocks", measurements)
            save(output, "b3_fits", fits)
        else:
            save(output, "b4_errors", measurements)
            save(output, "b4_samples", samples)


def b5(output: Path) -> None:
    """B5: Matched-accuracy fair timing on J shock across three L1 error targets."""
    b5_cfg = SETTINGS["B5"]
    t = RIEMANN_T
    candidates, jobs, chosen = {}, {}, {}
    n = b5_cfg["first_N"]
    while n <= b5_cfg["last_prescribed_N"] or len(chosen) < len(TARGETS) * len(FLUXES):
        if n > 16384:
            raise ArithmeticError("B5 targets still unmet after N=16384")
        edges = core.grid("J", n)
        h = 2.0 / n
        m = core.riemann_steps(n, t)
        steps = checkpoints(m)
        refs = {s: exact_burgers("J", edges, t * s / m) for s in steps}
        for flux in FLUXES:
            key = f"{flux}_{n}"
            jobs[key] = partial(core.run, "J", n, m, t, flux, steps=steps, audit=False)
            snapshots, _ = jobs[key]()
            errors = [l1_error(snapshots[s], refs[s], h) for s in steps]
            err = max(errors)
            candidates[key] = dict(
                **metadata("B5", "J", flux, n, m, t, is_ref=False),
                max_l1=err,
                **{f"q{i}_l1": value for i, value in enumerate(errors, 1)},
            )
            for target in TARGETS:
                if err <= target:
                    chosen.setdefault((flux, target), key)
        n *= 2

    batches = []
    timings = benchmark(jobs, batches)
    save(output, "b5_batches", batches)
    raw = []
    for key, row in candidates.items():
        samples = timings[key]
        stats = summarize_timings(samples)
        row.update(
            median_seconds=stats["median"],
            q25_seconds=stats["q25"],
            q75_seconds=stats["q75"],
            iqr_seconds=stats["iqr"],
        )
        for i, seconds in enumerate(samples, 1):
            raw.append(dict(case_id="B5", flux=row["flux"], N=row["N"], M=row["M"], trial=i, seconds=seconds))

    selected = [dict(target=target, **candidates[chosen[(flux, target)]]) for target in TARGETS for flux in FLUXES]
    comparison = []
    for target in TARGETS:
        god, glf = [candidates[chosen[(flux, target)]] for flux in FLUXES]
        difference = glf["median_seconds"] - god["median_seconds"]
        spread = max(god["iqr_seconds"], glf["iqr_seconds"])
        comparison.append(
            dict(
                case_id="B5",
                target=target,
                Godunov_N=god["N"],
                GLF_N=glf["N"],
                GLF_over_Godunov_time=glf["median_seconds"] / god["median_seconds"],
                GLF_minus_Godunov_seconds=difference,
                larger_iqr_seconds=spread,
                difference_over_larger_iqr=difference / spread if spread > 0 else None,
            )
        )
    save(output, "b5_candidates", list(candidates.values()))
    save(output, "b5_raw", raw)
    save(output, "b5_selected", selected)
    save(output, "b5_comparison", comparison)


def run(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    b1(output)
    audit = Audit(output)
    b2(output, audit)
    b3_b4(output, audit)
    audit.write()
    if not all(row["passed"] for row in audit.summaries):
        raise AssertionError("B4 diagnostics exceeded tolerance; see b4_audit_summary.csv")
    b5(output)
