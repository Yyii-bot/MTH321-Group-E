"""H1-H4 numerical experiments for the 1D homogeneous-Dirichlet heat equation."""
import csv
from pathlib import Path

import numpy as np

from config_loader import CONFIG
from diagnostics import heat_norms, modal_projection, modal_step_ratio, observed_order
from heat import SCHEMES, run_heat
from references import exact_heat, mode_gain, sine_mode
from timing import benchmark, summarize_timings


SETTINGS = CONFIG["heat"]
FINAL_TIME = SETTINGS["T"]


def save_table(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def metadata(case_id: str, result) -> dict:
    return dict(
        case_id=case_id,
        **result.config,
        status=result.status,
        last_valid_step=result.last_valid_step,
        stop_step=result.stop_step,
    )


def experiment_h1(output: Path) -> None:
    """H1: Smooth sin(pi*x) baseline run at N=32, T=1/16, M=256 (r=0.25)."""
    errors, profiles = [], []
    N, M = SETTINGS["H1"]["N"], SETTINGS["H1"]["M"]
    for scheme in SCHEMES:
        result = run_heat(scheme, N, M, sine_mode(N, 1), T=FINAL_TIME, save_steps=(0, M // 2))
        for step, u in result.snapshots.items():
            t = step * result.config["dt"]
            exact = exact_heat(N, t)
            l2, linf = heat_norms(u, exact)
            row = dict(**metadata("H1", result), step=step, time=t)
            errors.append(dict(**row, l2=l2, linf=linf))
            for j, (num, ref) in enumerate(zip(np.pad(u, 1), np.pad(exact, 1))):
                profiles.append(dict(**row, x=j / N, numerical=float(num), exact=float(ref)))
    save_table(output / "heat_h1.csv", errors)
    save_table(output / "heat_h1_profiles.csv", profiles)


def experiment_h2(output: Path) -> None:
    """H2a (separated temporal refinement) & H2b (separated spatial refinement with <=5% contamination guard)."""
    rows = []

    # --- H2a: Fixed N=16, refine M ---
    N_time = SETTINGS["H2a"]["N"]
    for scheme in SCHEMES:
        previous = {}
        for M in SETTINGS["H2a"]["M"]:
            result = run_heat(scheme, N_time, M, sine_mode(N_time, 1), T=FINAL_TIME)
            u = result.snapshots[M]
            continuous = exact_heat(N_time, FINAL_TIME)
            semidiscrete = exact_heat(N_time, FINAL_TIME, semidiscrete=True)
            components = zip(
                ("L2h", "Linf"),
                heat_norms(u, continuous),
                heat_norms(semidiscrete, continuous),
                heat_norms(u, semidiscrete),
            )
            for name, total, space, time_err in components:
                scale = result.config["dt"]
                order = (
                    observed_order(previous[name][0], scale, previous[name][1], time_err)
                    if name in previous
                    else None
                )
                rows.append(
                    dict(
                        **metadata("H2a", result),
                        norm=name,
                        total_error=total,
                        space_error=space,
                        time_error=time_err,
                        time_space_ratio=time_err / space,
                        m_doublings=0,
                        order=order,
                    )
                )
                previous[name] = (scale, time_err)

    # --- H2b: Refine N with fixed base M=32768; diagnose and double M if E_time/E_space > 5% ---
    max_ratio = SETTINGS["H2b"].get("max_time_space_ratio", 0.05)
    base_M = SETTINGS["H2b"]["M"]
    for scheme in SCHEMES:
        previous = {}
        for N in SETTINGS["H2b"]["N"]:
            M = base_M
            doublings = 0
            while True:
                result = run_heat(scheme, N, M, sine_mode(N, 1), T=FINAL_TIME)
                u = result.snapshots[M]
                continuous = exact_heat(N, FINAL_TIME)
                semidiscrete = exact_heat(N, FINAL_TIME, semidiscrete=True)
                l2_tot, linf_tot = heat_norms(u, continuous)
                l2_sp, linf_sp = heat_norms(semidiscrete, continuous)
                l2_tm, linf_tm = heat_norms(u, semidiscrete)
                worst_ratio = max(l2_tm / l2_sp, linf_tm / linf_sp)
                if worst_ratio <= max_ratio:
                    break
                if M >= 1048576:
                    raise ArithmeticError(
                        f"H2b temporal contamination {worst_ratio:.4f} > {max_ratio} at N={N}, M={M}"
                    )
                M *= 2
                doublings += 1

            components = (
                ("L2h", l2_tot, l2_sp, l2_tm),
                ("Linf", linf_tot, linf_sp, linf_tm),
            )
            for name, total, space, time_err in components:
                scale = result.config["h"]
                order = (
                    observed_order(previous[name][0], scale, previous[name][1], total)
                    if name in previous
                    else None
                )
                rows.append(
                    dict(
                        **metadata("H2b", result),
                        norm=name,
                        total_error=total,
                        space_error=space,
                        time_error=time_err,
                        time_space_ratio=time_err / space,
                        m_doublings=doublings,
                        order=order,
                    )
                )
                previous[name] = (scale, total)

    save_table(output / "heat_h2.csv", rows)


def experiment_h3(output: Path) -> None:
    """H3a (modal stability & CN alternating decay with roundoff ratio cutoff) & H3b (discrete pulse positivity)."""
    traces, impulses = [], []
    cfg = SETTINGS["H3a"]
    N, M = cfg["N"], cfg["M"]
    ratio_floor = cfg.get("roundoff_ratio_floor", 1e-12)
    cap = cfg.get("cap", 1e6)

    for scheme in SCHEMES:
        for m in cfg["modes"]:
            phi = sine_mode(N, m)
            for r in cfg["r"]:
                result = run_heat(scheme, N, M, phi, r=r, save_steps=range(M + 1), stress=True, cap=cap)
                q = 4.0 * r * np.sin(m * np.pi / (2.0 * N)) ** 2
                prev_amp = None
                for j in sorted(result.snapshots):
                    u = result.snapshots[j]
                    amplitude = modal_projection(u, phi)
                    adj_ratio, ratio_status = modal_step_ratio(prev_amp, amplitude, floor=ratio_floor)
                    traces.append(
                        dict(
                            **metadata("H3a", result),
                            mode=m,
                            step=j,
                            time=j * result.config["dt"],
                            amplitude=amplitude,
                            abs_amplitude=abs(amplitude),
                            adjacent_ratio=adj_ratio,
                            ratio_status=ratio_status,
                            semidiscrete_amplitude=float(np.exp(-j * q)),
                            theoretical_g=mode_gain(scheme, q),
                            l2=float(np.linalg.norm(u) / np.sqrt(N)),
                            min_u=min(0.0, float(u.min())),
                            max_u=max(0.0, float(u.max())),
                        )
                    )
                    prev_amp = amplitude
    save_table(output / "heat_h3a.csv", traces)

    # --- H3b: Discrete unit impulse positivity test ---
    N_p = SETTINGS["H3b"]["N"]
    rcrit = 0.5 / np.cos(np.pi / (2.0 * N_p)) ** 2
    impulse = np.zeros(N_p - 1, dtype=np.float64)
    impulse[N_p // 2 - 1] = 1.0
    phi = sine_mode(N_p, N_p - 1)
    for scheme in SCHEMES:
        r_values = SETTINGS["H3b"]["cn_r"] if scheme == "CN" else (0.5, 0.5 * (0.5 + rcrit))
        for r in r_values:
            result = run_heat(scheme, N_p, 1, impulse, r=r, stress=True)
            u = result.snapshots[1]
            mode_result = run_heat(scheme, N_p, 1, phi, r=r, stress=True)
            measured = modal_projection(mode_result.snapshots[1], phi)
            negative = np.flatnonzero(u < 0.0) + 1
            impulses.append(
                dict(
                    **metadata("H3b", result),
                    min_u=min(0.0, float(u.min())),
                    max_u=max(0.0, float(u.max())),
                    negative_nodes=" ".join(map(str, negative)),
                    center=float(u[N_p // 2 - 1]),
                    produces_negative=bool(len(negative)),
                    mode_flips=bool(measured < 0.0),
                    mode_grows=bool(abs(measured) > 1.0),
                    measured_high_mode_g=measured,
                )
            )
    save_table(output / "heat_h3b.csv", impulses)


def experiment_h4(output: Path) -> None:
    """H4: Matched-accuracy fair timing comparison across FTCS, BE, CN."""
    N = SETTINGS["H4"]["N"]
    target = SETTINGS["H4"]["target"]
    comp_target = SETTINGS["H4"].get("component_target", 0.5 * target)
    modes = ((1, 1.0), (2, 0.4))

    def build_initial():
        x_int = np.arange(1, N, dtype=np.float64) / N
        return np.sin(np.pi * x_int) + 0.4 * np.sin(2.0 * np.pi * x_int)

    def solve(scheme: str, M: int):
        # Timed scope: initialization, single implicit factorization & reuse, time-marching, snapshots.
        # Reference evaluation, error norms, plotting, and file I/O stay strictly outside `solve`.
        return run_heat(scheme, N, M, build_initial(), T=FINAL_TIME, save_steps=(M // 4, M // 2))

    rows, attempts, samples, timing_jobs = [], [], [], {}
    for scheme in SCHEMES:
        M = SETTINGS["H4"]["initial_M"][scheme]
        while True:
            result = solve(scheme, M)
            measurements = []
            for step, u in result.snapshots.items():
                t = result.config["dt"] * step
                exact = exact_heat(N, t, modes=modes)
                semi = exact_heat(N, t, modes=modes, semidiscrete=True)
                scale = float(np.linalg.norm(exact))
                measurements.append(
                    [
                        float(np.linalg.norm(u - exact) / scale),
                        float(np.linalg.norm(semi - exact) / scale),
                        float(np.linalg.norm(u - semi) / scale),
                    ]
                )
            err, space, time_err = (float(v) for v in np.max(measurements, axis=0))
            passed = err <= target and max(space, time_err) <= comp_target
            row = dict(
                **metadata("H4", result),
                max_relative_error=err,
                max_space_error=space,
                max_time_error=time_err,
                target=target,
                component_target=comp_target,
                passed=passed,
            )
            attempts.append(row.copy())
            if passed:
                rows.append(row)
                timing_jobs[scheme] = lambda s=scheme, m_val=M: solve(s, m_val)
                break
            if space > comp_target or M >= 1048576:
                raise ArithmeticError(f"Unattainable H4 target for {scheme}, values {measurements}")
            M *= 2

    batches = []
    measured = benchmark(timing_jobs, batches)
    save_table(output / "heat_h4_batches.csv", batches)
    for row in rows:
        values = measured[row["scheme"]]
        stats = summarize_timings(values)
        for index, seconds in enumerate(values, 1):
            samples.append(dict(**row, repeat=index, seconds=seconds))
        row.update(
            median_s=stats["median"],
            q25_s=stats["q25"],
            q75_s=stats["q75"],
            iqr_s=stats["iqr"],
        )
    save_table(output / "heat_h4.csv", rows)
    save_table(output / "heat_h4_attempts.csv", attempts)
    save_table(output / "heat_h4_samples.csv", samples)


def run(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    experiment_h1(output)
    experiment_h2(output)
    experiment_h3(output)
    experiment_h4(output)
