"""Run and verify supplemental H5, B6, and Thomas/LAPACK linear-solver studies."""
import csv
from pathlib import Path

import numpy as np

import heat_threshold
import linear_study
import riemann_suite
from verification import read


def run(data: Path):
    linear_study.run(data)
    heat_threshold.run(data)
    riemann_suite.run(data)


def check(output: Path):
    data = output / "data"
    checks = []

    def limit(label, value, maximum, file):
        checks.append(
            dict(check=label, observed=value, maximum=maximum, passed=bool(np.isfinite(value) and 0 <= value <= maximum), source=file + ".csv")
        )

    manufactured = read(data, "linear_manufactured")
    trajectories = read(data, "linear_trajectories")
    limit("Thomas manufactured matrix / RHS cover", abs(len(manufactured) - 48), 0, "linear_manufactured")
    limit("All matrix sizes and sources", len({(r["N"], r["c"], r["profile"]) for r in manufactured}) != 48, 0, "linear_manufactured")
    limit("Thomas normalized backward error", max(float(r["backward_error"]) for r in manufactured), 1e-12, "linear_manufactured")
    limit("Thomas recovery of known solutions", max(float(r["forward_linf"]) for r in manufactured), 1e-10, "linear_manufactured")
    limit("Implicit trajectory sample count", abs(len(trajectories) - 72), 0, "linear_trajectories")
    for field in ("backend_linf", "thomas_modal_linf", "lapack_modal_linf"):
        limit(field, max(float(r[field]) for r in trajectories), 1e-11, "linear_trajectories")
    for r in read(data, "heat_threshold"):
        limit(f"H5 N={r['N']} threshold vs eigenspectrum", abs(float(r["r_modal_measured"]) - float(r["r_spectral_matrix"])), 5e-12, "heat_threshold")
        limit(f"H5 N={r['N']} positivity", abs(float(r["r_positivity_measured"]) - 0.5), 5e-12, "heat_threshold")
    probes = read(data, "heat_threshold_probes")
    limit("H5 probes missing or rejected", abs(35 - sum(r["passed"] == "True" for r in probes)), 0, "heat_threshold_probes")
    suite = read(data, "riemann_suite")
    limit("B6 7 states x 2 methods x 3 meshes", abs(len(suite) - 42), 0, "riemann_suite")
    for key in ("max_mass_residual", "max_tv_increase", "max_extrema_excess"):
        limit("B6 " + key, max(float(r[key]) for r in suite), 1e-11, "riemann_suite")
    for r in suite:
        if int(r["N"]) == 256:
            limit(f"B6 {r['case_id']} {r['flux']} fitted speed", abs(float(r["feature_speed_fit"]) - float(r["feature_speed_exact"])), 0.055, "riemann_suite")
    positive, negative = read(data, "entropy_counterexample")
    for row, sign in [(positive, 1), (negative, -1)]:
        limit(row["case_id"] + " RH defect", abs(float(row["rh_defect"])), 1e-13, "entropy_counterexample")
        limit(row["case_id"] + " quadratic entropy defect vs theory", abs(float(row["quadratic_entropy_production"]) - sign * 2 / 3), 1e-13, "entropy_counterexample")
    with (output / "supplement_acceptance.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=checks[0].keys())
        writer.writeheader()
        writer.writerows(checks)
    if not all(row["passed"] for row in checks):
        raise ValueError("Supplemental numerical checks failed; inspect supplement_acceptance.csv.")


def make_figure(data: Path, figures: Path):
    import matplotlib.pyplot as plt
    from figures import save

    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), layout="constrained")
    t = read(data, "heat_threshold")
    mesh = [int(r["N"]) for r in t]
    positions = range(len(mesh))
    axes[0].plot(positions, [float(r["r_modal_measured"]) for r in t], "o-", color="#006d70", label="Spectral stability")
    axes[0].plot(positions, [float(r["r_positivity_measured"]) for r in t], "s--", color="#aa562c", label="Positivity")
    axes[0].set(xlabel="Number of intervals", ylabel="Measured critical r", title="One-step thresholds on a finite grid")
    axes[0].set_xticks(list(positions), labels=[str(i) for i in mesh])
    axes[0].legend(frameon=False)
    for label, color in (("Godunov", "#006d70"), ("GLF", "#aa562c")):
        for case, style in (("shock_left", "--"), ("shock_right", "-")):
            rows = read(data, "riemann_positions", flux=label, N=256, case_id=case)
            axes[1].plot(
                [float(r["t"]) for r in rows],
                [float(r["x_numerical"]) for r in rows],
                marker="o" if label == "Godunov" else "x",
                color=color,
                linestyle=style,
                fillstyle="none",
                label=f"{label}, {case.split('_')[1]}",
            )
    axes[1].set(xlabel="Time", ylabel="Measured shock position", title="Mirrored shocks from unaligned jumps")
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    for ax in axes:
        ax.grid(alpha=0.18)
    save(fig, figures, "H5_B6_validation.png")
