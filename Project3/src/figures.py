"""Render publication-quality figures exclusively from saved CSV experiment tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np


COLORS = {
    "FTCS": "#007973",
    "BE": "#b55a22",
    "CN": "#5346a1",
    "Godunov": "#007973",
    "GLF": "#a54b26",
    "nonconservative": "#767676",
}
HEAT = ("FTCS", "BE", "CN")
FLUX = ("Godunov", "GLF")


def rows(folder: Path, filename: str) -> list[dict]:
    with (folder / filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def subset(table: list[dict], **wanted) -> list[dict]:
    return [row for row in table if all(str(row[key]).lower() == str(value).lower() for key, value in wanted.items())]


def col(table: list[dict], name: str) -> np.ndarray:
    return np.asarray([float(row[name]) for row in table])


def line(ax, table, x, y, label, dots=False, **kwargs):
    ax.plot(
        col(table, x),
        col(table, y),
        label=label,
        color=COLORS.get(label, "#202b33"),
        marker="o" if dots else None,
        markersize=4,
        **kwargs,
    )


def axes_labels(ax, x, y, title):
    ax.set(xlabel=x, ylabel=y, title=title)
    ax.grid(alpha=0.22)


def save(fig, folder: Path, name: str):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() != "log":
                continue
            lo, hi = axis.get_view_interval()
            if lo > 0 and hi / lo < 160:
                axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=6))
                axis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
            axis.set_minor_formatter(NullFormatter())
    fig.savefig(folder / name, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def heat_figures(data: Path, out: Path):
    profile = rows(data, "heat_h1_profiles.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained", sharey=True)
    for ax, t in zip(axes, sorted(set(col(profile, "time")))):
        table = [r for r in profile if float(r["time"]) == t]
        for method in HEAT:
            line(ax, subset(table, scheme=method), "x", "numerical", method)
        line(ax, subset(table, scheme="CN"), "x", "exact", "Exact", linestyle="--", lw=1)
        axes_labels(ax, "Position x", "Temperature u", f"t = {t:g}")
    axes[0].legend()
    save(fig, out, "H1_profiles.png")

    table = subset(rows(data, "heat_h2.csv"), norm="L2h")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), layout="constrained")
    for ax, case, x, y, title in zip(
        axes,
        ["H2a", "H2b"],
        ["dt", "h"],
        ["time_error", "total_error"],
        ["H2a: Time refinement (fixed N=16)", "H2b: Space refinement (E_time/E_space <= 5%)"],
    ):
        for method in HEAT:
            group = subset(table, case_id=case, scheme=method)
            line(ax, group, x, y, method, dots=True)
        if case == "H2a":
            cn_group = subset(table, case_id="H2a", scheme="CN")
            space_floor = float(cn_group[0]["space_error"])
            ax.axhline(space_floor, ls=":", color="#404b51", lw=1.1, label="Spatial floor (N=16)")
            dt_vals = col(cn_group, "dt")
            ax.plot(dt_vals, col(cn_group, "time_error")[0] * (dt_vals / dt_vals[0]) ** 2, ls="--", color="#999999", lw=0.9, label="Slope 2")
        else:
            cn_group = subset(table, case_id="H2b", scheme="CN")
            h_vals = col(cn_group, "h")
            ax.plot(h_vals, col(cn_group, "total_error")[0] * (h_vals / h_vals[0]) ** 2, ls="--", color="#999999", lw=0.9, label="Slope 2")
        ax.set(xscale="log", yscale="log")
        axes_labels(ax, "Time step dt" if x == "dt" else "Grid spacing h", "Discrete L2_h error", title)
        ax.legend(fontsize=8)
    save(fig, out, "H2_convergence.png")

    table = rows(data, "heat_h3a.csv")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), layout="constrained")
    for axs, (r, mode) in zip(axes.T, [(0.51, 1), (0.51, 63), (5, 63)]):
        group = [a for a in table if abs(float(a["r"]) - r) < 1e-12 and int(a["mode"]) == mode]
        for method in HEAT:
            g = subset(group, scheme=method)
            line(axs[0], g, "step", "amplitude", method)
            axs[1].plot(col(g, "step"), np.maximum(col(g, "abs_amplitude"), 1e-16), color=COLORS[method], label=method)
        g = subset(group, scheme="CN")
        axs[1].plot(col(g, "step"), np.maximum(col(g, "semidiscrete_amplitude"), 1e-16), ls="--", color="#242d32", lw=1, label="Semidiscrete")
        if r == 5:
            axs[0].set(yscale="symlog", ylim=(-2e7, 2e7))
        axs[1].set(yscale="log")
        axes_labels(axs[0], "Step n", "Signed coefficient a_n", f"r = {r:g}, mode {mode}")
        axes_labels(axs[1], "Step n", "Absolute |a_n|", "Display floor = 1e-16")
    axes[1, 0].legend(fontsize=8)
    save(fig, out, "H3_modes.png")

    table = rows(data, "heat_h3b.csv")
    fig, ax = plt.subplots(figsize=(8.2, 3.7), layout="constrained")
    labels = [r["scheme"] + "\nr=" + f'{float(r["r"]):.6g}' for r in table]
    ax.bar(labels, col(table, "min_u"), color=[COLORS[r["scheme"]] for r in table])
    for i, val in enumerate(col(table, "min_u")):
        ax.annotate(f"{val:.4g}", (i, val), xytext=(0, 5 if val >= 0 else -12), textcoords="offset points", ha="center", fontsize=8)
    ax.set_ylim(min(col(table, "min_u")) * 1.18, 0.07)
    axes_labels(ax, "One-step experiment", "Minimum temperature", "Positivity of a discrete heat pulse")
    save(fig, out, "H3_pulse.png")

    table = rows(data, "heat_h4.csv")
    fig, ax = plt.subplots(figsize=(7.2, 3.5), layout="constrained")
    med_ms = 1000 * col(table, "median_s")
    iqr_ms = 1000 * col(table, "iqr_s")
    ax.bar([r["scheme"] for r in table], med_ms, yerr=0.5 * iqr_ms, capsize=4, color=[COLORS[r["scheme"]] for r in table])
    for i, r in enumerate(table):
        ax.annotate(f'M = {r["M"]}', (i, med_ms[i]), xytext=(0, 6), textcoords="offset points", ha="center")
    ax.margins(y=0.18)
    axes_labels(ax, "Method", "Median solve time (ms)", "H4: Heat cost at relative L2_h error <= 5e-4")
    save(fig, out, "H4_cost.png")


def burgers_figures(data: Path, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7), layout="constrained")
    table = rows(data, "b2_profiles.csv")
    for method in FLUX:
        line(axes[0], subset(table, flux=method), "x", "numerical", method)
    line(axes[0], subset(table, flux="GLF"), "x", "exact", "Exact", linestyle="--")
    axes_labels(axes[0], "Cell center x", "Cell average", "Smooth periodic wave, t = 0.25")
    for ax, fn, x, y, title in [
        (axes[1], "b2_temporal.csv", "dt", "err_time", "Temporal error (vs RK4 ref)"),
        (axes[2], "b2_spatial.csv", "h", "err_space", "Spatial error (controlled time)"),
    ]:
        table = rows(data, fn)
        for method in FLUX:
            line(ax, subset(table, flux=method), x, y, method, dots=True)
        axes_labels(ax, "Time step dt" if x == "dt" else "Grid spacing h", "L1 error", title)
        ax.set(xscale="log", yscale="log")
    axes[0].legend()
    save(fig, out, "B2_smooth.png")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), layout="constrained")
    prof = rows(data, "b3_profiles.csv")
    for method in FLUX + ("nonconservative",):
        g = subset(prof, flux=method, N=256)
        if g:
            line(axes[0], g, "x", "numerical", method)
    g = subset(prof, flux="Godunov", N=256)
    line(axes[0], g, "x", "exact", "Exact mean", linestyle="--")
    axes[0].set_xlim(-0.08, 0.36)
    axes_labels(axes[0], "Cell center x", "Cell average", "Shock and negative control, t = 0.4")
    axes[0].legend(fontsize=8)
    table = rows(data, "b3_shocks.csv")
    g = subset(table, flux="Godunov", N=256)
    line(axes[1], g, "t", "x_exact", "s = 0.5", linestyle="--")
    for method in FLUX:
        line(axes[1], subset(table, flux=method, N=256), "t", "x_shock", method, dots=True)
    axes_labels(axes[1], "Time t", "Interpolated shock location", "Travel of the shock, N = 256")
    table = rows(data, "b3_convergence.csv")
    for method in FLUX:
        line(axes[2], subset(table, flux=method), "h", "max_l1", method, dots=True)
    axes[2].set(xscale="log", yscale="log")
    axes_labels(axes[2], "Grid spacing h", "Maximum L1 over four times", "Shock error under refinement")
    save(fig, out, "B3_shock.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    table = rows(data, "b4_profiles.csv")
    for method in FLUX:
        line(axes[0], subset(table, flux=method, N=256), "x", "numerical", method)
    line(axes[0], subset(table, flux="Godunov", N=256), "x", "exact", "Exact mean", linestyle="--")
    axes_labels(axes[0], "Cell center x", "Cell average", "Transonic rarefaction, t = 0.4")
    table = rows(data, "b4_convergence.csv")
    for method in FLUX:
        line(axes[1], subset(table, flux=method), "h", "max_l1", method, dots=True)
    axes[1].set(xscale="log", yscale="log")
    axes_labels(axes[1], "Grid spacing h", "Maximum L1 over four times", "Rarefaction error under refinement")
    axes[0].legend()
    save(fig, out, "B4_rarefaction.png")

    table = rows(data, "b5_candidates.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained", sharey=True)
    for ax, target in zip(axes, [0.012, 0.006, 0.003]):
        for method in FLUX:
            g = subset(table, flux=method)
            e = col(g, "max_l1")
            ms = 1000 * col(g, "median_seconds")
            ax.plot(ms, e, color=COLORS[method], lw=0.8, label=method)
            for selected, marker in [(e <= target, "o"), (e > target, "x")]:
                ax.scatter(ms[selected], e[selected], marker=marker, color=COLORS[method])
        ax.axhline(target, ls="--", color="#404b51", lw=1)
        ax.set(xscale="log", yscale="log")
        axes_labels(ax, "Median solve time (ms)", "Maximum L1 error", f"Target = {target:g}")
    axes[0].legend()
    fig.suptitle("B5: Shock cost at matched accuracy   |   circle: pass    x: above target", fontsize=12)
    save(fig, out, "B5_cost.png")


def make_figures(data: Path, out: Path):
    out.mkdir(exist_ok=True)
    plt.rcParams.update(
        {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "legend.frameon": False}
    )
    if (data / "heat_h1.csv").exists():
        heat_figures(data, out)
    if (data / "b2_profiles.csv").exists():
        burgers_figures(data, out)
