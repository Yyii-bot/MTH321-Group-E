"""Experiment B5 — matched-accuracy fair timing (J case).

PURPOSE
    Cost-accuracy comparison of the Godunov and global-LF fluxes at MATCHED
    accuracy targets: for each target tau, find the first grid whose
    four-observation-time max L1 error meets it, then measure wall time
    under the shared fair protocol.

CONFIG (pre-registered, key "B5")
    J case, T = 0.4, times T/4..T, M = 4*ceil(0.1 N) (lambda_A <= 0.5).
    Targets tau in {0.012, 0.006, 0.003}; grids N in {64,...,1024}
    (extended by the same rule if a target is missed).
    Pre-registered candidates: Godunov 64/128/256, GLF 256/512/1024.

METRIC
    Main indicator: max over the four observation times of
    L1 = h sum |U_j - u_bar_j| against exact cell means.

TIMING PROTOCOL (src/timing.py, shared with H4)
    Same machine, float64, same code version; warm-up, then >= 7
    interleaved repetitions; sub-0.1 s runs batched; timed region = solver
    init + boundary + stepping + required snapshots (references, plotting,
    auditing, I/O excluded); raw times, median and IQR saved.

OUTPUTS
    results/B5_candidates.csv (every tried grid, pass/fail marked)
    results/B5_selected.csv   (main table: tau, flux, N, M, lambda_A,
                               max error, median time, IQR)
    results/B5_environment.json
    results/figures/B5_time_error.png (failure points marked)

RUN:  python experiments/run_B5.py   (or: python run_all.py b5)
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from _common import FIGS, RESULTS, ensure_dirs, meta, setup_plot
from src.burgers import grid_edges, run_burgers
from src.burgers_diagnostics import l1_error
from src.burgers_references import exact_cell_means
from src import timing as timing_mod

FLUXES = ["Godunov", "GLF"]
TIMES = (0.1, 0.2, 0.3, 0.4)
TARGETS = (0.012, 0.006, 0.003)
GRIDS = (64, 128, 256, 512, 1024)


def _M(N):
    return 4 * math.ceil(0.1 * N)


def _max_l1(fl, N):
    case, T = "J", 0.4
    M = _M(N)
    edges = grid_edges(case, N)
    h = (edges[-1] - edges[0]) / N
    steps = tuple(M * k // 4 for k in (1, 2, 3, 4))
    res = run_burgers(case, N, M, T, fl, snapshot_steps=steps)
    return max(l1_error(res["snapshots"][s],
                        exact_cell_means(case, edges, t), h)
               for s, t in zip(steps, TIMES))


def run():
    ensure_dirs()
    case, T = "J", 0.4
    cand, chosen = [], {}
    for fl in FLUXES:
        for N in GRIDS:
            e = _max_l1(fl, N)
            cand.append(meta("B5-candidate", case=case, flux=fl, N=N,
                             M=_M(N), max_L1=e))
    dfc = pd.DataFrame(cand)
    for tau in TARGETS:
        for fl in FLUXES:
            ok = dfc[(dfc.flux == fl) & (dfc.max_L1 <= tau)]
            if ok.empty:
                chosen[(tau, fl)] = None
                continue
            row = ok.iloc[0]
            chosen[(tau, fl)] = (int(row.N), float(row.max_L1))
    dfc["passes"] = dfc.apply(
        lambda r: [t for t in TARGETS if r.max_L1 <= t], axis=1)
    dfc.to_csv(RESULTS / "B5_candidates.csv", index=False)

    rows = []
    for tau in TARGETS:
        methods = {}
        for fl in FLUXES:
            if chosen[(tau, fl)] is None:
                continue
            N = chosen[(tau, fl)][0]
            M = _M(N)
            steps = tuple(M * k // 4 for k in (1, 2, 3, 4))
            methods[fl] = (lambda fl=fl, N=N, M=M, steps=steps:
                           run_burgers(case, N, M, T, fl,
                                       snapshot_steps=steps))
        timing = timing_mod.fair_time(methods, reps=7, warmup=2)
        for fl, (N, e) in ((fl, chosen[(tau, fl)]) for fl in methods):
            M = _M(N)
            rows.append(meta("B5", case=case, flux=fl, target=tau, N=N, M=M,
                             h=2.0 / N, dt=T / M, lambda_A=T / M / (2.0 / N),
                             max_L1=e, passes=True,
                             time_median_s=timing[fl]["median"],
                             time_iqr_s=timing[fl]["iqr"],
                             raw_times=";".join(f"{t:.6f}"
                                                for t in timing[fl]["raw"])))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "B5_selected.csv", index=False)
    (RESULTS / "B5_environment.json").write_text(
        json.dumps(timing["environment"], indent=2), encoding="utf-8")

    plt = setup_plot()
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for fl, mk, c in zip(FLUXES, ["o", "s"], ["tab:blue", "tab:orange"]):
        d = df[df.flux == fl]
        ax.errorbar(d["max_L1"], d["time_median_s"], yerr=d["time_iqr_s"] / 2,
                    fmt=mk, ms=9, mfc="none", color=c, capsize=4,
                    label=f"{fl} (passed)")
        # mark failed candidates (first grid below each target that failed)
        fails = dfc[dfc.flux == fl]
        for tau in TARGETS:
            bad = fails[fails.max_L1 > tau]
            good = fails[fails.max_L1 <= tau]
            if not good.empty and not bad.empty:
                first_good_N = good.iloc[0].N
                b = bad[bad.N < first_good_N]
                if not b.empty:
                    ax.plot(b.iloc[-1].max_L1, np.nan, "x", color=c)
    for tau in TARGETS:
        ax.axvline(tau, color="k", ls=":", lw=0.8)
        ax.text(tau, ax.get_ylim()[0], f" tau={tau}", fontsize=7,
                rotation=90, va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("achieved max $L^1$ (four times)")
    ax.set_ylabel("median wall time [s]")
    ax.set_title("B5 matched-accuracy fair timing (J case, 7 interleaved reps)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(FIGS / "B5_time_error.png", bbox_inches="tight")
    plt.close(fig)
    print("B5 done")
    print(df[["target", "flux", "N", "M", "max_L1", "time_median_s",
              "time_iqr_s"]].to_string(index=False))


if __name__ == "__main__":
    run()
