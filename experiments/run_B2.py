"""Experiment B2 — smooth S-case baseline and separated space/time refinement.

PURPOSE
    Smooth benchmark u0 = 1 + 0.2 sin(2 pi x), T = 1/4 (< breaking time
    1/(0.4 pi) ~ 0.796). Verify first-order time and space accuracy of both
    fluxes with the two error types separated.

CONFIG (pre-registered in configs/burgers_verification.json, key "B2")
    Baseline: N = 64, M = 64, both fluxes, kept as the reproduction case.
    Time:  N = 64 fixed, M in {64,...,1024}.
    Space: N in {64,128,256,512}, forward Euler with M = 8N.

REFERENCE OBJECTS
    Time: RK4 on the SAME semidiscrete flux operator at M = 16N = 1024
          (is_ref=True everywhere; never mixed with the FE solvers).
          Self-check: ||RK4(8N) - RK4(16N)||_1 must be < 1% of the smallest
          reported time error, otherwise the reference is refined further.
    Space: exact characteristic cell averages (src/burgers_references.py);
          the split uses the fine RK4 reference as the semidiscrete object.

METRICS / ACCEPTANCE
    L1 = h sum |U_j - u_bar_j|; observed order p = log2(E_c/E_f);
    space series: E_time/E_space <= 5%, fine-end p in [0.85, 1.15].

OUTPUTS
    results/B2_baseline.csv, B2_time.csv, B2_space.csv
    results/figures/B2_profiles.png, B2_time_order.png, B2_space_order.png

RUN:  python experiments/run_B2.py   (or: python run_all.py b2)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from _common import FIGS, RESULTS, adjacent_orders, ensure_dirs, meta, setup_plot
from src.burgers import grid_edges, run_burgers
from src.burgers_diagnostics import l1_error, total_variation
from src.burgers_references import exact_cell_means

FLUXES = ["Godunov", "GLF"]


def _ref_pair(case, N, fluxname):
    """RK4 semidiscrete references at 8N and 16N steps, with consistency gap."""
    edges = grid_edges(case, N)
    h = (edges[-1] - edges[0]) / N
    r8 = run_burgers(case, N, 8 * N, 0.25, f"RK4-{fluxname}", snapshot_steps=(8 * N,))
    r16 = run_burgers(case, N, 16 * N, 0.25, f"RK4-{fluxname}", snapshot_steps=(16 * N,))
    gap = l1_error(r8["snapshots"][8 * N], r16["snapshots"][16 * N], h)
    return r16["snapshots"][16 * N], gap


def run():
    ensure_dirs()
    case, T = "S", 0.25

    # ---- baseline N = M = 64 -------------------------------------------------
    rows = []
    for fl in FLUXES:
        res = run_burgers(case, 64, 64, T, fl, snapshot_steps=(64,), audit=True)
        edges = grid_edges(case, 64)
        U = res["snapshots"][64]
        exact = exact_cell_means(case, edges, T)
        mass0 = 1.0
        rows.append(meta("B2-baseline", case=case, flux=fl, N=64, M=64,
                         h=res["h"], dt=res["dt"], A=res["A"],
                         lambda_A=res["lambda_A"], is_ref=False,
                         L1=l1_error(U, exact, res["h"]),
                         mass_drift=float(res["history"][-1]["mass"] - mass0),
                         TV=total_variation(U, case)))
    pd.DataFrame(rows).to_csv(RESULTS / "B2_baseline.csv", index=False)

    # ---- time refinement (N = 64) --------------------------------------------
    N = 64
    edges = grid_edges(case, N)
    h = 1.0 / N
    exact = exact_cell_means(case, edges, T)
    rows = []
    for fl in FLUXES:
        ref, gap = _ref_pair(case, N, fl)
        times = []
        for M in [64, 128, 256, 512, 1024]:
            res = run_burgers(case, N, M, T, fl, snapshot_steps=(M,))
            U = res["snapshots"][M]
            e_t = l1_error(U, ref, h)
            times.append(e_t)
            rows.append(meta("B2-time", case=case, flux=fl, N=N, M=M, h=h,
                             dt=res["dt"], lambda_A=res["lambda_A"],
                             ref_scheme=f"RK4-{fl}", ref_M=16 * N,
                             ref_gap_8N_16N=gap, is_ref=False,
                             E_time=e_t,
                             E_total=l1_error(U, exact, h),
                             E_space=l1_error(ref, exact, h)))
        ok = gap < 0.01 * min(times)
        for r in rows[-5:]:
            r["ref_check_passed"] = ok
    df = pd.DataFrame(rows)
    for fl in FLUXES:
        m = df.flux == fl
        df.loc[m, "p_time"] = adjacent_orders(list(df.loc[m, "dt"]),
                                              list(df.loc[m, "E_time"]))
    df.to_csv(RESULTS / "B2_time.csv", index=False)

    # ---- space refinement (M = 8N) -------------------------------------------
    rows = []
    for fl in FLUXES:
        for N in [64, 128, 256, 512]:
            edges = grid_edges(case, N)
            h = (edges[-1] - edges[0]) / N
            exact = exact_cell_means(case, edges, T)
            ref, gap = _ref_pair(case, N, fl)
            res = run_burgers(case, N, 8 * N, T, fl, snapshot_steps=(8 * N,))
            U = res["snapshots"][8 * N]
            e_t = l1_error(U, ref, h)
            e_s = l1_error(ref, exact, h)
            rows.append(meta("B2-space", case=case, flux=fl, N=N, M=8 * N,
                             h=h, dt=res["dt"], lambda_A=res["lambda_A"],
                             ref_scheme=f"RK4-{fl}", ref_M=16 * N,
                             ref_gap_8N_16N=gap, is_ref=False,
                             E_total=l1_error(U, exact, h),
                             E_space=e_s, E_time=e_t,
                             ratio_time_over_space=e_t / e_s,
                             ratio_ok=e_t / e_s <= 0.05,
                             ref_check_passed=gap < 0.01 * e_t))
    dfs = pd.DataFrame(rows)
    for fl in FLUXES:
        m = dfs.flux == fl
        dfs.loc[m, "p_space"] = adjacent_orders(list(dfs.loc[m, "h"]),
                                                list(dfs.loc[m, "E_total"]))
    dfs.to_csv(RESULTS / "B2_space.csv", index=False)

    # ---- figures ---------------------------------------------------------------
    plt = setup_plot()
    edges = grid_edges(case, 64)
    c = 0.5 * (edges[:-1] + edges[1:])
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(c, exact_cell_means(case, edges, T), "k-", lw=2, label="exact")
    for fl, mk in zip(FLUXES, ["o", "s"]):
        res = run_burgers(case, 64, 64, T, fl, snapshot_steps=(64,))
        ax.plot(c, res["snapshots"][64], mk, ms=3.5, mfc="none", label=fl)
    ax.set_title("B2 smooth S-case profiles at T = 1/4 (N = 64, M = 64)")
    ax.set_xlabel("x"); ax.set_ylabel("cell mean"); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "B2_profiles.png", bbox_inches="tight")
    plt.close(fig)

    for df_, col, xcol, fname, title in (
            (df, "E_time", "dt", "B2_time_order.png",
             "B2 time refinement (N = 64 fixed, RK4 reference)"),
            (dfs, "E_total", "h", "B2_space_order.png",
             "B2 space refinement (M = 8N, exact cell means)")):
        fig, ax = plt.subplots(figsize=(6.3, 4.6))
        for fl, mk in zip(FLUXES, ["o", "s"]):
            d = df_[df_.flux == fl]
            ax.loglog(d[xcol], d[col], mk + "-", mfc="none", label=fl)
        d0 = df_[df_.flux == "Godunov"]
        ax.loglog(d0[xcol], d0[col].iloc[0] * d0[xcol] / d0[xcol].iloc[0],
                  "k:", lw=1, label="O(1)")
        ax.set_xlabel(xcol); ax.set_ylabel(col); ax.set_title(title)
        ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(FIGS / fname, bbox_inches="tight")
        plt.close(fig)
    print("B2 done")
    print(dfs[["flux", "N", "E_total", "E_space", "E_time",
               "ratio_time_over_space", "p_space"]].to_string(index=False))


if __name__ == "__main__":
    run()
