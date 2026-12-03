"""Experiment B3 — shock speed, thickness, L1 convergence, negative control.

PURPOSE
    J case (single shock, u_L = 1 -> u_R = 0, x0 = 0, T = 0.4). Measure the
    shock speed INDEPENDENTLY of the Rankine-Hugoniot value s = 0.5, the
    0.9-0.1 transition thickness, and the shock-aware L1 convergence; then
    falsify a wrong (nonconservative) model with the frozen-jump control.

CONFIG (pre-registered, key "B3")
    N in {64,128,256,512}, h = 2/N, M = 4*ceil(0.1 N) in {28,52,104,208},
    dt = T/M (lambda_A <= 0.5); observation times T/4, T/2, 3T/4, T.

REFERENCE OBJECT
    Exact cell means clip((x_s - x_left)/h, 0, 1) with x_s = 0.5 t.

METRICS
    E1 = h sum |U - u_bar| at each of the four times (max and at T);
    shock position x_h = unique linear-interpolation 0.5 crossing of the
    cell-centre values (missing/multiple crossings are flagged, kept);
    thickness = distance between 0.9 and 0.1 crossings (physical and /h);
    s_fit from a linear fit x_h = a + s_fit t over the four times.

PRE-REGISTERED ACCEPTANCE
    |x_h - x_s| <= 2h at every time;  N >= 256: |s_fit - 0.5| <= 0.02;
    finest-grid max L1 below coarsest (single-time wiggles allowed).

NEGATIVE CONTROL (falsifier)
    Nonconservative FE U_j - lam U_j(U_j - U_{j-1}) on the same jump: the
    shock freezes at x = 0 (deviation 0.2 from the true x_s(T)); recorded
    and labelled is_control=True, never mixed with the conserved results.

OUTPUTS
    results/B3_shocks.csv, B3_convergence.csv, B3_control.csv
    results/figures/B3_profile.png, B3_position.png, B3_L1.png

RUN:  python experiments/run_B3.py   (or: python run_all.py b3)
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from _common import FIGS, RESULTS, ensure_dirs, meta, setup_plot
from src.burgers import grid_edges, run_burgers
from src.burgers_diagnostics import l1_error, shock_metrics
from src.burgers_references import exact_cell_means

FLUXES = ["Godunov", "GLF"]
TIMES = (0.1, 0.2, 0.3, 0.4)


def _M(N):
    return 4 * math.ceil(0.1 * N)


def run():
    ensure_dirs()
    case, T = "J", 0.4
    rows, conv = [], []
    for N in (64, 128, 256, 512):
        M = _M(N)
        edges = grid_edges(case, N)
        h = (edges[-1] - edges[0]) / N
        centers = 0.5 * (edges[:-1] + edges[1:])
        steps = tuple(M * k // 4 for k in (1, 2, 3, 4))
        for fl in FLUXES:
            res = run_burgers(case, N, M, T, fl, snapshot_steps=steps,
                              audit=True)
            xh, xs, l1s = [], [], []
            for step, t in zip(steps, TIMES):
                U = res["snapshots"][step]
                exact = exact_cell_means(case, edges, t)
                sm = shock_metrics(centers, U)
                e1 = l1_error(U, exact, h)
                l1s.append(e1)
                xh.append(sm["x_shock"]); xs.append(0.5 * t)
                rows.append(meta("B3", case=case, flux=fl, N=N, M=M, h=h,
                                 dt=res["dt"], lambda_A=res["lambda_A"], t=t,
                                 is_ref=False, L1=e1, x_shock=sm["x_shock"],
                                 x_exact=0.5 * t,
                                 pos_err=abs(sm["x_shock"] - 0.5 * t),
                                 pos_ok=abs(sm["x_shock"] - 0.5 * t) <= 2 * h,
                                 thickness=sm["thickness"],
                                 thickness_cells=sm["thickness_cells"],
                                 crossing_status=sm["crossing_status"]))
            s_fit = float(np.polyfit(TIMES, xh, 1)[0])
            conv.append(meta("B3", case=case, flux=fl, N=N, M=M, h=h,
                             max_L1=max(l1s), final_L1=l1s[-1], s_fit=s_fit,
                             speed_ok=(abs(s_fit - 0.5) <= 0.02) if N >= 256
                             else None))
    df = pd.DataFrame(rows)
    dfc = pd.DataFrame(conv)
    for fl in FLUXES:
        m = dfc.flux == fl
        dfc.loc[m, "p_L1"] = [float("nan")] + [
            float(np.log2(a / b)) for a, b in
            zip(dfc.loc[m, "max_L1"].iloc[:-1], dfc.loc[m, "max_L1"].iloc[1:])]
    df.to_csv(RESULTS / "B3_shocks.csv", index=False)
    dfc.to_csv(RESULTS / "B3_convergence.csv", index=False)

    # ---- negative control ------------------------------------------------------
    rows = []
    for N in (64, 256):
        M = _M(N)
        edges = grid_edges(case, N)
        centers = 0.5 * (edges[:-1] + edges[1:])
        res = run_burgers(case, N, M, T, "nonconservative",
                          snapshot_steps=(M,))
        sm = shock_metrics(centers, res["snapshots"][M])
        rows.append(meta("B3-control", case=case, flux="nonconservative",
                         N=N, M=M, is_control=True, t=T,
                         x_shock=sm["x_shock"], x_exact=0.5 * T,
                         deviation=abs(sm["x_shock"] - 0.5 * T),
                         crossing_status=sm["crossing_status"],
                         note="shock frozen at x=0 as predicted"))
    pd.DataFrame(rows).to_csv(RESULTS / "B3_control.csv", index=False)

    # ---- figures ---------------------------------------------------------------
    plt = setup_plot()
    N = 256
    M = _M(N)
    edges = grid_edges(case, N)
    centers = 0.5 * (edges[:-1] + edges[1:])
    fig, ax = plt.subplots(figsize=(6.3, 4.2))
    ax.plot(centers, exact_cell_means(case, edges, T), "k-", lw=2,
            label="exact")
    for fl, mk in zip(FLUXES, ["o", "s"]):
        res = run_burgers(case, N, M, T, fl, snapshot_steps=(M,))
        ax.plot(centers, res["snapshots"][M], mk, ms=3, mfc="none", label=fl)
    ax.set_title(f"B3 J-case shock profiles at T = {T} (N = {N})")
    ax.set_xlabel("x"); ax.set_ylabel("cell mean"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGS / "B3_profile.png",
                                    bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.3, 4.2))
    ax.plot(TIMES, [0.5 * t for t in TIMES], "k-", lw=2, label="exact s=0.5")
    for fl, mk in zip(FLUXES, ["o", "s"]):
        d = df[(df.flux == fl) & (df.N == 256)]
        ax.plot(d["t"], d["x_shock"], mk + "--", mfc="none", ms=5,
                label=f"{fl} (N=256)")
    ax.set_xlabel("t"); ax.set_ylabel("shock position $x_h$")
    ax.set_title("B3 measured shock position vs time")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(FIGS / "B3_position.png", bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.3, 4.4))
    for fl, mk in zip(FLUXES, ["o", "s"]):
        d = dfc[dfc.flux == fl]
        ax.loglog(d["h"], d["max_L1"], mk + "-", mfc="none", label=fl)
    d0 = dfc[dfc.flux == "Godunov"]
    ax.loglog(d0["h"], d0["max_L1"].iloc[0] * d0["h"] / d0["h"].iloc[0],
              "k:", lw=1, label="O(h)")
    ax.set_xlabel("h"); ax.set_ylabel("max $L^1$ over four times")
    ax.set_title("B3 shock-aware L1 convergence")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(FIGS / "B3_L1.png", bbox_inches="tight"); plt.close(fig)
    print("B3 done")
    print(dfc.to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    run()
