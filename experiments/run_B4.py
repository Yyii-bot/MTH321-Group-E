"""Experiment B4 — transonic rarefaction, mass/TV audits, discrete entropy.

PURPOSE
    R case (u_L = -1 -> u_R = 1, x0 = 0, T = 0.4): verify that both fluxes
    select the entropy-satisfying rarefaction fan (not the stationary
    expansion shock, which satisfies mass and Rankine-Hugoniot but violates
    the entropy condition: [Q] - s[eta] = +2/3 > 0). Audit mass budget,
    extrema and TV on EVERY step for S, J and R.

CONFIG (pre-registered, key "B4")
    Same grids as B3: N in {64,128,256,512}, M = 4*ceil(0.1 N), four
    observation times. Ramp probe at t = T: cells nearest x = -0.2, 0, 0.2
    compared against the exact cell mean.

REFERENCE OBJECT
    Exact cell means from the even primitive P(x,t) (|x|<=t: x^2/2t,
    else |x| - t/2).

PRE-REGISTERED ACCEPTANCE
    R: max positive Kruzhkov entropy residual <= 1e-11 (k in {-0.5, 0, 0.5});
    all cases, every step: |mass budget residual| <= 1e-11 * scale with
    scale = max(1, initial L1, accumulated |boundary flux|);
    extrema and TV excess <= 1e-11 * max(1, A, initial TV).

OUTPUTS
    results/B4_convergence.csv, B4_ramp.csv, B4_entropy.csv, B4_audit_summary.csv
    results/figures/B4_profile.png

RUN:  python experiments/run_B4.py   (or: python run_all.py b4)
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from _common import FIGS, RESULTS, ensure_dirs, meta, setup_plot
from src.burgers import grid_edges, initial_means, run_burgers
from src.burgers_diagnostics import l1_error, total_variation
from src.burgers_references import exact_cell_means

FLUXES = ["Godunov", "GLF"]
TIMES = (0.1, 0.2, 0.3, 0.4)


def _M(N):
    return 4 * math.ceil(0.1 * N)


def _audit_summary(case, N, M, T, fl):
    """Run with per-step audit; return worst violations against thresholds."""
    res = run_burgers(case, N, M, T, fl, snapshot_steps=(), audit=True)
    edges = grid_edges(case, N)
    h = res["h"]
    U0 = initial_means(case, edges)
    scale_mass = max(1.0, h * np.abs(U0).sum())
    scale_mass = max(scale_mass, sum(abs(r["F_L"]) + abs(r["F_R"])
                                     for r in res["history"][1:]) * res["dt"])
    tv0 = total_variation(U0, case)
    scale_xt = 1e-11 * max(1.0, res["A"], tv0)
    worst_mass = max(abs(r["mass_residual"]) for r in res["history"][1:])
    umin0, umax0 = U0.min(), U0.max()
    worst_min = max(max(0.0, umin0 - r["u_min"]) for r in res["history"][1:])
    worst_max = max(max(0.0, r["u_max"] - umax0) for r in res["history"][1:])
    worst_tv = max(max(0.0, r["tv"] - tv0) for r in res["history"][1:])
    ent = max((r["entropy_pos_max"] for r in res["history"][1:]
               if r["entropy_pos_max"] == r["entropy_pos_max"]), default=np.nan)
    return dict(case=case, flux=fl, N=N, M=M,
                worst_mass_residual=worst_mass,
                mass_ok=worst_mass <= 1e-11 * scale_mass,
                min_excess=worst_min, max_excess=worst_max,
                tv_excess=worst_tv,
                extrema_tv_ok=max(worst_min, worst_max, worst_tv) <= scale_xt,
                entropy_pos_max=ent,
                entropy_ok=(ent <= 1e-11) if ent == ent else None)


def run():
    ensure_dirs()
    case, T = "R", 0.4

    # ---- convergence + ramp probe --------------------------------------------
    rows, ramp = [], []
    for N in (64, 128, 256, 512):
        M = _M(N)
        edges = grid_edges(case, N)
        h = (edges[-1] - edges[0]) / N
        centers = 0.5 * (edges[:-1] + edges[1:])
        steps = tuple(M * k // 4 for k in (1, 2, 3, 4))
        for fl in FLUXES:
            res = run_burgers(case, N, M, T, fl, snapshot_steps=steps)
            l1s = [l1_error(res["snapshots"][s],
                            exact_cell_means(case, edges, t), h)
                   for s, t in zip(steps, TIMES)]
            rows.append(meta("B4", case=case, flux=fl, N=N, M=M, h=h,
                             max_L1=max(l1s), final_L1=l1s[-1]))
            U = res["snapshots"][M]
            exact_T = exact_cell_means(case, edges, T)
            for xp in (-0.2, 0.0, 0.2):
                j = int(np.argmin(np.abs(centers - xp)))
                ramp.append(meta("B4-ramp", case=case, flux=fl, N=N,
                                 probe_x=float(centers[j]),
                                 numerical=float(U[j]),
                                 exact=float(exact_T[j]),
                                 abs_err=float(abs(U[j] - exact_T[j]))))
    df = pd.DataFrame(rows)
    for fl in FLUXES:
        m = df.flux == fl
        df.loc[m, "p_L1"] = [float("nan")] + [
            float(np.log2(a / b)) for a, b in
            zip(df.loc[m, "max_L1"].iloc[:-1], df.loc[m, "max_L1"].iloc[1:])]
    df.to_csv(RESULTS / "B4_convergence.csv", index=False)
    pd.DataFrame(ramp).to_csv(RESULTS / "B4_ramp.csv", index=False)

    # ---- per-step audits: R (with entropy) on all grids; S baseline; J ---------
    audits = []
    for N in (64, 128, 256, 512):
        for fl in FLUXES:
            audits.append(meta("B4-audit",
                               **_audit_summary("R", N, _M(N), T, fl)))
    for fl in FLUXES:  # S smooth baseline and J shock at N = 128
        audits.append(meta("B4-audit",
                           **_audit_summary("S", 64, 64, 0.25, fl)))
        audits.append(meta("B4-audit",
                           **_audit_summary("J", 128, _M(128), 0.4, fl)))
    dfa = pd.DataFrame(audits)
    dfa.to_csv(RESULTS / "B4_audit_summary.csv", index=False)
    dfa[dfa.case == "R"][["case", "flux", "N", "entropy_pos_max",
                          "entropy_ok"]].to_csv(RESULTS / "B4_entropy.csv",
                                                index=False)

    # ---- figure: R profiles at T -------------------------------------------------
    plt = setup_plot()
    N = 256
    M = _M(N)
    edges = grid_edges(case, N)
    centers = 0.5 * (edges[:-1] + edges[1:])
    fig, ax = plt.subplots(figsize=(6.3, 4.2))
    ax.plot(centers, exact_cell_means(case, edges, T), "k-", lw=2,
            label="exact entropy solution")
    for fl, mk in zip(FLUXES, ["o", "s"]):
        res = run_burgers(case, N, M, T, fl, snapshot_steps=(M,))
        ax.plot(centers, res["snapshots"][M], mk, ms=3, mfc="none", label=fl)
    ax.set_title(f"B4 R-case transonic rarefaction at T = {T} (N = {N})")
    ax.set_xlabel("x"); ax.set_ylabel("cell mean"); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "B4_profile.png", bbox_inches="tight")
    plt.close(fig)
    print("B4 done")
    print(df.to_string(index=False))
    print(dfa[["case", "flux", "N", "worst_mass_residual", "mass_ok",
               "tv_excess", "entropy_pos_max", "entropy_ok"]].to_string(index=False))


if __name__ == "__main__":
    run()
