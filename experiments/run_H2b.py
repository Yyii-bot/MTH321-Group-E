"""Experiment H2b — separated SPACE refinement.

PURPOSE
    Measure the pure spatial order of each scheme with the temporal error
    suppressed, and split the total error into its space and time components.

CONFIG (pre-registered, key "H2b")
    u0 = sin(pi x);  T = 1/16, M = 32768 fixed (dt = 2^-19);
    N in {8, 16, 32, 64}  ->  max FTCS r = 1/128 (stable everywhere).

REFERENCE OBJECTS / ERROR SPLIT
    u   = continuous exact solution         -> E_total = ||U - u||
    U_h = same-grid semi-discrete exact     -> E_space = ||U_h - u||
                                               E_time  = ||U - U_h||

PRE-REGISTERED ACCEPTANCE
    E_time / E_space <= 5% on every row (otherwise diagnose and double M);
    fine-end observed spatial order in [1.85, 2.15].

OUTPUTS
    results/H2b_space_refinement.csv    component split, ratio, observed orders
    results/figures/H2b_space_order.png log-log plot with O(h^2) guide

RUN:  python experiments/run_H2b.py   (or: python run_all.py h2b)
NOTE: this is the slowest experiment (12 runs of 32768 steps each).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from _common import (CFG, FIGS, RESULTS, SCHEMES, adjacent_orders,
                     ensure_dirs, meta, setup_plot)
from src.heat import run_heat
from src.references import exact_continuous, exact_semidiscrete, u0_smooth
from src.diagnostics import norm_l2_h


def run():
    ensure_dirs()
    c = CFG["H2b"]
    T, M = c["T"], c["M"]
    rows = []
    for scheme in SCHEMES:
        for N in c["N_list"]:
            h = 1.0 / N
            res = run_heat(scheme, N=N, M=M, T=T, u0=u0_smooth)
            U = res["U_final"]
            U_h = exact_semidiscrete(N, T)
            u_e = exact_continuous(np.arange(1, N) * h, T)
            E_time = norm_l2_h(U - U_h, h)
            E_space = norm_l2_h(U_h - u_e, h)
            rows.append(meta("H2b", scheme=scheme, N=N, M=M, h=h,
                             dt=res["dt"], r=res["r"], T=T,
                             E_total=norm_l2_h(U - u_e, h),
                             E_space=E_space, E_time=E_time,
                             ratio_time_over_space=E_time / E_space,
                             ratio_ok=E_time / E_space <= 0.05,
                             status=res["status"]))
    df = pd.DataFrame(rows)
    df["p_space"] = np.nan
    for scheme in SCHEMES:
        m = df.scheme == scheme
        df.loc[m, "p_space"] = adjacent_orders(list(df.loc[m, "h"]),
                                               list(df.loc[m, "E_total"]))
    df.to_csv(RESULTS / "H2b_space_refinement.csv", index=False)

    plt = setup_plot()
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    for scheme, mk in zip(SCHEMES, ["o", "s", "^"]):
        d = df[df.scheme == scheme]
        ax.loglog(d["h"], d["E_total"], mk + "-", mfc="none",
                  label=f"{scheme} total")
        ax.loglog(d["h"], d["E_time"], mk + ":", alpha=0.6,
                  label=f"{scheme} time comp.")
    d0 = df[df.scheme == "FTCS"]
    ax.loglog(d0["h"], d0["E_total"].iloc[-1] * (d0["h"] / d0["h"].iloc[-1]) ** 2,
              "k--", lw=1, label="O(h^2)")
    ax.set_xlabel("h"); ax.set_ylabel(r"$L^2_h$ error at T")
    ax.set_title(f"H2b separated space refinement (M={M} fixed)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(FIGS / "H2b_space_order.png", bbox_inches="tight")
    plt.close(fig)
    print("H2b done"); print(df.to_string(index=False))


if __name__ == "__main__":
    run()
