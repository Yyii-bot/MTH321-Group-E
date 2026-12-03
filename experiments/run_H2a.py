"""Experiment H2a — separated TIME refinement.

PURPOSE
    Measure the pure temporal order of each scheme with the spatial error
    cancelled identically, and expose the spatial error plateau that a
    fixed-r ("diagonal") refinement could never separate.

CONFIG (pre-registered, key "H2a")
    u0 = sin(pi x);  N = 16 fixed, T = 1/16;
    M in {64, 128, 256, 512, 1024}  ->  r decreases 1/4 -> 1/64.

REFERENCE OBJECTS
    Main:     same-grid SEMI-DISCRETE exact solution exp(lambda_{h,1} t) phi_1
              (spatial error cancels -> measured error is purely temporal).
    Also logged: error against the CONTINUOUS exact solution, to locate the
    spatial error plateau (~7.6e-4 at N = 16).

METRICS
    E_time = ||U - U_h||_{2,h} at T;  observed order p = log2(E_coarse/E_fine).

PRE-REGISTERED ACCEPTANCE
    Fine-end p in [0.9, 1.1] for FTCS and BE;  p in [1.9, 2.1] for CN.

OUTPUTS
    results/H2a_time_refinement.csv   E_time, plateau error, observed orders
    results/figures/H2a_time_order.png  log-log plot with O(dt) and O(dt^2) guides

RUN:  python experiments/run_H2a.py   (or: python run_all.py h2a)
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
    c = CFG["H2a"]
    N, T, h = c["N"], c["T"], 1.0 / c["N"]
    rows = []
    for scheme in SCHEMES:
        for M in c["M_list"]:
            res = run_heat(scheme, N=N, M=M, T=T, u0=u0_smooth)
            U = res["U_final"]
            U_h = exact_semidiscrete(N, T)          # same-grid semi-discrete ref
            u_e = exact_continuous(np.arange(1, N) * h, T)
            rows.append(meta("H2a", scheme=scheme, N=N, M=M, h=h,
                             dt=res["dt"], r=res["r"], T=T,
                             E_time=norm_l2_h(U - U_h, h),
                             E_total_cont=norm_l2_h(U - u_e, h),
                             status=res["status"]))
    df = pd.DataFrame(rows)
    df["p_time"] = np.nan
    for scheme in SCHEMES:
        m = df.scheme == scheme
        df.loc[m, "p_time"] = adjacent_orders(list(df.loc[m, "dt"]),
                                              list(df.loc[m, "E_time"]))
    df.to_csv(RESULTS / "H2a_time_refinement.csv", index=False)

    plt = setup_plot()
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    for scheme, mk in zip(SCHEMES, ["o", "s", "^"]):
        d = df[df.scheme == scheme]
        ax.loglog(d["dt"], d["E_time"], mk + "-", mfc="none", label=scheme)
    d0 = df[df.scheme == "FTCS"]
    ax.loglog(d0["dt"], d0["E_time"].iloc[0] * (d0["dt"] / d0["dt"].iloc[0]),
              "k:", lw=1, label="O(dt)")
    d1 = df[df.scheme == "CN"]
    ax.loglog(d1["dt"], d1["E_time"].iloc[0] * (d1["dt"] / d1["dt"].iloc[0]) ** 2,
              "k--", lw=1, label="O(dt^2)")
    ax.set_xlabel("dt"); ax.set_ylabel(r"$E_{time}=\|U-U_h\|_{2,h}$")
    ax.set_title(f"H2a separated time refinement (N={N} fixed)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(FIGS / "H2a_time_order.png", bbox_inches="tight")
    plt.close(fig)
    print("H2a done"); print(df.to_string(index=False))


if __name__ == "__main__":
    run()
