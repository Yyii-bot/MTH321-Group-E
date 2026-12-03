"""Experiment H1 — smooth baseline run-through.

PURPOSE
    Verify that all three schemes (FTCS / BE / CN) correctly reproduce the
    smooth benchmark before any refinement or stress experiment is trusted.

CONFIG (pre-registered in configs/heat_verification.json, key "H1")
    u0 = sin(pi x);  N = 32, T = 1/16, M = 256  ->  r = 0.25 (same for all schemes).

REFERENCE OBJECT
    Continuous exact solution u(x,t) = exp(-pi^2 t) sin(pi x).

METRICS
    Interior-node L2_h and L_inf errors at t = 0, T/2, T.

OUTPUTS
    results/H1_errors.csv            error table per scheme and time
    results/figures/H1_profiles.png  exact vs numerical profiles at T/2 and T

RUN:  python experiments/run_H1.py   (or: python run_all.py h1)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from _common import CFG, FIGS, RESULTS, SCHEMES, ensure_dirs, meta, setup_plot
from src.heat import run_heat
from src.references import exact_continuous, u0_smooth
from src.diagnostics import norm_l2_h, norm_linf


def run():
    ensure_dirs()
    c = CFG["H1"]
    N, T, M, h = c["N"], c["T"], c["M"], 1.0 / c["N"]
    times = [0.0, T / 2, T]
    rows, profiles = [], {}
    x_int = np.arange(1, N) * h
    for scheme in SCHEMES:
        res = run_heat(scheme, N=N, M=M, T=T, u0=u0_smooth,
                       snapshot_times=times)
        assert res["status"] == "ok"
        profiles[scheme] = res["snapshots"]
        for t in times:
            U = res["snapshots"][float(t)]
            ue = exact_continuous(x_int, t)
            e = U - ue
            rows.append(meta("H1", scheme=scheme, N=N, M=M, h=h,
                             dt=res["dt"], r=res["r"], t=t,
                             L2_h=norm_l2_h(e, h), Linf=norm_linf(e),
                             status=res["status"]))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "H1_errors.csv", index=False)

    plt = setup_plot()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x_full = np.concatenate(([0.0], x_int, [1.0]))
    for ax, t in zip(axes, [T / 2, T]):
        ue = exact_continuous(x_full, t)
        ax.plot(x_full, ue, "k-", lw=2, label="exact")
        for scheme, mk in zip(SCHEMES, ["o", "s", "^"]):
            U = profiles[scheme][float(t)]
            ax.plot(x_full, np.concatenate(([0.0], U, [0.0])), mk,
                    ms=4, mfc="none", label=scheme)
        ax.set_title(f"H1 profiles at t = {t:.4f}")
        ax.set_xlabel("x"); ax.set_ylabel("u"); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "H1_profiles.png", bbox_inches="tight")
    plt.close(fig)
    print("H1 done"); print(df.to_string(index=False))


if __name__ == "__main__":
    run()
