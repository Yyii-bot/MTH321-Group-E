"""Experiment H4b — backend & problem-size timing diagnostic.

PURPOSE
    Pin down WHY the BE-vs-FTCS wall-clock ordering flips between the two
    team code bases (self-written pure-Python Thomas vs LAPACK), and at what
    problem size the asymptotic per-step flop cost (implicit step ~ 2x
    explicit) takes over from fixed call overheads. This is a DIAGNOSTIC:
    the official H4 matched-error timing uses the team package's LAPACK
    table as primary evidence; this experiment only explains its backend
    sensitivity.

CONFIG
    r = 0.25 fixed, M = 2000 steps per run, N in {64, 256, 1024}.
    Candidates: FTCS (explicit), BE with self-written Thomas, BE with
    LAPACK dpttrf/dpttrs, CN with LAPACK. Timed region = solver only;
    5 interleaved reps via the shared fair-timing protocol.

OUTPUTS
    results/H4_backend.csv          per-step median cost and ratios
    results/figures/H4_backend.png  per-step cost vs N (log-log)

RUN:  python experiments/run_H4_backend.py   (or: python run_all.py h4b)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from _common import FIGS, RESULTS, ensure_dirs, meta, setup_plot
from src.heat import run_heat
from src.references import u0_smooth
from src import timing as timing_mod

CANDIDATES = [("FTCS", "thomas"), ("BE", "thomas"), ("BE", "lapack"),
              ("CN", "lapack")]
M_FIXED, R_FIXED = 2000, 0.25


def run():
    ensure_dirs()
    rows = []
    for N in (64, 256, 1024):
        methods = {f"{s}[{b}]": (lambda s=s, b=b: run_heat(
            s, N=N, M=M_FIXED, r=R_FIXED, u0=u0_smooth, backend=b))
            for s, b in CANDIDATES}
        timing = timing_mod.fair_time(methods, reps=5, warmup=1)
        for s, b in CANDIDATES:
            key = f"{s}[{b}]"
            rows.append(meta("H4b", scheme=s, backend=b, N=N, M=M_FIXED,
                             r=R_FIXED,
                             per_step_us=1e6 * timing[key]["median"] / M_FIXED,
                             median_s=timing[key]["median"],
                             iqr_s=timing[key]["iqr"]))
    df = pd.DataFrame(rows)
    # ratio of implicit (BE, LAPACK) to explicit per-step cost per N
    for N in (64, 256, 1024):
        d = df[df.N == N]
        ftcs = d[(d.scheme == "FTCS")]["per_step_us"].iloc[0]
        for _, r_ in d.iterrows():
            df.loc[r_.name, "ratio_to_ftcs"] = r_["per_step_us"] / ftcs
    df.to_csv(RESULTS / "H4_backend.csv", index=False)

    plt = setup_plot()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    marks = {"FTCS[thomas]": ("o", "FTCS (explicit, numpy)"),
             "BE[thomas]": ("s", "BE (self-written Python Thomas)"),
             "BE[lapack]": ("^", "BE (LAPACK dpttrf/dpttrs)"),
             "CN[lapack]": ("D", "CN (LAPACK)")}
    for key, (mk, label) in marks.items():
        s, b = key[:-1].split("[")
        d = df[(df.scheme == s) & (df.backend == b)]
        ax.loglog(d["N"], d["per_step_us"], mk + "-", mfc="none", label=label)
    ax.set_xlabel("N (intervals)"); ax.set_ylabel("median cost per step [us]")
    ax.set_title(f"H4b per-step cost vs problem size (M={M_FIXED}, r={R_FIXED})")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(FIGS / "H4_backend.png", bbox_inches="tight")
    plt.close(fig)
    print("H4b done")
    print(df[["scheme", "backend", "N", "per_step_us",
              "ratio_to_ftcs"]].to_string(index=False))


if __name__ == "__main__":
    run()
