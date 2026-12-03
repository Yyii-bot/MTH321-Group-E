"""Experiment H3b — discrete-impulse positivity (single step).

PURPOSE (falsification test)
    Separate three notions that are easy to conflate: modal SIGN FLIP,
    AMPLITUDE GROWTH, and loss of NON-NEGATIVITY. Positivity can fail one
    step before any instability is visible.

CONFIG (pre-registered, key "H3b")
    N = 32;  U0 = unit impulse at the centre interior node (x = 0.5);
    exactly ONE step.  FTCS at r = 0.5 and r = (0.5 + r_crit)/2 = 0.50060336
    (r_crit = 1/(2 cos^2(pi/2N)) for N = 32);  BE at the same two r;
    CN at r = 0.75 and r = 10 (r = 0.75 also superimposes the highest mode
    to expose its sign flip without losing positivity).

HAND-CHECKED PREDICTIONS (pre-registered)
    FTCS one-step centre value = 1 - 2r  ->  -0.00120672 at r = 0.50060336;
    BE stays non-negative for any r (M-matrix inverse argument);
    CN non-negative at r = 0.75, negative centre at r = 10.

METRICS
    Min / max after one step, centre value, count and x-locations of
    negative nodes.

OUTPUTS
    results/H3b_impulse.csv   one row per (scheme, r)

RUN:  python experiments/run_H3b.py   (or: python run_all.py h3b)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from _common import CFG, RESULTS, ensure_dirs, meta
from src.heat import run_heat


def run():
    ensure_dirs()
    c = CFG["H3b"]
    N, h = c["N"], 1.0 / c["N"]
    U0 = np.zeros(N - 1)
    center_idx = (N - 1) // 2  # interior node i = N/2  (x = 0.5)
    U0[center_idx] = 1.0
    rows = []
    jobs = [("FTCS", r) for r in c["r_ftcs"]] + \
           [("BE", r) for r in c["r_be"]] + [("CN", r) for r in c["r_cn"]]
    for scheme, r in jobs:
        res = run_heat(scheme, N=N, M=c["steps"], r=r, U0=U0,
                       allow_unstable=True, exp_label="H3b-impulse")
        U = res["U_final"]
        neg = np.where(U < 0)[0]
        rows.append(meta("H3b", scheme=scheme, N=N, r=r, steps=c["steps"],
                         min_val=float(U.min()), max_val=float(U.max()),
                         center_val=float(U[center_idx]),
                         min_at_x=float((neg[np.argmin(U[neg])] + 1) * h) if neg.size else float("nan"),
                         n_negative=int(neg.size),
                         negative_x=",".join(f"{(i + 1) * h:.4f}" for i in neg),
                         status=res["status"]))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "H3b_impulse.csv", index=False)
    print("H3b done"); print(df.to_string(index=False))


if __name__ == "__main__":
    run()
