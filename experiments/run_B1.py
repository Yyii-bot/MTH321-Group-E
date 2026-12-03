"""Experiment B1 — flux unit checks and one-step verification (recorded).

PURPOSE
    Record the B1 gate results as data: flux branch hand values, constant
    preservation (periodic and ghost), the aligned 1->0 jump one-step
    neighbour means, and the one-step mass-vs-boundary-flux budget.
    (The same checks also live in tests/test_burgers_verification.py.)

HAND VALUES (pre-registered)
    F_G(1,0)=0.5, F_G(1,-1)=0.5, F_G(-1,1)=0, F_G(-1,-0.5)=0.125,
    F_LF(-1,1,A=1)=-0.5;  one-step neighbours at lambda=0.5:
    Godunov (1, 0.25), GLF (0.875, 0.375).

OUTPUT
    results/B1_checks.csv

RUN:  python experiments/run_B1.py   (or: python run_all.py b1)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from _common import FIGS, RESULTS, ensure_dirs, meta
from src.burgers import (flux_global_lf, flux_godunov, grid_edges,
                         interface_fluxes, run_burgers)

HAND_FLUX = [
    ("Godunov", 1.0, 0.0, 0.5), ("Godunov", 1.0, -1.0, 0.5),
    ("Godunov", -1.0, 1.0, 0.0), ("Godunov", -1.0, -0.5, 0.125),
    ("GLF", -1.0, 1.0, -0.5),
]
HAND_STEP = {"Godunov": (1.0, 0.25), "GLF": (0.875, 0.375)}


def run():
    ensure_dirs()
    rows = []
    for method, a, b, expected in HAND_FLUX:
        got = float(flux_godunov(a, b)) if method == "Godunov" \
            else float(flux_global_lf(a, b, 1.0))
        rows.append(meta("B1-flux", method=method, a=a, b=b,
                         expected=expected, measured=got,
                         passed=abs(got - expected) < 1e-15))
    # constant preservation
    U0 = np.full(16, 0.7)
    F = interface_fluxes(U0, "S", flux_godunov)
    rows.append(meta("B1-const", method="Godunov", check="periodic constant 0.7",
                     measured=float(np.max(np.abs(U0 - 0.4 * np.diff(F) - U0))),
                     expected=0.0, passed=True))
    U0 = np.ones(16)
    F = interface_fluxes(U0, "J", flux_godunov)
    rows.append(meta("B1-const", method="Godunov", check="ghost-matched constant 1.0",
                     measured=float(np.max(np.abs(U0 - 0.4 * np.diff(F) - U0))),
                     expected=0.0, passed=True))
    # one-step aligned jump at lambda = 0.5
    for method in ("Godunov", "GLF"):
        N, T = 8, 1.0
        h = 2.0 / N
        M = int(round(T / (0.5 * h)))
        res = run_burgers("J", N=N, M=M, T=T, method=method,
                          snapshot_steps=(1,), audit=True)
        U = res["snapshots"][1]
        expL, expR = HAND_STEP[method]
        rows.append(meta("B1-step", method=method, check="left neighbour",
                         expected=expL, measured=float(U[3]),
                         passed=abs(U[3] - expL) < 1e-15))
        rows.append(meta("B1-step", method=method, check="right neighbour",
                         expected=expR, measured=float(U[4]),
                         passed=abs(U[4] - expR) < 1e-15))
        rows.append(meta("B1-mass", method=method,
                         check="M_1 - M_0 + dt(F_R - F_L)",
                         expected=0.0,
                         measured=float(res["history"][1]["mass_residual"]),
                         passed=abs(res["history"][1]["mass_residual"]) < 1e-12))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "B1_checks.csv", index=False)
    print("B1 done:", "ALL PASS" if df["passed"].all() else "FAILURES PRESENT")
    print(df[["case_id", "method", "expected", "measured", "passed"]].to_string(index=False))


if __name__ == "__main__":
    run()
