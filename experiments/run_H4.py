"""Experiment H4 — matched-error fair timing.

PURPOSE
    Cost-accuracy comparison of the three schemes at a MATCHED accuracy
    target: instead of asserting that one scheme is "cheaper", find the step
    count each scheme needs to hit the same error tolerance, then measure
    wall-clock time under a fair protocol.

CONFIG (pre-registered, key "H4")
    N = 64, T = 1/16;  u0 = sin(pi x) + 0.4 sin(2 pi x) (dual-mode datum).
    Step-count search: FTCS/BE from M = 2048, CN from M = 32, doubling until
    the tolerances are met.

TOLERANCES (pre-registered)
    Max relative L2_h error <= 5e-4 at t = T/4, T/2, T;
    space and time error components each <= 2.5e-4 (reported separately so
    that space/time error cancellation cannot masquerade as accuracy).

REFERENCE OBJECTS
    Continuous exact (dual-mode exponential decay) and same-grid
    semi-discrete exact for the component split.

TIMING PROTOCOL (src/timing.py, shared with Burgers B5)
    Same machine, float64, same code version; warm-up, then >= 7 INTERLEAVED
    repetitions; runs shorter than 0.1 s are batched; timed region covers
    solver init, one factorisation + reuse, boundary updates, marching and
    required snapshots only (references, plotting, I/O excluded); raw times,
    median and IQR are saved, plus an environment stamp.

OUTPUTS
    results/H4_timing.csv           search rows + timing rows (raw times kept)
    results/H4_environment.json     hardware / Python / NumPy / SciPy / dtype
    results/figures/H4_time_error.png  median time vs achieved error scatter

RUN:  python experiments/run_H4.py   (or: python run_all.py h4)
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from _common import CFG, FIGS, RESULTS, SCHEMES, ensure_dirs, meta, setup_plot
from src.heat import run_heat
from src.references import DUAL_MODES, exact_continuous, exact_semidiscrete, u0_dual
from src.diagnostics import rel_l2_h
from src import timing as timing_mod


def _errors(scheme, N, M, T, check_times, h):
    """Max over check times of: total rel. L2_h, space component, time component."""
    res = run_heat(scheme, N=N, M=M, T=T, u0=u0_dual,
                   snapshot_times=check_times)
    x = np.arange(1, N) * h
    tot, esp, eti = 0.0, 0.0, 0.0
    for t in check_times:
        U = res["snapshots"][float(t)]
        ue = exact_continuous(x, t, modes=DUAL_MODES)
        Uh = exact_semidiscrete(N, t, modes=DUAL_MODES)
        tot = max(tot, rel_l2_h(U - ue, ue, h))
        esp = max(esp, rel_l2_h(Uh - ue, ue, h))
        eti = max(eti, rel_l2_h(U - Uh, ue, h))
    return tot, esp, eti, res


def run():
    ensure_dirs()
    c = CFG["H4"]
    N, T, h = c["N"], c["T"], 1.0 / c["N"]
    check_times = c["check_times"]
    tol_t, tol_c = c["tol_total"], c["tol_component"]
    rows, chosen = [], {}
    for scheme in SCHEMES:
        M = c["M_start"][scheme]
        while True:
            tot, esp, eti, res = _errors(scheme, N, M, T, check_times, h)
            ok = (tot <= tol_t) and (esp <= tol_c) and (eti <= tol_c)
            rows.append(meta("H4-search", scheme=scheme, N=N, M=M,
                             dt=res["dt"], r=res["r"],
                             rel_L2_max=tot, rel_E_space=esp, rel_E_time=eti,
                             pass_tols=ok, status=res["status"]))
            if ok or M >= 262144:
                chosen[scheme] = (M, tot, res["dt"], res["r"], ok)
                break
            M *= 2
    # fair timing at the chosen step counts (timed region = solver only)
    methods = {s: (lambda s=s: run_heat(s, N=N, M=chosen[s][0], T=T,
                                        u0=u0_dual, snapshot_times=check_times))
               for s in SCHEMES}
    t0 = time.time()
    timing = timing_mod.fair_time(methods, reps=7, warmup=2)
    for scheme in SCHEMES:
        M, tot, dt, r, ok = chosen[scheme]
        rows.append(meta("H4-timing", scheme=scheme, N=N, M=M, dt=dt, r=r,
                         rel_L2_max=tot, pass_tols=ok,
                         time_median_s=timing[scheme]["median"],
                         time_iqr_s=timing[scheme]["iqr"],
                         raw_times=";".join(f"{t:.6f}" for t in timing[scheme]["raw"]),
                         wall_s=time.time() - t0))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "H4_timing.csv", index=False)
    (RESULTS / "H4_environment.json").write_text(
        json.dumps(timing["environment"], indent=2), encoding="utf-8")

    plt = setup_plot()
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for scheme, mk in zip(SCHEMES, ["o", "s", "^"]):
        t = timing[scheme]
        M, tot = chosen[scheme][0], chosen[scheme][1]
        ax.errorbar(tot, t["median"], yerr=t["iqr"] / 2, fmt=mk, ms=9,
                    mfc="none", capsize=4, label=f"{scheme} (M={M})")
    ax.axvline(tol_t, color="k", ls="--", lw=1, label="tolerance 5e-4")
    ax.set_xlabel("achieved max relative $L^2_h$ error")
    ax.set_ylabel("median wall time [s]")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(f"H4 matched-error fair timing (N={N}, {timing['reps']} interleaved reps)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(FIGS / "H4_time_error.png", bbox_inches="tight")
    plt.close(fig)
    print("H4 done")
    print(df[df.case_id == "H4-timing"][["scheme", "M", "r", "rel_L2_max",
                                         "time_median_s", "time_iqr_s",
                                         "pass_tols"]].to_string(index=False))


if __name__ == "__main__":
    run()
