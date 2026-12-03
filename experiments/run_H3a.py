"""Experiment H3a — high-frequency stability boundary & CN alternating decay.

PURPOSE (falsification test)
    Show that the FTCS stability boundary is the SPECTRAL one, not the
    mesh-independent r = 1/2 as "seen" by smooth data: at r = 0.51 the lowest
    mode still decays while the highest mode alternates and grows.
    Also show that CN's large-step alternating sign is a BOUNDED-oscillation
    defect (|G| < 1), not an instability.

CONFIG (pre-registered, key "H3a")
    N = 64;  initial datum U0 = phi_m (pure sine mode), m in {1, 32, 63};
    r in {0.49, 0.51, 5};  20 steps per run (stress mode: r given, dt derived).
    Safety fuse: run stops when amplitude > 1e6; status/stop_step are recorded.

METRICS
    Per-step modal projection a_n = (phi_m^T U^n)/(phi_m^T phi_m), |a_n|,
    max|U^n|; compared against the theoretical G(q)^n of each scheme and the
    semi-discrete exact decay exp(-q n),  q = 4 r sin^2(m pi / 2N).

PRE-REGISTERED ACCEPTANCE
    r = 0.51: FTCS m = 1 decays, m = 63 alternates and grows;
    r = 5, m = 63: BE damps strongly (G ~ +0.0477), CN alternately DECAYS
    (G ~ -0.818); once a high mode sinks into round-off, adjacent amplitude
    ratios are no longer interpreted.

OUTPUTS
    results/H3a_modal.csv                  per-step amplitudes + theory + status
    results/figures/H3a_mode{1,32,63}.png  |a_n| vs step index per r panel

RUN:  python experiments/run_H3a.py   (or: python run_all.py h3a)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from _common import CFG, FIGS, RESULTS, SCHEMES, ensure_dirs, meta, setup_plot
from src.heat import run_heat
from src.references import sine_mode
from src.diagnostics import amplification_theory, modal_projection


def run():
    ensure_dirs()
    c = CFG["H3a"]
    N, h, steps = c["N"], 1.0 / c["N"], c["steps"]
    rows = []
    for m in c["modes"]:
        phi = sine_mode(N, m)
        s_m = np.sin(m * np.pi / (2.0 * N)) ** 2
        for r in c["r_list"]:
            q = 4.0 * r * s_m
            for scheme in SCHEMES:
                res = run_heat(scheme, N=N, M=steps, r=r, U0=phi,
                               keep_history=True, allow_unstable=True,
                               exp_label=f"H3a-m{m}-r{r}")
                G = amplification_theory(scheme, q)
                for k, U in enumerate(res["history"]):
                    a = modal_projection(U, phi)
                    rows.append(meta("H3a", scheme=scheme, N=N, mode=m,
                                     r=r, q=q, step=k, a_n=a, abs_a=abs(a),
                                     theory=G ** k,
                                     semi_ref=float(np.exp(-q * k)),
                                     U_max=float(np.max(np.abs(U))),
                                     status=res["status"],
                                     stop_step=res["stop_step"]))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "H3a_modal.csv", index=False)

    plt = setup_plot()
    for m in c["modes"]:
        fig, axes = plt.subplots(1, len(c["r_list"]),
                                 figsize=(4.4 * len(c["r_list"]), 4),
                                 sharey=True)
        for ax, r in zip(np.atleast_1d(axes), c["r_list"]):
            d = df[(df["mode"] == m) & (df["r"] == r)]
            for scheme, mk in zip(SCHEMES, ["o", "s", "^"]):
                ds = d[d.scheme == scheme]
                ax.semilogy(ds["step"], np.maximum(ds["abs_a"], 1e-17),
                            mk + "-", ms=3.5, mfc="none", label=scheme)
                ax.semilogy(ds["step"], np.maximum(abs(ds["theory"]), 1e-17),
                            ":", lw=0.8, alpha=0.6)
            ax.semilogy(d[d.scheme == "FTCS"]["step"],
                        d[d.scheme == "FTCS"]["semi_ref"], "k-", lw=1.2,
                        label="semi-disc exact")
            ax.set_title(f"m={m}, r={r} (step index on x-axis)")
            ax.set_xlabel("step n")
            if m == 1:
                ax.set_ylim(0.9, 1.05)  # slow-decay mode: zoom in
            else:
                ax.set_ylim(1e-12, 1e7)
            ax.legend(fontsize=7)
        axes.flat[0].set_ylabel(r"$|a_n|$")
        fig.suptitle(f"H3a modal amplitudes, N={N}", y=1.02)
        fig.tight_layout()
        fig.savefig(FIGS / f"H3a_mode{m}.png", bbox_inches="tight")
        plt.close(fig)
    print("H3a done")
    print(df[df.step == df.stop_step][["case_id", "scheme", "mode", "r",
                                       "step", "a_n", "status"]].to_string(index=False))


if __name__ == "__main__":
    run()
