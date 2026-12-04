# P3 Mathematical Theory — Working Document v2

**Heat-Equation Baseline (⋆ core) & Inviscid Burgers Finite-Volume Extension (⋆⋆⋆)**

> Numerical PDEs · Project 3 · Weeks 10–13 · Role: **Mathematical Theory**
> Covers all five schemes: **FTCS / Backward Euler / Crank–Nicolson / Godunov / global Lax–Friedrichs**

The complete mathematical-theory working document for our Project 3 submission: full derivations,
proofs, verified reference numbers and pre-registered falsifiable claims for (i) a one-dimensional
heat-equation baseline and (ii) an inviscid-Burgers conservative finite-volume extension.
Every derivation is written by the team (course requirement); every load-bearing number is
independently recomputed by a one-command script.

---

## Repository layout

| Path | Contents |
|---|---|
| `tex/P3_MathTheory_WorkingDoc_v2_EN.tex` | English LaTeX source — single self-contained file |
| `dist/P3_MathTheory_WorkingDoc_v2_EN.pdf` | Compiled PDF (28 pages, A4, TeX Live 2026) |
| `zh/P3_MathTheory_WorkingDoc_v2_ZH.html` | Chinese edition (offline MathJax — just double-click) |
| `scripts/verify_numbers.py` | One-command recomputation of every number quoted in the document |
| `README.md` | This file |

## Build

```bash
# either (twice, for the table of contents):
pdflatex tex/P3_MathTheory_WorkingDoc_v2_EN.tex
pdflatex tex/P3_MathTheory_WorkingDoc_v2_EN.tex

# or:
latexmk -pdf tex/P3_MathTheory_WorkingDoc_v2_EN.tex
```

Verified on TeX Live 2026 (Windows): **0 errors, 0 undefined references**.
Required packages: `amsmath`, `tcolorbox [most]`, `longtable`, `booktabs`, `hyperref`
(all included in TeX Live full).

## Reproduce every verified number

```bash
python scripts/verify_numbers.py
# -> ALL CHECKS PASSED: 37 / 37
```

The script recomputes, with pass/fail assertions, every hand-verified number in the document:
the FTCS amplification data, the finite-mesh sharp bounds, the positivity counterexample, the
B1 unit-test values for both fluxes, the Rankine–Hugoniot speed, the entropy jumps, and the
group-S exact cell-average primitive (including its independent characteristic-line
cross-validation).

## Document contents (Parts 01–04)

- **PART 01 — Week-10 gateway.** Complete IBVP statements for both models; unified notation
  (`N` = intervals vs `N` = cells, cell averages as the comparison object); the analysis-pathway
  check (Pathway 2: boundary-inclusive sine spectrum — Pathway 3: conservation-law reasoning, and
  why von Neumann analysis is inapplicable to Burgers); three pre-registered falsifiable claims.
- **PART 02 — Heat baseline.** Method of lines; the three time schemes derived from one
  time-integral (left rectangle / right rectangle / trapezoid); separated space/time error
  splitting via the exact semidiscrete reference; the finite-mesh sine spectrum with
  `r_crit = 1/(2cos²(π/2N))`; positivity proofs, including the *stable-but-not-positivity-preserving*
  counterexample and the backward-Euler inverse-nonnegativity argument.
- **PART 03 — Burgers extension.** Conservative finite-volume framework; Godunov and global
  Lax–Friedrichs fluxes derived in full; consistency, monotonicity, CFL (`λA ≤ 1/2`),
  discrete maximum principle and periodic TVD (the complete L¹-contraction proof); three
  benchmarks (S smooth / J shock / R transonic rarefaction) with exact cell-average references;
  Rankine–Hugoniot shock speed and the non-conservative frozen control; the Kruzhkov discrete
  entropy inequality with proof.
- **PART 04 — Claims, limitations, viva.** The three core claims in four-column evidence-chain
  structure (premises → prediction → falsification condition → scope); five model/numerical
  limitations; weekly deliverables; the four viva questions with unscripted answers.
- **Appendices.** Notes/course-document index; the Claim Audit with independent verification
  records; the viva quick-reference number card.

## Key verified numbers (all reproduced by `scripts/verify_numbers.py`)

| Quantity | Value |
|---|---|
| FTCS amplification factor | G(θ) = 1 − 4r·sin²(θ/2) |
| Sharp spectral bound (N intervals) | r_crit = 1/(2cos²(π/2N)) — N=64: 0.500301 · N=100: 0.500123 |
| N=64, r=0.51 | G₁ = +0.99877 (low mode, harmless) · G₆₃ = −1.03877 (×44.9 over 100 steps) |
| N=64, r=5, m=63 | CN: −0.81808 (stable, alternating) · BE: +0.04765 · semidiscrete truth: 2.09×10⁻⁹ |
| N=32 counterexample | r* = 0.50060336: stable (\|G\| = 0.9976 < 1) yet a unit pulse turns negative (1−2r* = −0.0012) |
| Positivity thresholds | FTCS r ≤ 1/2 · BE: any r · CN r ≤ 1 |
| Burgers J-group shock | s = 0.5, x_s(0.4) = 0.2, M(t) = 1 + 0.5t (open-interval budget) |
| Entropy jumps [Q]−s[η] | J physical shock: −1/12 (< 0, admissible) · R stationary discontinuity: +2/3 (> 0, rejected) |
| CFL (derived from monotonicity) | λA ≤ 1/2 — group S: λ ≤ 0.4167 (A = 1.2) · groups J/R: λ ≤ 0.5 (A = 1) |
| B1 unit values | F_G(1,0)=0.5 · F_G(1,−1)=0.5 · F_G(−1,1)=0 · F_G(−1,−0.5)=0.125 · F_LF(−1,1)=−0.5 · one step on the aligned 1→0 step: Godunov (1, 0.25), LF (0.875, 0.375) |

## Notation warning

The heat-equation sections use the team convention **N = number of spatial intervals**
(interior unknowns `U_1 … U_{N−1}`). The course Problem Pack counts **N interior nodes**
instead: their "N = 99" is our N = 100. The sharp bound has two equivalent writings,
`1/(2cos²(π/2N))` (ours) and `1/(2sin²(N_pack·π/(2(N_pack+1))))` (theirs); always convert
before quoting Pack numbers. Burgers sections use **N = number of finite-volume cells**, and all
errors are measured against **exact cell averages**.

## Verification record & corrections

All hand numbers were independently recomputed (Python); the audit table is Appendix B of the
document. Two issues were caught during verification and corrected, both recorded transparently:

1. **Group-S primitive P(ξ, t).** The task list as printed carries a factor `t` on the cosine
   term — with it, cell averages would not reproduce the datum at t = 0. The correct primitive
   (cosine term without `t`) is verified three ways: t=0 reduction, periodic mass identity, and
   an independent characteristic-line quadrature (8-decimal agreement).
2. **Optimal time-step scaling (Limitations).** The balancing argument gives
   `Δt* ∼ (C_r·T·ε_mach/C_t)^{1/(p+1)}`; an earlier draft had the ratio inverted.

## AI-use statement (course AI-era working agreement)

This document was prepared with AI assistance (permitted uses: explaining derivations,
brainstorming tests, organising notes), and every AI-assisted mathematical claim is recorded in
the Claim Audit with its independent check, evidence and disposition (Appendix B). No unverified
citation enters the report; derivations will be rewritten by team members for the final
submission and each member must be able to defend them in the viva.

## Academic-integrity note

This repository contains **coursework**. Keep it **private**, or confirm the course policy before
making it public. Do not reuse this material for submissions other than your own.

---

*P3 Mathematical Theory Working Document v2 · English edition 2026-12-04 · supersedes the v1
(heat-only) edition. On notation conflicts, v2 governs.*

> AI生成
