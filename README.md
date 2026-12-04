# P3 Mathematical Theory — Heat Baseline & Burgers Extension (v3, Corrected)

**Role branch of [MTH321-Group-E](https://github.com/Yyii-bot/MTH321-Group-E) — the Mathematical Theory part of Project 3**

> Numerical PDEs · Project 3 (PDE initial–boundary value problems) · Weeks 10–13
> Role: **Mathematical Theory** · Covers all five schemes: **FTCS / Backward Euler / Crank–Nicolson / Godunov / global Lax–Friedrichs**

This branch holds the mathematical-theory working document for the team submission: complete
derivations, proofs, verified reference numbers and pre-registered falsifiable claims for
(i) a one-dimensional heat-equation baseline (⋆ core) and (ii) an inviscid-Burgers conservative
finite-volume extension (⋆⋆⋆). All derivations are written by the team (course requirement),
and every load-bearing number has been recomputed in Python.

## Contents of this branch

| File | Contents |
|---|---|
| `P3_Mathematical_Theory_v3_corrected.pdf` | The corrected **v3** working document (27 pages, A4) — supersedes the v2 working document previously hosted here |

## What the document covers

- **§1–4 Gateway.** Complete IBVP statements for both models; unified notation (`N` = intervals
  for the heat baseline, `N` = cells with **exact cell averages as the comparison object** for
  Burgers); the analysis-pathway check (Pathway 2: boundary-inclusive discrete-sine spectrum —
  Pathway 3: conservation-law reasoning, and why von Neumann analysis is inapplicable to Burgers);
  three pre-registered falsifiable claims.
- **§5–8 Heat baseline.** Method of lines; the three time schemes derived from one time-integral
  (left rectangle / right rectangle / trapezoid); separated space/time error splitting via the
  exact semidiscrete reference; the finite-mesh sine spectrum with
  `r_crit = 1/(2cos²(π/2N))`; discrete maximum principle and positivity proofs, including the
  *stable-but-not-positivity-preserving* counterexample.
- **§9–11 Burgers extension.** Conservative finite-volume framework; Godunov and global
  Lax–Friedrichs fluxes derived in full; consistency, monotonicity, CFL (`λA ≤ 1/2`),
  discrete maximum principle and periodic TVD (complete L¹-contraction proof); three benchmarks
  (S smooth periodic / J single shock / R transonic rarefaction) with exact cell-average
  references; Rankine–Hugoniot shock speed and the frozen non-conservative control; the
  Kruzhkov discrete entropy inequality with proof.
- **§12–14 Claims, limitations, viva.** The three core claims in four-column evidence-chain
  structure, aligned with the locked experiment IDs **H1–H4 / B1–B5**; five model/numerical
  limitations; weekly deliverables; the four viva questions with unscripted answers.
- **Appendices A–C.** Notes/course-document index; the Claim Audit with independent verification
  records; the hand-computed number quick-reference.

## v2 → v3 correction summary

The v3 edition was verified formula-by-formula and number-by-number in Python and aligned with
the team's locked Code & Experimental Design specification. Key corrections over v2:

1. **Group-S exact cell averages (§11.1, App. B–C).** Corrected the characteristic pre-image
   `[ξ_{j−1/2}, ξ_{j+1/2}] ≠ [x_{j−1/2}, x_{j+1/2}]` (edges must be inverted through
   `ξ + t·u₀(ξ) = x`) and replaced the erroneous v2 sample values with the verified
   `ū₀ = 0.842518`, `ū₄ = 1.193829` (`N = 8, t = 0.25`).
2. **CN positivity (§8.3–8.4).** Removed the self-contradictory claim that CN preserves
   non-negativity for all `r > 0`; distinguished the RHS diagonal `1−r` from the solved pulse
   centre `U¹_{i₀}` = `+0.264911` at `r = 0.75` and `−0.563565` at `r = 10`.
3. **Taylor remainder sign (§5.2) and entropy flux (§11.3).** Fixed the sign in the
   `u_xx` expansion and the entropy-flux relation `Q′(u) = η′(u)f′(u) = u² ⇒ Q(u) = u³/3`.
4. **Spectral notation, Padé orders & arithmetic (§7.2–7.3, §8.5, §11.5).** Fixed
   `s_m ∈ [s₁, s_max]`, rational-approximant orders (FTCS/BE first order, CN second order),
   semidiscrete decay, 7-digit rounding at `N = 64`, and `F_LF(1,0) = 0.75`.
5. **Cross-role alignment (§1.1, §2.2, §5.3, §7.4, §12).** Aligned the H4 two-mode datum to
   `u₀ = sin(πx) + 0.4·sin(2πx)`; aligned experiment IDs (H1–H4, B1–B5); included ghost
   endpoint jumps in the group J/R TV; aligned the normalized backward residual
   `ρ = ‖AU−b‖∞/(‖A‖∞‖U‖∞+‖b‖∞) ≤ 10⁻¹²`.

## Key verified numbers (all recomputed in Python)

| Quantity | Value |
|---|---|
| FTCS amplification factor | `G(θ) = 1 − 4r·sin²(θ/2)` |
| Sharp spectral bound (N intervals) | `r_crit = 1/(2cos²(π/2N))` — N=64: `0.500301` |
| N=64, r=0.51 | `G₁ = +0.99877` (low mode, undetectable) · `G₆₃ = −1.03877` (×44.9 over 100 steps) |
| N=64, r=5, m=63 | CN: `−0.81808` (stable, sign-alternating) · BE: `+0.04765` · semidiscrete truth: `2.09×10⁻⁹` |
| N=32 counterexample | `r* = 0.50060336`: stable (\|G\|=0.9976<1) yet a unit pulse turns negative |
| Positivity thresholds | FTCS: `r ≤ 1/2` · BE: any `r` · CN: `r ≤ 1` (pulse centre `+0.264911` at r=0.75; `−0.5636` at r=10) |
| H4 two-mode datum (locked) | `u₀ = sin(πx) + 0.4·sin(2πx)`, `u = e^{−π²t}sin(πx) + 0.4·e^{−4π²t}sin(2πx)` |
| Group-S exact cell averages | `ū₀ = 0.842518`, `ū₄ = 1.193829` (N=8, t=0.25; edges inverted through the characteristic map) |
| Group-J shock (RH) | `s = 0.5`, `x_s(0.4) = 0.2`, open-interval mass budget `M(t) = 1 + 0.5t` |
| Entropy jumps `[Q] − s[η]` | J physical shock: `−1/12 < 0` (admissible) · R stationary discontinuity: `+2/3 > 0` (rejected) |
| CFL (derived from monotonicity) | `λA ≤ 1/2` — group S: `λ ≤ 0.4167` (A=1.2) · groups J/R: `λ ≤ 0.5` (A=1) |
| B1 flux unit values | `F_G(1,0)=0.5` · `F_G(1,−1)=0.5` · `F_G(−1,1)=0` · `F_G(−1,−0.5)=0.125` · `F_LF(−1,1)=−0.5` · `F_LF(1,0)=0.75`; one step on the aligned 1→0 step: Godunov `(1, 0.25)`, LF `(0.875, 0.375)` |

The key corrected v3 values (group-S cell averages, CN pulse centres, `F_LF(1,0)`) were
independently re-verified before this upload (characteristic-edge inversion via Newton iteration,
direct tridiagonal solves, and quadrature cross-checks agreeing to 6 decimals).

## Notation warning

The heat-equation sections use the team convention **N = number of spatial intervals**
(interior unknowns `U₁ … U_{N−1}`); the course Problem Pack counts **N interior nodes**
(their "N = 99" is our N = 100). Burgers sections use **N = number of finite-volume cells**, and
all errors are measured against **exact cell averages** (not nodal samples). The sharp bound
has two equivalent writings — `1/(2cos²(π/2N))` (ours) and `1/(2sin²(N_pack·π/(2(N_pack+1))))`
(the Pack's); always convert before quoting Pack numbers.

## Cross-role alignment

Experiment IDs follow the locked team Code & Experimental Design specification:
heat experiments **H1–H4** (H4 uses the two-mode datum above), Burgers experiments **B1–B5**
(B1 = the hand-computed flux unit values above). The normalized backward residual tolerance
is `ρ ≤ 10⁻¹²`. Implementation, testing and visualization branches should reference the same
IDs and tolerances.

## Related branches

- [`main`](https://github.com/Yyii-bot/MTH321-Group-E/tree/main) — group overview
- [`Algorithm-Implementation3`](https://github.com/Yyii-bot/MTH321-Group-E/tree/Algorithm-Implementation3) — implementation
- [`Testing-and-validation3`](https://github.com/Yyii-bot/MTH321-Group-E/tree/Testing-and-validation3) — testing & validation
- [`Visualization-and-report3`](https://github.com/Yyii-bot/MTH321-Group-E/tree/Visualization-and-report3) — visualization & report
- [`Project-manager3`](https://github.com/Yyii-bot/MTH321-Group-E/tree/Project-manager3) — project management
- [`figures`](https://github.com/Yyii-bot/MTH321-Group-E/tree/figures) — shared figures

## AI-use statement (course AI-era working agreement)

This document was prepared with AI assistance (permitted uses: explaining derivations,
brainstorming tests, organising notes); every AI-assisted mathematical claim is recorded in the
Claim Audit (Appendix B of the document) with its independent check, evidence and disposition.
Derivations are rewritten by team members for the final submission, and each member must be able
to defend them in the viva.
