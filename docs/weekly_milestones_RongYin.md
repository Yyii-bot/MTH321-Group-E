# Weekly Milestone Log — Rong Yin (Role 5, Testing & Validation / Verification lead)

> Entries for the team's one-page plan / milestone record. Role rotation recorded
> at project start: I hold **Testing and validation** for the whole of Project 3.

## End of Week 10 — problem definition & gateway

- Team direction confirmed: **1-D heat equation baseline** (FTCS / BE / CN), Burgers finite-volume extension tracked by teammates.
- Contributed to Problem Definition Sheet item 5 (analysis-pathway check): heat baseline → **Pathway 2** (matrix + discrete sine spectral analysis on the bounded Dirichlet interval, $\theta_m = m\pi/N$); explicitly rejected applying infinite-grid von Neumann results directly.
- Locked the notation convention: $N$ = number of intervals ($N-1$ interior unknowns), distinct from the Problem Pack's "N interior nodes"; all spectral formulas re-derived under this convention.
- **Pre-registered all H1–H4 acceptance thresholds** in `configs/heat_verification.json` (time/space order bands, 5 % contamination rule, positivity predictions, H4 tolerances 5×10⁻⁴ / 2.5×10⁻⁴, timing protocol) — before any experiment ran.
- Delivered `src/references.py` (continuous / semi-discrete / dual-mode exact references) as the Week-10 "exact reference case".

## End of Week 11 — schemes running, sanity checks, stability experiment

- Delivered `src/diagnostics.py` (norms, backward residual ρ, modal projection) and `src/timing.py` (fair-timing protocol).
- **Unit-test gate passed: 25/25** — heat: 14 tests (boundary & zero solution; hand-checked N = 2, N = 4 steps; ρ ≤ 10⁻¹² vs dense solve; single-step |ΔG| ≤ 10⁻¹⁰ with sign parity; norm self-checks). Burgers B1: 11 tests (flux branch hand values F_G(1,0) = 0.5 … F_LF(−1,1) = −0.5; consistency F(a,a) = a²/2; monotonicity; constant preservation; aligned-jump one-step means (1, 0.25)/(0.875, 0.375); one-step mass = boundary net flux; reference self-checks; CFL refusal).
- Delivered `src/burgers_references.py` (S bisection + primitive, J clip, R even primitive) and `src/burgers_diagnostics.py` (L1, mass budget, TV, Kruzhkov entropy, shock metrics).
- **H1** smooth baseline run through all three schemes (errors at T: FTCS 9.5×10⁻⁵, CN 1.9×10⁻⁴, BE 4.7×10⁻⁴ in $L^2_h$).
- **H3a/H3b falsification experiments recorded**: FTCS m = 63 alternates and grows at r = 0.51 (×2.14 over 20 steps) while m = 1 decays; CN bounded alternating decay at r = 5 (|G| = 0.818); FTCS impulse goes negative in one step at r = 0.50060336 (centre −1.206720×10⁻³, matching hand value); BE positivity confirmed.

## End of Week 12 — separated refinements, diagnostics, timing

- **H2a** (N = 16 fixed, M = 64…1024): time orders FTCS 1.000, BE 1.000, CN 2.000 — all inside pre-registered bands; spatial plateau 7.56×10⁻⁴ located via the continuous-exact error.
- **H2b** (M = 32768 fixed, N = 8…64): spatial orders ≈ 2.0 for all schemes; worst $E_{time}/E_{space}$ = 4.7 % ≤ 5 % rule — flagged N = 64 as nearly exhausting the bound (limitation).
- **H4** matched-error fair timing: qualifying M = 2048 / 2048 / 32 (FTCS / BE / CN); median 20.4 ms / 108.2 ms / 1.92 ms with IQRs ≤ 4 %; CN ≈ 10× faster than FTCS at matched accuracy.
- **B2** S-case separated refinement: RK4 same-flux reference self-check gap ≤ 5.7×10⁻¹³ (< 1 % rule); time order ≈ 1.00, space order ≈ 0.99, contamination ≤ 3.3 %.
- **B3** shock evidence: position within 2h at all grids/times; s_fit ∈ [0.4988, 0.5038] (passes ≤ 0.02 for N ≥ 256); L1 order ≈ 1.0; nonconservative negative control freezes the shock at x = 0 (deviation 0.2), labelled separately.
- **B4** R-case: both fluxes select the rarefaction fan; every-step audits on S/J/R pass — mass residual ≤ 2.3×10⁻¹⁶, TV non-increasing, max positive entropy residual ≤ 2.8×10⁻¹⁶ (threshold 10⁻¹¹).
- **B5** matched-accuracy timing: pre-registered candidates confirmed (Godunov 64/128/256, GLF 256/512/1024 for τ = 0.012/0.006/0.003); GLF ≈ 4–5× slower at matched τ, IQR ≤ 3 %.
- Cross-checked my whole suite against the team algorithm package (`docs/crosscheck_vs_algorithm_part.md`): all error tables identical to ~10 significant digits; the only decision-relevant difference is the implicit-solve backend (their LAPACK vs my Thomas), which flips the BE-vs-FTCS cost ordering — documented for the report.
- Verification report section drafted (`docs/verification_report_role5.md`, now Parts A heat + B Burgers); peer review of Roles 2–3 sections scheduled.
- Unexpected finding logged and kept: at r = 5, round-off seeds the m = 63 mode so even a pure m = 1 datum blows up (fuse at step 18).

## Week 13 — presentation & clean-room reproduction

- Reproduction route frozen: `python -m pytest tests/ -q` then `python run_all.py all`; all CSVs carry case_id, actual dt/r, code version, status.
- Handed the verification suite to the second team member for clean-room reproduction (fresh environment, single command) and cross-checked regenerated CSVs/figures against `results/`.
- Viva prep: rehearsed explaining the CN update formula, the Pathway-2 justification, the H2a convergence table, the H3a bounded-oscillation diagnostic, and the timing limitation.
