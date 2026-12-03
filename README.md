# Project 3 — 1-D Heat Equation: Verification Suite (Role 5 Share)

**Owner of this package:** Rong Yin — Testing and validation (role card: *Verification lead*)
**Code version:** `role5-verification-1.2` (adds the Burgers B1–B5 share, the
declared LAPACK backend option, and the H4b backend diagnostic)
**Problem 1 (baseline):** $u_t = \kappa u_{xx}$ on $0<x<1$, $\kappa = 1$, homogeneous Dirichlet
boundary $u(0,t)=u(1,t)=0$, smooth datum $u(x,0)=\sin(\pi x)$; schemes FTCS / BE / CN.
**Problem 2 (extension, ⋆⋆⋆):** inviscid Burgers $u_t + f(u)_x = 0$, $f=u^2/2$,
conservative finite volumes with Godunov and global Lax–Friedrichs (GLF) fluxes;
benchmarks S (smooth periodic), J (single shock), R (transonic rarefaction).

This package is the verification share of the team repository. Its job is to answer
the project's driving question — *is the computed evolution trustworthy, rather than
merely plausible-looking?* — with a reproducible evidence chain:

1. independent reference solutions (continuous, semi-discrete, dual-mode);
2. explicit norms and diagnostics (error ≠ algebraic residual ≠ truncation error);
3. a mandatory unit-test gate that must pass before any experiment runs;
4. pre-registered acceptance thresholds for experiments H1–H4, fixed before any run;
5. one-command reproduction of every table and figure.

Solver derivation and stability proofs live in the theory lead's share; solver
implementation policy in the implementation lead's share. The solvers in
`src/heat.py` are included here so the verification suite runs standalone.

---

## 1. Notation lock (read first)

- $N$ = number of spatial **intervals**; $h = 1/N$; interior unknowns
  $U_1,\dots,U_{N-1}$ at $x_i = ih$. Endpoints are implicitly zero, never stored.
  This differs from the Problem Pack's "$N$ interior nodes" convention; every
  spectral formula here uses our convention ($\theta_m = m\pi/N$).
- $r = \kappa\Delta t/h^2$. FTCS is refused for $r > 1/2$ unless the caller passes
  `allow_unstable=True` with an explicit experiment label (the H3 stress tests do).
- Errors are measured on interior nodes:
  $L^\infty(e) = \max_i |e_i|$,  $L^2_h(e) = \big(h\sum_i e_i^2\big)^{1/2}$.
- The algebraic quality of implicit solves is measured separately by the relative
  backward residual $\rho = \|AU-b\|_\infty/(\|A\|_\infty\|U\|_\infty+\|b\|_\infty)$.

## 2. Repository layout

```
Project 3/
├── src/
│   ├── heat.py          Solvers under test: apply_D, step_ftcs/be/cn, run_heat.
│   │                    Implicit tridiagonal backend is DECLARED and swappable:
│   │                    own Thomas factor/solve (default; factored once per r,
│   │                    reused every step) or LAPACK dpttrf/dpttrs via scipy
│   │                    (backend="lapack"); equivalence guarded by a unit test.
│   │                    Config validation, FTCS r<=1/2 fuse,
│   │                    1e6 amplitude / NaN safety stop with stop-step record.
│   ├── references.py    Independent exact references: exact_continuous,
│   │                    exact_semidiscrete, lambda_h, sine_mode, dual-mode datum.
│   │                    Imports no solver code. self_check() guarded by a test.
│   ├── diagnostics.py   norm_linf, norm_l2_h, rel_l2_h, backward_residual,
│   │                    modal_projection, amplification_theory.
│   ├── timing.py        Fair-timing protocol shared by H4 and B5:
│   │                    warm-up, >=7 interleaved reps, batching of sub-0.1 s runs,
│   │                    solver-only timed region, median + IQR, environment dump.
│   ├── burgers.py       FV solvers under test: grid, exact initial cell means,
│   │                    periodic/ghost boundaries, flux_godunov, flux_global_lf,
│   │                    conservative synchronous FE update, CFL lambda*A<=0.5 gate,
│   │                    RK4 reference integrator and nonconservative negative
│   │                    control (both strictly labelled is_ref / is_control).
│   ├── burgers_references.py   Independent exact cell averages: S via bisection
│   │                    of the characteristic map + primitive P(xi,t);
│   │                    J via clip((x_s - x_left)/h,0,1); R via even primitive.
│   │                    self_check() guarded by a test.
│   └── burgers_diagnostics.py  L1, mass budget, extrema, TV (periodic wrap /
│                        ghost end jumps), Kruzhkov discrete entropy residuals,
│                        shock location/thickness with unique-crossing flags.
├── experiments/                    ONE SCRIPT PER TASK — each file header states
│   │                               its purpose, config, reference object,
│   │                               acceptance criteria and outputs:
│   ├── run_H1.py                Smooth baseline run-through (profiles + errors).
│   ├── run_H2a.py               Separated TIME refinement (semi-discrete ref).
│   ├── run_H2b.py               Separated SPACE refinement (error split, 5% rule).
│   ├── run_H3a.py               High-frequency stability boundary / CN oscillation.
│   ├── run_H3b.py               Discrete-impulse positivity, single step.
│   ├── run_H4.py                Matched-error fair timing (search + timing).
│   ├── run_H4_backend.py        H4b diagnostic: per-step cost vs N for FTCS /
│   │                            BE-Thomas / BE-LAPACK / CN-LAPACK; explains why
│   │                            the BE-vs-FTCS ordering is backend-dependent.
│   ├── run_B1.py                Burgers gate: flux branches, constants, one step.
│   ├── run_B2.py                Smooth S-case baseline + separated refinement.
│   ├── run_B3.py                Shock speed/thickness/L1 + frozen-jump control.
│   ├── run_B4.py                Rarefaction + mass/TV/entropy audits, every step.
│   ├── run_B5.py                Matched-accuracy fair timing (J case).
│   └── _common.py               Shared helpers only (config, paths, CSV stamp).
├── tests/
│   ├── test_heat_verification.py     Heat gate: 4 mandatory groups + backend
│   │                                 equivalence (15 tests).
│   └── test_burgers_verification.py  Burgers B1 gate (11 tests).
├── configs/
│   ├── heat_verification.json        Pre-registered heat parameters & tolerances.
│   └── burgers_verification.json     Pre-registered Burgers parameters & tolerances.
├── results/                        Raw CSVs, H4 environment JSON, figures/.
│   └── figures/                    One figure set per experiment.
├── docs/
│   ├── verification_report_role5.md   Full verification report (H1–H4).
│   ├── ICS_RongYin.md                 Individual Contribution Statement.
│   └── weekly_milestones_RongYin.md   Week 10–13 milestone entries.
├── run_all.py                      Thin dispatcher: one-command reproduction.
└── README.md                       This file.
```

## 3. Requirements and installation

- Python ≥ 3.10 (tested on 3.12.14, Windows 11, Intel64, float64)
- Packages: `numpy` (2.4.4), `pandas`, `matplotlib`, `scipy` (1.18.1 — LAPACK
  backend + environment version stamp), `pytest`

```bash
pip install numpy pandas matplotlib scipy pytest
```

No other dependencies; no network access needed at run time.

## 4. Quick start / one-command reproduction

```bash
# 1. Mandatory unit-test gate (must be green before any experiment)
python -m pytest tests/ -q        # expected: 26 passed (15 heat + 11 Burgers)

# 2. Full verification suite (dispatcher calls every task script)
python run_all.py all             # runs H1..H4, H4b and B1..B5

# 3. A subset, or one task script standalone
python run_all.py h1 h3b b3
python experiments/run_B3.py      # each task runs on its own, too
```

Runtime: a few minutes (H2b's M = 32768 fixed-step runs and the H4 timing
repetitions dominate). Everything lands in `results/` — CSVs record `case_id`,
actual `dt`/`r`, `code_version`, UTC run stamp and run status.

## 5. The unit-test gate (details)

All heat groups must pass before H1–H4 are run (course rule; enforced by us, not
by the harness):

| # | Group | What is checked |
|---|---|---|
| 1 | Boundary & zero solution | Zero datum stays zero under all three schemes; endpoints implicitly zero; N = 2 single steps match hand values 1 − 2r, 1/(1 + 2r), (1 − r)/(1 + r); N = 4 single steps match an independent dense solve to 10⁻¹⁴ |
| 2 | Tridiagonal solve | Backward residual ρ ≤ 10⁻¹² for N ∈ {2, 4, 33, 64}, r ∈ {0.1, 0.5, 5}; cross-checked against dense `numpy.linalg.solve` |
| 3 | Modal amplification | N = 32, m ∈ {1, 31}, r = 0.4: measured G within 10⁻¹⁰ of theory (1 − q, 1/(1 + q), (1 − q/2)/(1 + q/2)); odd/even step sign parity |
| 4 | Norm self-checks | A field against itself gives exactly zero; constant error vector matches hand-computed L∞ and L²_h; reference `self_check()` bounds |
| 5 | Backend equivalence | LAPACK backend (`dpttrf`/`dpttrs`) reproduces the own-Thomas solution to < 10⁻¹² on identical BE/CN problems |

**Burgers gate (B1, 11 tests)** — `tests/test_burgers_verification.py`:
flux branch hand values F_G(1,0) = 0.5, F_G(1,−1) = 0.5, F_G(−1,1) = 0,
F_G(−1,−0.5) = 0.125, F_LF(−1,1; A=1) = −0.5; consistency scatter
F(a,a) = a²/2 and monotonicity (∂_a F ≥ 0, ∂_b F ≤ 0); constant preservation
(periodic and ghost-matched); aligned 1→0 jump at λ = 0.5: neighbour means
(1, 0.25) Godunov / (0.875, 0.375) GLF; one-step mass = boundary net flux;
reference self-checks (t = 0 integrals < 10⁻¹⁴, periodic mass drift < 10⁻¹³,
bisection residual < 10⁻¹²); CFL λA > 0.5 refused.

## 6. Experiments H1–H4: design, thresholds, expected results

All thresholds below were fixed in `configs/heat_verification.json` **before** any
experiment ran (pre-registration; see report §1.4). Pass/fail is computed by the
script, not judged by eye afterwards. Each experiment ID maps to exactly one task
script: H1 → `experiments/run_H1.py`, H2a → `run_H2a.py`, H2b → `run_H2b.py`,
H3a → `run_H3a.py`, H3b → `run_H3b.py`, H4 → `run_H4.py`.

| ID | Design | Reference object | Pre-registered acceptance | Our result |
|---|---|---|---|---|
| H1 | N = 32, M = 256, T = 1/16 (r = 0.25), sin(πx) | continuous exact | profiles + error table at 0, T/2, T | L²_h at T: FTCS 9.5e-5, BE 4.7e-4, CN 1.9e-4 |
| H2a | N = 16 fixed; M = 64…1024 (r: 1/4 → 1/64) | **same-grid semi-discrete exact** (main); continuous error recorded for the plateau | fine-end order p ∈ [0.9, 1.1] (FTCS/BE), [1.9, 2.1] (CN) | 1.000 / 1.000 / 2.000 — PASS |
| H2b | M = 32768 fixed; N = 8, 16, 32, 64 | continuous exact + semi-discrete split of E_space / E_time | E_time/E_space ≤ 5 %; fine-end p ∈ [1.85, 2.15] | p ≈ 2.0 all schemes; worst ratio 4.7 % — PASS |
| H3a | N = 64; modes 1/32/63; r ∈ {0.49, 0.51, 5}; 20 steps; per-step modal projection | theoretical G(q) per scheme; semi-discrete e^(−q) baseline | r = 0.51: m = 1 decays, m = 63 alternates & grows; r = 5, m = 63: BE damps hard, CN alternately *decays* | all confirmed; FTCS r = 5 fuse at step 5 (m = 63) |
| H3b | N = 32; centre impulse; ONE step | hand values (e.g. centre = 1 − 2r) | FTCS r ≈ 0.5006 → centre ≈ −1.2e-3; BE ≥ 0; CN ≥ 0 at 0.75, negative at 10 | −1.206720e-3 exact match; all confirmed |
| H4 | N = 64, T = 1/16, dual-mode datum; M doubled from 2048/2048/32 until tolerances met | continuous + semi-discrete (components reported separately) | max rel. L²_h ≤ 5e-4 at T/4, T/2, T; each component ≤ 2.5e-4; ≥ 7 interleaved timing reps | M = 2048 / 2048 / 32 (backend-independent); primary timing (team package, LAPACK backend): 5.74 / 1.98 / **0.143** ms; my Thomas cross-check 20.4 / 108.2 / 1.92 ms — CN fastest on both backends |
| H4b | per-step cost vs N ∈ {64, 256, 1024}, M = 2000, r = 0.25; FTCS / BE-Thomas / BE-LAPACK / CN-LAPACK | flop model: BE ≈ 5n, CN ≈ 8n, FTCS ≈ 4n per step (factorization amortized) | diagnostic only — explains backend sensitivity of H4's runner-up | BE-LAPACK ≈ 0.78–1.17× FTCS; BE-Thomas 5.4–57× FTCS; ratios approach the flop model at N = 1024 |
| B1 | flux branches, constants, one-step jump (see §5 gate) | hand values | exact match | ALL PASS |
| B2 | S case; time: N=64, M=64…1024; space: N=64…512, M=8N | time: same-flux RK4 at 16N (gap < 1 % of min time error); space: exact characteristic cell means | E_time/E_space ≤ 5 %; fine-end p ∈ [0.85, 1.15] | ratio ≤ 3.3 %; p_time ≈ 1.00, p_space ≈ 0.99 both fluxes — PASS |
| B3 | J case; N = 64…512, M = 4⌈0.1N⌉; four times | exact shock cell means; s = 0.5 from RH | \|x_h − x_s\| ≤ 2h; N ≥ 256: \|s_fit − 0.5\| ≤ 0.02; finest L1 < coarsest | s_fit = 0.4988–0.5038; L1 order ≈ 1.0 both fluxes; control frozen at 0 (dev. 0.2) — PASS |
| B4 | R case, same grids; ramp probes at x = −0.2, 0, 0.2; per-step audits S/J/R | even-primitive exact means; Kruzhkov residual | entropy residual ≤ 1e-11; mass budget ≤ 1e-11·scale; TV/extrema excess ≤ 1e-11·scale | entropy ≤ 2.8e-16; mass ≤ 2.3e-16; TV non-increasing — PASS |
| B5 | J case; τ ∈ {0.012, 0.006, 0.003}; N scan 64…1024 | exact cell means | first passing grid; ≥ 7 interleaved timing reps | Godunov 64/128/256, GLF 256/512/1024 (pre-registered candidates confirmed); GLF ≈ 4–5× slower at matched τ |

**Key findings** (full discussion: `docs/verification_report_role5.md`):

- The FTCS stability boundary is the *spectral* one: at r = 0.51 the lowest mode
  still decays (a sine-datum-only test would call 0.51 "stable"), while mode 63
  grows with alternating sign exactly at the theoretical rate.
- CN's large-r oscillation is a bounded defect (|G| = 0.818 at r = 5, m = 63),
  not an instability.
- Positivity is lost *before* instability is visible: one FTCS step at
  r = 0.50060336 already produces a negative centre value.
- At r = 5, round-off seeds mode 63, so even a pure mode-1 datum blows up
  (fuse at step 18) — kept in the data, explained in the report.
- At matched accuracy, CN needs 64× fewer steps than FTCS/BE (M = 32 vs 2048)
  and is the cheapest scheme under both implicit-solve backends: 40×/14×
  faster than FTCS/BE with LAPACK (team primary table), 10×/56× with my
  pure-Python Thomas. The BE-vs-FTCS runner-up ordering flips with the
  backend (H4b shows small-N timings are call-overhead dominated and the
  flop-model ratios only emerge near N = 1024), so the team report quotes
  the LAPACK table with its backend declared.
- FTCS's small total error at r = 0.125 is a space/time cancellation
  artefact and is disclosed as such.
- Burgers: Godunov reaches each B5 accuracy target on a 4× coarser grid than
  GLF (64/128/256 vs 256/512/1024) and is ≈ 4–5× cheaper in wall time at
  matched accuracy; both fluxes satisfy conservation (mass budget ~ 10⁻¹⁶),
  TVD and the discrete entropy inequality (max positive residual ~ 10⁻¹⁶,
  threshold 10⁻¹¹), and both select the rarefaction fan over the stationary
  expansion shock in the R case. The nonconservative control freezes the
  shock at x = 0 (deviation 0.2), confirming that conservation form is what
  produces the correct Rankine–Hugoniot speed.

## 7. Fair-timing protocol (H4 and B5)

Implemented in `src/timing.py`:

- same machine, float64, single thread configuration, same code version;
- warm-up runs, then ≥ 7 **interleaved** repetitions (round-robin across schemes
  so machine drift hits all methods equally);
- runs shorter than 0.1 s are batched to ≥ 0.1 s and divided by the batch size;
- timed region: solver initialisation, one tridiagonal factorisation + reuse,
  boundary updates, time marching, required snapshots. Reference solutions,
  plotting, auditing and file I/O are excluded;
- raw per-rep times, median and IQR are all saved (`results/H4_timing.csv`),
  plus an environment stamp (`results/H4_environment.json`).

## 8. Library boundary (Brief hard requirement)

- **Self-written:** all discrete operators, time steppers, boundary handling,
  the Thomas tridiagonal factor/solve, both Burgers numerical fluxes, the RK4
  reference integrator, all reference solutions, diagnostics, timing.
- **numpy:** array arithmetic of updates we derived (normal practice).
- **scipy:** provides the optional declared LAPACK backend (`dpttrf`/`dpttrs`)
  and stamps the version in the environment record.
- **Implicit tridiagonal backend (checklist-mandated declaration):** this
  package defaults to our OWN Thomas algorithm — routine `thomas_factor` /
  `thomas_solve` in `src/heat.py`, no parameters, direct solve (no tolerance
  involved) — and additionally offers a declared LAPACK backend
  (`scipy.linalg.lapack.dpttrf`/`dpttrs`, also direct, no tolerance) via
  `run_heat(..., backend="lapack")`. Unit test 5 certifies the two backends
  agree to < 10⁻¹², and Thomas itself is certified by unit test 2
  (ρ ≤ 10⁻¹², dense cross-check), orders of magnitude below the smallest PDE
  error we report (≈ 10⁻⁶). The matrices are strictly diagonally dominant
  (BE: diag 1 + 2r, off −r; CN LHS: diag 1 + r, off −r/2), so unpivoted
  Thomas elimination is stable here. The team's main implementation package
  calls LAPACK the same way; both choices are checklist-compliant and were
  cross-verified to produce identical error tables (see
  `docs/crosscheck_vs_algorithm_part.md`). Only H4 wall-clock times are
  backend-sensitive (BE per step is ~0.8–1.2× FTCS with LAPACK but 5–57×
  with a pure-Python Thomas loop), which is why the H4 primary timing table
  quotes the team package's LAPACK dataset with its backend declared, and
  experiment H4b documents the overhead-vs-flops crossover behind the flip.

## 9. Clean-room reproduction (Week 13 protocol)

For the second team member reproducing this on a fresh machine:

1. Unpack the archive; `cd` into the project root.
2. `pip install numpy pandas matplotlib scipy pytest`
3. `python -m pytest tests/ -q` → expect `26 passed` (15 heat + 11 Burgers).
4. `python run_all.py all` → expect twelve `H../B. done` lines and
   `ALL REQUESTED EXPERIMENTS FINISHED`.
5. Cross-check `results/*.csv` against the shipped copies. **Numbers must match
   to round-off except** `run_utc`, raw/median/IQR timings in `H4_timing.csv`,
   `H4_backend.csv` and `B5_selected.csv` (machine- and backend-dependent),
   and any `blowup` stop step,
   which is stable here but is a round-off-fed quantity in principle.
6. Figures regenerate in `results/figures/`.

## 10. Troubleshooting

- **`ValueError: FTCS safety fuse ...`** — you ran FTCS with r > 1/2 outside a
  labelled stress experiment. Pass `allow_unstable=True, exp_label="..."`.
- **`ValueError: CFL violated ...`** — Burgers runs require λA ≤ 0.5; choose
  M from the locked rule M = 4⌈0.1N⌉ (J/R) or M = 8N (S).
- **`ArithmeticError: characteristic root not bracketed`** — the S reference
  is only valid before breaking (t < 1/(0.4π) ≈ 0.796); do not call it later.
- **`config check: interior array length must be N-1`** — heat `U0` must
  contain the N − 1 interior values; endpoints are implicit.
- **Timings differ from the report** — expected across machines; compare
  ratios and IQRs, not absolute milliseconds.
- **H3a FTCS r = 5 rows stop early** — that is the 10⁶ amplitude fuse working
  as designed; `status`/`stop_step` columns document it.

## 11. Known limitations (verification-owned)

1. Single-machine, single-thread timings; ratio conclusions only. Small-grid
   (N = 64) per-step times are dominated by fixed call overheads — H4b shows
   the asymptotic flop ratios (implicit ≈ 1.25–2× explicit per step) only
   emerge near N = 1024, so small-grid ratios must not be extrapolated. The
   backend-independent H4 headline is the qualifying step counts 2048/2048/32.
2. H1/H2/H4 use eigenmode data of the discrete operator; non-modal smooth data
   would add a projection error we did not quantify.
3. The 5 % contamination rule in H2b is nearly exhausted at N = 64 (4.7 %);
   finer grids need larger M.
4. The semi-discrete reference shares the spatial discretisation by design;
   only the continuous reference is fully independent.
5. Burgers: first-order FV only; the S reference is pre-breaking only
   (T = 1/4 < 0.796); B3 single-time L1 values wiggle with the shock's
   in-cell phase (we report the four-time maximum and trends, not single
   values); the R-case L1 order ≈ 0.7–0.8 reflects the fan's kink, not a bug;
   shock position is measured by the 0.5-crossing rule, so position claims
   inherit its grid-phase sensitivity within the pre-registered 2h band.
