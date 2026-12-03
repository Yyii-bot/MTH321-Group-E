# Cross-Check: Verification Suite (Role 5) vs Team Algorithm Package

**Author:** Rong Yin (Verification lead) · **Date:** 2026-12-03
**Compared against:** team algorithm-implementation package `Project3.zip`
(heat.py, heat_references.py, common.py, configs.json; results/data/*.csv).
**Scope:** heat-equation baseline H1–H4 only; the team package's Burgers
B1–B5 and extension scripts are outside my verification share.

## Verdict

The two independently written implementations produce **numerically identical
results** (error values agree to ~10+ significant digits). No contradiction
affects any claim. One difference changes the *secondary* timing conclusion
and must be handled in the team report: the implicit-solve backend.

## 1. Fully consistent (mutual independent verification succeeded)

| Item | Team package | This suite | Match |
|---|---|---|---|
| Notation | N intervals, N−1 interior, h=1/N | identical | ✅ |
| Exact references | continuous e^{−(mπ)²t}; semi-discrete wavenumber 2N·sin(mπ/2N) | algebraically identical λ_h | ✅ |
| L²_h norm | ‖e‖₂/√N | √(h·Σe²) — identical since h=1/N | ✅ |
| H1 errors at T | FTCS 9.5e-5 / BE 4.72e-4 / CN 1.89e-4 | identical digits | ✅ |
| H2a time orders | 1.00044 / 0.99956 / 2.00000 | identical digits | ✅ |
| H2b space orders | 2.052 / 1.951 / 2.000 (fine end) | identical digits | ✅ |
| H2b contamination | worst E_time/E_space = 4.686 % | identical | ✅ |
| H3b impulse centre | FTCS r≈0.5006: −0.001207; CN r=10: −0.5636 | identical | ✅ |
| H4 errors & qualifying M | M = 2048/2048/32; e.g. FTCS total 4.3868459573e-05 | identical to shown precision | ✅ |
| Safety fuses | r ≤ 1/2 gate + 1e6 amplitude cap | identical design | ✅ |
| Timing protocol | 7 interleaved reps, calibrated batches ≥ 0.1 s, solver-only region | same protocol | ✅ |

## 2. Differences that matter

### 2.1 Implicit-solve backend flips the BE-vs-FTCS cost ordering (H4)

| | FTCS (M=2048) | BE (M=2048) | CN (M=32) |
|---|---|---|---|
| Team (LAPACK `dpttrf/dpttrs`, Py 3.14) | 5.74 ms | **1.98 ms — faster than FTCS** | 0.143 ms |
| This suite (self-written pure-Python Thomas, Py 3.12) | 20.4 ms | **108.2 ms — 5× slower than FTCS** | 1.92 ms |

- The headline conclusion **"CN is an order of magnitude faster at matched
  accuracy" holds in both** and is therefore backend-robust.
- The *secondary* ordering BE vs FTCS depends on the linear-algebra backend.
- **Recommendation for the team report:** use the team package's LAPACK timing
  table as the primary H4 evidence and declare the backend; cite this suite's
  run as a robustness check. Do not mix absolute times from both packages in
  one table; environments differ (Python 3.14.6 vs 3.12.14, possibly hardware).
- Error values are backend-independent (confirmed identical), so the
  accuracy half of H4 can quote either package.
- **Status: recommendation implemented.** This suite's report (§H4) now uses
  the team LAPACK table as the primary timing evidence with the backend
  declared, demotes the Thomas numbers to a robustness footnote, and adds
  experiment **H4b** (`experiments/run_H4_backend.py`): this suite now also
  ships a declared LAPACK backend (equivalence to Thomas certified to
  < 10⁻¹² by a unit test), and the H4b per-step scan at N = 64/256/1024
  reproduces the flip in one codebase — BE-LAPACK ≈ 0.78–1.17× FTCS per step
  vs BE-Thomas 5.4–57× — and shows the ratios converging to the flop model
  (BE ≈ 5n, CN ≈ 8n, FTCS ≈ 4n per step) as N grows. The flip is overhead,
  not algorithm.

### 2.2 H3b high-mode sub-check exists only in the team package

Their `experiment_h3` additionally steps the highest mode (m = N−1) once and
records `mode_flips` / `measured_high_mode_g`, confirming CN at r = 0.75 flips
the high mode (−0.1988) while the impulse stays non-negative — the "sign flip
without positivity loss" decoupling. My H3b covers only the impulse; my sign
evidence lives in unit test 3 (odd/even parity) and H3a. If the report cites
H3b mode-flip numbers, the source is the team package; my ICS does not claim
that item.

### 2.3 Blow-up record field names differ

Team: `stopped_at`, status `cap_exceeded`/`nonfinite`, plus a stored
last-valid snapshot. Mine: `stop_step`, status `blowup`/`nan`. Same
information; align field names before merging CSVs or cross-running
reproduction scripts.

## 3. Immaterial differences

- Team H2 tables report both L²_h and L∞ orders; mine report L²_h only
  (a strict subset — no conflict).
- Different Python environments (3.14.6 venv vs 3.12.14): affects absolute
  timings only, as expected.
- Team package stores per-step profiles for H1; mine stores the error table
  and renders the figure. Complementary.

## 4. Evidence location

- Their data: `refs/team_algorithm/Project3/results/data/heat_*.csv` and
  `results/acceptance.csv` (all heat checks PASS).
- My data: `results/H1_errors.csv` … `results/H4_timing.csv`.
- Comparison performed 2026-12-03 by reading both CSV sets; no re-computation
  of their package was needed since published CSVs were available.
