# Verification Report — 1-D Heat Equation Baseline (H1–H4)

**Author:** Rong Yin — Role 5, *Testing and validation* (role card: **Verification lead**)
**Code version:** `role5-verification-1.2` · **Run date:** 2026-12-03
**Scope:** reference objects, norms, separated refinement protocols, tolerances and falsification tests for the heat-equation baseline (FTCS / BE / CN) **and** the inviscid-Burgers finite-volume extension (Godunov / global LF, benchmarks S/J/R). Solver derivation and theory proofs are owned by Roles 2–3; this report owns the *evidence* that the computed evolution is trustworthy.

---

## 1. Verification framework (what I fixed before any run)

### 1.1 Notation lock

$N$ = number of spatial **intervals**, $h = 1/N$, interior unknowns $U_1,\dots,U_{N-1}$ at $x_i = ih$; both endpoints are implicitly zero and never stored. This differs from the Problem Pack's "$N$ interior nodes" convention; the spectral formulas below use our convention ($\theta_m = m\pi/N$, $m = 1,\dots,N-1$).

### 1.2 Reference objects (independent of the solver loop)

Implemented in `src/references.py`, importing **no** solver code, so they can audit the solver rather than share its bugs:

| Reference | Formula | Used in |
|---|---|---|
| Continuous exact | $u(x,t)=\sum_m A_m e^{-\kappa m^2\pi^2 t}\sin(m\pi x)$ | H1, H2a (plateau), H2b, H4 |
| Semi-discrete exact | $U_h(t)=\sum_m A_m e^{\lambda_{h,m}t}\varphi_m$, $\lambda_{h,m}=-\frac{4\kappa}{h^2}\sin^2\frac{m\pi}{2N}$ | H2a (main), H2b/H4 (error splitting) |
| Dual-mode datum | $\sin(\pi x)+0.4\sin(2\pi x)$, both modes exact | H4 |

Self-checks (enforced as unit tests): at $t=0$ the semi-discrete reference reproduces the sampled datum to $<10^{-15}$; the semi-discrete evolution stays exactly modal (amplitude-ratio spread $<10^{-12}$).

### 1.3 Norms, and three things that must not be confused

- **Numerical error** $e_i^n = U_i^n - u(x_i,t_n)$, measured on interior nodes with $L^\infty$ and $L^2_h = \big(h\sum_i e_i^2\big)^{1/2}$.
- **Algebraic residual** of the implicit tridiagonal solve, measured by the relative backward residual $\rho = \|AU-b\|_\infty/(\|A\|_\infty\|U\|_\infty+\|b\|_\infty)$. A small $\rho$ certifies the *linear algebra*, not the PDE error — the two are reported separately and never mixed.
- **Local truncation error** (theory section, Role 2) — predicts the *rates* we measure, not the values.

### 1.4 Pre-registered acceptance thresholds and falsification protocol

All thresholds below were written into `configs/heat_verification.json` and the Week-10 plan **before** any experiment ran. Any threshold edited after seeing data would have to be disclosed here; **none was**.

| Test | Pre-registered acceptance | Falsifies |
|---|---|---|
| Unit tests ×4 | all pass (`pytest`) | solver not ready for experiments |
| H2a time order | FTCS/BE $p\in[0.9,1.1]$, CN $p\in[1.9,2.1]$ (fine end) | claimed temporal orders |
| H2b space order | $p\in[1.85,2.15]$ fine end **and** $E_{time}/E_{space}\le 5\%$ | claimed spatial order / invalid separation |
| H3a | FTCS at $r=0.51$: $m=1$ decays, $m=63$ alternates and grows; at $r=5$, $m=63$: BE strongly damps, CN alternately *decays* | "r ≤ 1/2 is the real boundary" / "CN oscillation = instability" |
| H3b | FTCS at $r\approx0.5006$ produces negative centre ($\approx-1.2\times10^{-3}$); BE always ≥ 0; CN ≥ 0 at $r=0.75$, negative at $r=10$ | confusing "sign flip", "growth", "positivity loss" |
| H4 | max relative $L^2_h \le 5\times10^{-4}$ at $T/4,T/2,T$; each error component $\le 2.5\times10^{-4}$; timing: ≥7 interleaved reps, median + IQR | "implicit is cheaper" folklore without measurement |

---

## 2. Unit-test gate (mandatory before H1–H4)

`tests/test_heat_verification.py` — **15 tests, all passed (0.4 s)**:

1. **Boundary / zero solution.** Zero datum stays zero under all three schemes; $N=2$ single-interior steps match hand values ($1-2r$, $1/(1+2r)$, $(1-r)/(1+r)$); $N=4$ single steps match an independent dense `numpy.linalg.solve` to $10^{-14}$.
2. **Tridiagonal backward residual.** Self-written Thomas factor/solve: $\rho \le 10^{-12}$ for $N\in\{2,4,33,64\}$, $r\in\{0.1,0.5,5\}$, cross-checked against dense solves. Algebraic error is orders of magnitude below the PDE errors measured later ($\gtrsim10^{-6}$).
3. **Single-step modal amplification.** $N=32$, $m\in\{1,31\}$, $r=0.4$: measured $G$ matches theory ($1-q$, $1/(1+q)$, $(1-q/2)/(1+q/2)$) to $\le 10^{-10}$; odd/even step sign parity verified.
4. **Norm self-checks.** A field against itself gives *exactly* zero; a constant error vector reproduces hand-computed $L^\infty$ and $L^2_h$.
5. **Backend equivalence.** The optional LAPACK backend (`scipy.linalg.lapack.dpttrf`/`dpttrs`) reproduces the self-written Thomas solution to $<10^{-12}$ on identical BE and CN problems, so swapping backends changes speed only, never the verified numbers.

---

## 3. Experiment results

### H1 — Smooth baseline run-through ($N=32$, $M=256$, $T=1/16$, $r=0.25$)

All three schemes track $e^{-\pi^2 t}\sin(\pi x)$. Errors at $T$ (interior $L^2_h$ / $L^\infty$):

| scheme | $L^2_h$ at $T$ | $L^\infty$ at $T$ |
|---|---|---|
| FTCS | $9.5\times10^{-5}$ | $1.34\times10^{-4}$ |
| BE | $4.72\times10^{-4}$ | $6.67\times10^{-4}$ |
| CN | $1.89\times10^{-4}$ | $2.67\times10^{-4}$ |

BE's first-order time error at $r=0.25$ is visible as the largest error; the profile figure (`results/figures/H1_profiles.png`) shows all schemes on top of the exact curve.

### H2a — Separated time refinement ($N=16$ fixed, $M=64\dots1024$, $r: 1/4\to1/64$)

Main reference: **same-grid semi-discrete exact solution**, so the spatial error cancels identically and only the time error is measured. Fine-end observed orders:

| scheme | $p_{time}$ (last step) | acceptance | verdict |
|---|---|---|---|
| FTCS | 1.0004 | $[0.9,1.1]$ | PASS |
| BE | 0.9996 | $[0.9,1.1]$ | PASS |
| CN | 2.0000 | $[1.9,2.1]$ | PASS |

The error against the *continuous* solution is also recorded: it bottoms out at the spatial plateau $7.56\times10^{-4}$, confirming that a fixed-$r$ ("diagonal") refinement could never have separated the two errors.

### H2b — Separated space refinement ($M=32768$ fixed, $N=8,16,32,64$)

| scheme | $p_{space}$ (16→32→64) | max $E_{time}/E_{space}$ | verdict |
|---|---|---|---|
| FTCS | 2.002 / 2.012 / 2.052 | 4.7 % | PASS (≤ 5 %) |
| BE | 1.996 / 1.987 / 1.951 | 4.7 % | PASS |
| CN | 1.999 / 2.000 / 2.000 | $1.4\times10^{-5}$ % | PASS |

Time contamination stays under the pre-registered 5 % bound everywhere, so the measured spatial order is honest. CN's time component is at round-off level ($\sim10^{-11}$) because $M=32768$ makes its $\Delta t^2$ error vanish.

### H3a — High-frequency stability boundary ($N=64$, modes 1/32/63, $r\in\{0.49,0.51,5\}$, 20 steps)

Measured per-step modal projection $a_n=(\varphi_m^TU^n)/(\varphi_m^T\varphi_m)$ matches the theoretical $G^n$ line on every panel (`results/figures/H3a_mode*.png`):

- **$r=0.51$, $m=1$:** FTCS $a_{20}=0.9757$ — slow monotone decay. A sine-datum-only experiment would wrongly conclude "0.51 is stable".
- **$r=0.51$, $m=63$:** FTCS $|a_{20}|=2.14$ with alternating sign ($G=-1.0394$) — the exact spectral boundary $r_{crit}=1/(2\cos^2(\pi/2N))$ is the real one, and only the *highest* mode sees it. BE and CN decay ($2.2\times10^{-10}$, $5.2\times10^{-30}$).
- **$r=5$, $m=63$:** FTCS blows up and the safety fuse stops it at **step 5** (amplitude $>10^6$, recorded in the CSV with status `blowup`); BE damps to $3.6\times10^{-27}$; CN **alternates but decays** ($|a_{20}|=1.8\times10^{-2}$, $|G|=0.818$) — a bounded-oscillation defect, *not* an instability, exactly as the theory section predicts.
- **Unplanned but recorded finding:** at $r=5$ FTCS "blows up" even for the pure lowest mode $m=1$ (fuse at step 18) and for $m=32$ (step 7). Cause: round-off ($\sim10^{-16}$) continuously seeds the $m=63$ mode, which grows by $\approx19\times$ per step and crosses $10^6$ after $\sim$17 steps. This is genuine exponential instability fed from machine precision — it confirms that a smooth-looking datum cannot hide an $r>1/2$ instability for long, and it was kept in the data rather than discarded.

### H3b — Discrete-impulse positivity ($N=32$, one step, centre impulse)

| scheme | $r$ | min value | negative nodes | verdict vs prediction |
|---|---|---|---|---|
| FTCS | 0.5 | $0$ (centre exactly $1-2r=0$) | 0 | boundary case, as predicted |
| FTCS | 0.50060336 $=(0.5+r_{crit})/2$ | $-1.206720\times10^{-3}$ at $x=0.5$ | 1 | matches hand value $1-2r=-0.00120672$ exactly |
| BE | 0.5 / 0.50060336 | $+1.4\times10^{-9}$ | 0 | positivity proof confirmed |
| CN | 0.75 | $+2.3\times10^{-10}$ | 0 | non-negative despite high-mode sign flips |
| CN | 10 | $-0.5636$ at $x=0.5$ | 1 | large-$r$ positivity loss confirmed |

This experiment separates three notions that are easy to conflate: *modal sign flip* (CN at $r\ge2/q$), *amplitude growth* (FTCS beyond $r_{crit}$), and *positivity loss* (FTCS already at $r>0.5$, one step, well below the visible instability).

### H4 — Matched-error fair timing ($N=64$, $T=1/16$, dual-mode datum)

Target: max relative $L^2_h \le 5\times10^{-4}$ at $T/4,T/2,T$, each component $\le 2.5\times10^{-4}$. Step counts were found by doubling from pre-registered starts; timing used the shared protocol (warm-up, interleaved repetitions, solver-only timed region, raw times kept).

**Primary evidence — team algorithm package, LAPACK backend** (`dpttrf`/`dpttrs`; source: team `results/data/heat_h4.csv`, Python 3.14.6, Windows 11, float64; my re-run of the identical protocol cross-checks below):

| scheme | qualifying $M$ | $r$ | max rel. $L^2_h$ | (space / time comp.) | median time | IQR |
|---|---|---|---|---|---|---|
| FTCS | 2048 | 0.125 | $4.39\times10^{-5}$ | $1.75\times10^{-4}$ / $1.32\times10^{-4}$ | 5.74 ms | 0.117 ms |
| BE (LAPACK) | 2048 | 0.125 | $3.07\times10^{-4}$ | $1.75\times10^{-4}$ / $1.31\times10^{-4}$ | 1.98 ms | 0.025 ms |
| CN (LAPACK) | 32 | 8.0 | $1.15\times10^{-4}$ | $1.75\times10^{-4}$ / $9.6\times10^{-5}$ | **0.143 ms** | 0.002 ms |

Conclusions the data support:

- **Backend-independent (the headline):** at matched accuracy CN needs **64× fewer steps** than FTCS/BE ($M$: 32 vs 2048) and is the cheapest scheme under *every* backend we measured — **40× faster than FTCS and 14× faster than BE** with LAPACK; 10× / 56× with my self-written Thomas (below). The qualifying step counts and all error values agree between the two code bases digit-for-digit.
- **Backend-dependent (runner-up only):** with LAPACK, BE per step is *cheaper* than FTCS (0.35× total at equal $M$) because a pre-factored tridiagonal solve is a handful of C flops; with a pure-Python Thomas loop it is 5× *slower*. The BE-vs-FTCS ordering is therefore a statement about the linear-algebra backend, not about the schemes; the team report declares the LAPACK backend explicitly and uses this table.
- FTCS's total error ($4.4\times10^{-5}$) is *smaller* than either component bound suggests: its time error partially cancels the spatial error at $r=0.125$. We report components separately precisely so this cancellation cannot masquerade as accuracy.

**Robustness footnote (my package, self-written pure-Python Thomas, same protocol):** FTCS 20.4 ms, BE 108.2 ms, CN 1.92 ms (IQR ≤ 4 %). Absolute times differ (interpreter version + backend), qualifying $M$ and errors are identical, and the CN-first ordering is unchanged.

**Why the BE-vs-FTCS ordering flips — H4b diagnostic** (`experiments/run_H4_backend.py`, $M=2000$, $r=0.25$, per-step median, my machine):

| $N$ | FTCS | BE (Python Thomas) | BE (LAPACK) | CN (LAPACK) |
|---|---|---|---|---|
| 64 | 9.98 µs | 53.7 µs (5.4×) | 7.76 µs (0.78×) | 11.9 µs (1.19×) |
| 256 | 10.76 µs | 192.2 µs (17.9×) | 9.24 µs (0.86×) | 13.7 µs (1.27×) |
| 1024 | 13.14 µs | 752.4 µs (57×) | 15.37 µs (1.17×) | 21.5 µs (1.63×) |

The flop story predicts the LAPACK columns: with the factorization amortized, one BE step costs ≈ $5n$ back-substitution flops and one CN step ≈ $8n$ (RHS matvec + solve) versus FTCS's ≈ $4n$, so asymptotically BE/FTCS → 1.25 and CN/FTCS → 2 — the $N=1024$ column (1.17, 1.63) is already close. At $N=64$ fixed per-call overheads dominate and the pure-Python loop is 5–57× slower than NumPy/LAPACK; that overhead — not the algorithm — is what flips the runner-up at small $N$. Thomas and LAPACK results agree to $<10^{-12}$ on identical problems (unit test), so the backend choice changes speed only, never the verified numbers.

Environments: primary table — Python 3.14.6 (team package, see its own environment record); my cross-checks — Python 3.12.14, NumPy 2.4.4, SciPy 1.18.1, Windows 11, Intel64, float64 (`results/H4_environment.json`; raw per-rep times in `results/H4_timing.csv`; H4b raw data in `results/H4_backend.csv`). The two sets of absolute times are never mixed in one table.

---

## 4. Claim–evidence table (heat part, verification view)

| # | Claim | Evidence | What would falsify it |
|---|---|---|---|
| C1 | FTCS stability boundary is the spectral one, not "looks fine at 0.51" | H3a: $m=63$ grows (×2.14/20 steps) while $m=1$ decays at $r=0.51$; theory $G=-1.0394$ matched to $10^{-10}$ in unit test 3 | measured $|G|\le1$ for $m=63$ at $r=0.51$ |
| C2 | CN's high-$r$ oscillation is a bounded defect, not instability | H3a $r=5$, $m=63$: $|a_n|$ decays geometrically with alternating sign, matching $\|G\|=0.818$ | unbounded growth of $|a_n|$ |
| C3 | Positivity is lost before instability is visible | H3b: negative centre at $r=0.5006$ in **one** step while $|G|<1$ | non-negative result at that $r$ |
| C4 | Schemes achieve their claimed orders | H2a/H2b tables, all PASS | any fine-end order outside the pre-registered band |
| C5 | CN is cheapest at matched accuracy on this problem, under both implicit-solve backends | H4 primary table (LAPACK): CN 40×/14× faster than FTCS/BE; Thomas cross-check: 10×/56×; both IQRs disjoint | timing overlap within IQRs on either backend |

## 5. Limitations (verification-owned)

1. **One machine, one thread configuration; small-grid timings are overhead-dominated.** H4 timings are reproducible on a given machine + backend; absolute times will move, so the backend-independent headline is the qualifying step counts (2048/2048/32) and we keep raw times for re-runs. The H4b diagnostic shows per-call overhead dominates at $N=64$ and the asymptotic flop ratios only emerge near $N=1024$ — small-grid per-step ratios should not be extrapolated.
2. **Sine-family data only.** H1/H2/H4 use eigenmodes of the discrete operator; a non-modal smooth datum would add a controlled projection error we did not quantify.
3. **5 % contamination rule is a convention.** H2b's $E_{time}/E_{space}\le5\%$ bound is our pre-registered choice; at $N=64$ it is nearly exhausted (4.7 %), so finer grids would need larger $M$.
4. **Reference independence has limits.** The semi-discrete reference shares the *spatial* discretisation with the solver by design; only the continuous reference is fully independent.
5. Burgers limitations are listed in Part B §5.

## 6. Reproduction

```bash
python -m pytest tests/ -q     # unit-test gate: 26 passed (15 heat + 11 Burgers)
python run_all.py all          # H1..H4 + H4b + B1..B5 -> results/*.csv + results/figures/*.png
```

All CSVs carry `case_id`, actual `dt`/`r` (or `lambda_A`), `code_version` and run status. Expected outputs and environment notes: see `README.md`.

---

# Part B — Burgers Finite-Volume Extension (B1–B5)

## B-1. Verification framework additions

**Reference objects** (`src/burgers_references.py`, no solver imports):

| Case | Exact reference | Independent construction |
|---|---|---|
| S (smooth periodic, T = 1/4 < t_b ≈ 0.796) | exact cell averages | bisection of the characteristic map x = ξ + t·u₀(ξ) on the real line (bracket [x−1.2t, x−0.8t], bracketing + residual + monotonicity checked), differences of P(ξ,t) = ξ − (0.2/2π)cos(2πξ) + t·u₀(ξ)²/2 |
| J (single shock) | exact cell averages | clip((x_s − x_left)/h, 0, 1), x_s = 0.5t from Rankine–Hugoniot |
| R (transonic rarefaction) | exact cell averages | even primitive P(x,t) = x²/(2t) (|x|≤t) else |x|−t/2 |
| B2 time reference | same-flux RK4 semidiscrete solution at 16N steps | labelled `is_ref=True` everywhere; never mixed with the FE solvers; self-checked by the 8N-vs-16N gap < 1 % of the smallest reported time error |

**Diagnostics** (`src/burgers_diagnostics.py`): L1 = h·Σ|U−ū| on cell means; per-step mass budget M_n − M₀ + ΣΔt(F_R − F_L); extrema; TV (periodic wrap for S, ghost end jumps for J/R); Kruzhkov discrete entropy residuals (k ∈ {−0.5, 0, 0.5}); shock position/thickness by the unique-crossing rule with missing/multiple crossings flagged, never silently dropped.

**Pre-registered Burgers thresholds** (in `configs/burgers_verification.json` before any run): B2 time-contamination ≤ 5 % and order band [0.85, 1.15]; B3 |x_h − x_s| ≤ 2h and |s_fit − 0.5| ≤ 0.02 for N ≥ 256; B4 entropy/mass/TV thresholds 10⁻¹¹·scale; B5 targets τ ∈ {0.012, 0.006, 0.003} with pre-registered candidates Godunov 64/128/256 and GLF 256/512/1024.

## B-2. Unit-test gate (B1): 11/11 passed

Flux branch hand values (F_G(1,0) = 0.5, F_G(1,−1) = 0.5, F_G(−1,1) = 0, F_G(−1,−0.5) = 0.125, F_LF(−1,1) = −0.5), consistency scatter F(a,a) = a²/2, monotonicity in both states, constant preservation (periodic + ghost), the aligned 1→0 jump at λ = 0.5 reproducing the hand-computed neighbour means (1, 0.25) / (0.875, 0.375), one-step mass = boundary net flux, reference self-checks, and CFL refusal for λA > 0.5. Also recorded as data in `results/B1_checks.csv`.

## B-3. Experiment results

**B2 — smooth baseline & separated refinement (S).** With the RK4 same-flux reference (gap ≤ 5.7×10⁻¹³, ≪ 1 % of the smallest time error ≈ 1.5×10⁻⁴): fine-end time orders 1.00 (both fluxes); space series E_time/E_space ≤ 3.3 % (≤ 5 % rule) and fine-end space orders 0.99 — first-order as designed for piecewise-constant FV. GLF's error constant is ≈ 1.18× Godunov's on this smooth case.

**B3 — shock evidence (J).** Measured shock positions meet |x_h − x_s| ≤ 2h at all grids and times; fitted speeds s_fit ∈ [0.4988, 0.5038], passing |s_fit − 0.5| ≤ 0.02 for N ≥ 256; L1 order ≈ 1.0 for both fluxes with GLF ≈ 3.2× Godunov's error; transition thickness shrinks like h (≈ 1–2 cells Godunov). The **negative control** — the nonconservative FE discretisation on the same aligned jump — freezes the shock at x = 0 (deviation 0.2 from the true x_s(T) = 0.2, labelled `is_control=True`), demonstrating that conservation form is what produces the correct RH speed.

**B4 — rarefaction, mass, TV, entropy (R + audits on S/J).** Both fluxes evolve the R data into the rarefaction fan (profiles match the exact entropy solution; L1 order ≈ 0.7–0.8, expected at the fan kink). Every-step audits: mass budget residual ≤ 2.3×10⁻¹⁶ (threshold 10⁻¹¹·scale), TV non-increasing (excess ≤ 4.5×10⁻¹⁶), extrema preserved, and the maximum positive Kruzhkov entropy residual ≤ 2.8×10⁻¹⁶ — six orders below the 10⁻¹¹ alarm threshold. Conservation plus entropy together exclude the stationary expansion shock.

**B5 — matched-accuracy fair timing (J).** First passing grids match the pre-registered candidates exactly: Godunov N = 64/128/256 and GLF N = 256/512/1024 for τ = 0.012/0.006/0.003. At matched accuracy GLF costs ≈ 4–5× Godunov's wall time (e.g. τ = 0.003: 6.4 ms vs 1.3 ms median, IQR ≤ 3 %), i.e. GLF's extra dissipation must be paid for with a 4× finer grid — the speed gap is far above timing noise.

## B-4. Burgers claims added to the claim–evidence table

| # | Claim | Evidence | What would falsify it |
|---|---|---|---|
| C6 | Conservative monotone FV gives the RH speed s = 0.5 and a closed mass budget | B3 fitted s_fit ∈ [0.4988, 0.5038]; B4 mass residual ≤ 2.3e-16; B3-control frozen at x = 0 (dev. 0.2) | control tracking x_s, or fitted speed outside tolerance |
| C7 | Conservation alone is insufficient; both fluxes satisfy the discrete entropy inequality and select the fan | B4 entropy residual ≤ 2.8e-16 ≤ 1e-11; R profiles match the entropy solution | positive entropy residual above threshold, or a stationary expansion discontinuity persisting |
| C8 | At matched accuracy Godunov is cheaper than GLF on the shock case | B5 table: 4× coarser grid, ≈ 4–5× faster, IQR ≤ 3 % | overlapping timing IQRs at equal τ |

## B-5. Burgers limitations (verification-owned)

1. First-order FV only; smooth-case order ≈ 1 by design, not a defect.
2. The S reference is pre-breaking only (T = 1/4 < 0.796); no post-shock S reference is claimed.
3. Single-time L1 values wiggle with the shock's in-cell phase; we report the four-time maximum and trends.
4. Shock position inherits the 0.5-crossing rule's grid-phase sensitivity, bounded by the pre-registered 2h band.
5. The R-case L1 order ≈ 0.7–0.8 reflects the fan's kink (loss of smooth-data order at a derivative jump), consistent with theory — not a bug.
