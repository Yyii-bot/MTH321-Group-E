# Verified Numerical Methods for Heat Diffusion and Inviscid Burgers Flow

**Project 3 · PDE Initial–Boundary Value Problems · Group E**

This project evaluates numerical methods for two one-dimensional PDEs. The heat benchmark uses homogeneous Dirichlet boundary conditions. The inviscid Burgers benchmarks cover smooth periodic flow, a compression shock, and a transonic rarefaction. Exact sine solutions and exact cell averages provide reference values for measuring error.

## Project documents

| Document | Contents |
| --- | --- |
| [Project report (PDF)](Project3%20Report%20TeamE%285%29.pdf) | Full derivations, verification experiments, timing results, and reproducibility notes. |
| [Presentation slides (PDF)](TeamE.pdf) | A visual overview of the models, stress tests, and main results. |

## Numerical methods and measured convergence

| Equation | Method | Order in time | Order in space |
| --- | --- | ---: | ---: |
| Heat | Forward-time centered-space (FTCS) | 1 | 2 |
| Heat | Backward Euler | 1 | 2 |
| Heat | Crank–Nicolson | 2 | 2 |
| Burgers | Godunov flux with forward Euler | 1 | 1 |
| Burgers | Global Lax–Friedrichs (GLF) flux with forward Euler | 1 | 1 |

The convergence orders come from separate time and space refinements on smooth solutions.

## Main findings

- **Heat stability and cost.** FTCS produced a negative value in an impulse test within its finite-grid spectral stability interval. In the smooth matched-accuracy benchmark, Crank–Nicolson met the same error limits in **32 steps**, compared with **2,048** each for FTCS and backward Euler on the tested step schedule.
- **Burgers wave propagation.** Both conservative fluxes recovered the theoretical shock speed of **0.5** to within **0.001** on the two finest grids. The transonic test used discrete entropy checks to verify the physically admissible rarefaction fan.
- **Burgers cost at matched accuracy.** Godunov met each of the three shock-error targets using **one-quarter as many cells** as GLF. In the primary macOS benchmark, GLF’s median solve time was **3.92–5.22 times** Godunov’s.

## Group E

| Member | Role |
| --- | --- |
| Yi Zhu | Project Manager |
| Zhengdao Song | Mathematical Theory |
| Xiangyu Zhang | Visualization and Report |
| Fangchi Shi | Algorithm Implementation |
| Rong Yin | Testing and Validation |
