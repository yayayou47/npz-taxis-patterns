# npz-taxis-patterns

Code for *Weak solutions and taxis-driven patterns of a quasi-linear NPZ model with nutrient-taxis and prey-taxis cross-diffusion*, Y. Y. Yaya, M. Sy, D. Ngom (final revised version, *Communications in Mathematics and Applications*, after the second-round referee report).

Requirements: Python 3 with `numpy`, `scipy`, `sympy`, `matplotlib` (`requirements.txt`). License: MIT.

Every figure and every number of Sections 2.3 and 3.2–3.5 of the revised manuscript is produced here. The numbers reach the manuscript only through `values.tex`, written by `make_values.py`, which the LaTeX source `\input`s. The simulation results used in the paper are included in `results/` (JSON + `.npz`), so figures and numbers can be regenerated without rerunning the simulations.

| Script | Produces | Time |
|---|---|---|
| `npz_model.py` | parameters, equilibrium, closed-form Jacobian and Hurwitz coefficients, thresholds (Props. 3.8–3.9) | s |
| `fv_solver.py` | finite-volume IMEX solver (DCT-implicit diffusion, conservative fluxes, streamfunction advection; first-order upwind or, with `order=2`, MUSCL/van Leer; the first-order branch is bit-identical to the previous version) | — |
| `test_closed_forms.py` | SymPy check of every closed form + eigenvalue check of every threshold, weighted coercivity of Lemma 2.2(i), sign of ∂a₃/∂χ_z for any δ_i (exit 0/1) | ~1 min |
| `test_solver.py` | DCT solve, discrete mass balance, div u = 0, u·n = 0, equilibrium preserved (exit 0/1) | s |
| `run_positivity.py` | 1D loss-of-positivity example → `results/positivity.json` | s |
| `run_patterns2d.py` | linear validation + avoidance patterns, 3 grids, 2 time steps → `results/patterns2d.json` | ~20 min |
| `run_attraction.py` | nutrient-attraction case, 2 grids → `results/attraction.json` | ~15 min |
| `run_peclet.py` | overturning-cell sweep, 14 values × 2 grids → `results/peclet.json` | ~90 min |
| `run_numdiff.py` | three largest flows with the MUSCL flux, 2 grids → `results/numdiff.json` | ~60 min |
| `run_convergence.py` | grid convergence on a smooth solution, 4 nested grids, 3 cases → `results/convergence.json` | ~10 min |
| `run_round2_checks.py` | weights and δ_A of Lemma 2.2, unequal-diffusivity example, negative c₃ with flow → `results/round2.json` | ~1 min |
| `make_figures.py` | figures 1–4 (PNG, 400 dpi) in `figures/` | s |
| `make_values.py` | `values.tex` | s |
| `check_refs.py` | Crossref audit of every `\doi{}` of the manuscript | ~20 s |

Reproduction, in this order:

```bash
python3 test_closed_forms.py && python3 test_solver.py
python3 run_positivity.py
python3 run_patterns2d.py; python3 run_attraction.py; python3 run_peclet.py
python3 run_numdiff.py; python3 run_convergence.py; python3 run_round2_checks.py
python3 make_figures.py; python3 make_values.py
python3 check_refs.py path/to/Manuscript_CMA.tex
```

Seeds are fixed in every script; results are stored as JSON + `.npz` (no pickle). Sign convention: the flux of species *i* is −Σⱼ D_ij ∇c_j, so χ < 0 is attraction (taxis up the gradient) and χ > 0 avoidance.

The scripts of the first submitted version are superseded: explicit Euler without truncation in 2D, periodic wrap-around (`np.roll`) in the upwind advection, horizontal-only taxis in 3D and in the Péclet study.

Second round: the random scan of the former Proposition 3.10 (`scan_overlap.py`) was removed, because Theorems 3.1–3.2 now hold for every taxis sensitivity and the overlap with (HS) is no longer needed.
