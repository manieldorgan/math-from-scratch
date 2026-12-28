# math-from-scratch

Numerical methods implemented from scratch in Python. Each finished method has tests, an experiment, and a write-up that covers the math, the experiment, and the results.

"From scratch" means that each individual numerical method is being implemented from the theory. The methods still may rely on package functions whose use in each instance does not diminish/reduce the novel addition of the method being implemented. Each write-up says which library routines it relies on.

## Experiments

| | Experiment | Finding |
|:--|:--|:--|
| 01 | [QR algorithm](experiments/01_qr_algorithm/) | On 51 random 4 × 4 matrices, shifting and deflation cut the median number of steps to find all eigenvalues from 175 to 10. For the two versions that converge linearly, the measured rates match theory (0.9154 against 0.9155 unshifted, and 0.7078 against 0.7078 shifted). |
| 02 | [Finite differences](experiments/02_finite_differences/) | For the gradient of a sum of exponentials, the smallest achievable error grows with the dimension n: from 9.1e-9 at n = 1 to 2.1e-7 at n = 1024 with forward differences, and from 8.4e-12 to 8.1e-10 with central differences. The measured growth exponents (0.45 and 0.65) are close to the predicted 1/2 and 2/3. |
| 03 | [Quadrature](experiments/03_quadrature/) | On exp(x), the measured orders of six rules match theory (1, 2, and 4), and with 256 slices Simpson's error (2.2e-12) is about a million times smaller than the trapezoid rule's (2.2e-6). On sqrt(x), both fall to order 1.5 and Simpson is only 2.5 times better. On a smooth periodic integrand the trapezoid rule wins: with 8 slices its error is 1.3e-6, against 1.1e-2 for Simpson. |
| 04 | [ODE solvers](experiments/04_ode_solvers/) | On the heat equation on a 50-node path graph, the explicit methods are unstable until the step size times the largest eigenvalue falls below 2.000 (forward Euler, Heun) or 2.785 (Runge–Kutta 4), as predicted, so they need at least 200 or 144 steps, respectively, to reach t = 100. Backward Euler reaches an error of 1.4e-3 with 16 steps, and Crank–Nicolson reaches 9.4e-6 with 32. Measured errors match the errors predicted from each method's per-step factor to six digits. |
| 05 | [Label propagation](experiments/05_label_propagation/) | On a two-moons graph with 400 nodes, classic label propagation is forward Euler with step size 1 and needs 9,456 steps to come within 1e-6 of its steady state. Backward Euler needs 8 steps at step size 4096, and Crank–Nicolson is best near step size 64 (219 steps) and worse beyond it. Measured convergence rates match the rates predicted from the graph's eigenvalues to six digits, except for Crank–Nicolson at large steps. |
| 06 | [Gram–Schmidt](experiments/06_gram_schmidt/) | On 100 × 50 matrices with condition number κ, classical Gram–Schmidt loses orthogonality like κ² (fitted slope 2.14) and fails completely by κ = 1e8. The modified version loses it like κ (slope 0.97), and classical applied twice stays at 1e-15 for every κ up to 1e15, matching NumPy's Householder QR. |
| 07 | [Least squares](experiments/07_least_squares/) | On 100 × 20 matrices with condition number κ, the error of the normal equations grows like κ² (fitted slope 1.94) and their Cholesky factorization fails on every matrix from κ = 1e10. QR by Gram–Schmidt has an error that grows like κ (slope 0.96) and stays within a factor of 2 of NumPy's Householder QR up to κ = 1e15. In polynomial fitting, QR gives 9 correct digits at degree 10 where the normal equations give 2. |

## Install

```bash
git clone https://github.com/manieldorgan/math-from-scratch.git
cd math-from-scratch
conda env create -f environment.yml
conda activate numerics
pip install -e .
pytest
```

The package is imported as `numerics`. Tests reported as `xfailed` mark known limitations, which the write-ups describe.

## Quick example

Every function is imported from the module that defines it:

```python
import numpy as np
from numerics.linalg.eigenstuff import qr_eigvals

A = np.array([[4.0, 1.0], [2.0, 3.0]])
eigs, distances = qr_eigvals(A, version="shifted_deflation")

print(np.sort(eigs))  # approximately [2, 5]
print(len(distances) - 1)  # number of QR steps taken
```

## Reproducing an experiment

Every experiment has the same three scripts. Run them from the root of the repo:

```bash
python experiments/01_qr_algorithm/run.py           # runs the experiment
python experiments/01_qr_algorithm/analyze.py       # computes the statistics
python experiments/01_qr_algorithm/make_figures.py  # draws the figures
```

`run.py` saves its raw results to `results/results.npz`. The other two scripts only read that file, and neither depends on the other, so each step can be redone on its own. `analyze.py` writes the numbers used in the write-up to `results/analysis.txt`. Both files are in the repo, so the results can be read, and the statistics and figures regenerated, without rerunning the experiment. Random seeds are fixed in `run.py`, and `environment.yml` pins the package versions.

## Layout

```
src/numerics/        # the package
    graphs.py
    roots.py
    calc/            # calculus
        differentiation.py
        ode.py
        quadrature.py
    linalg/          # linear algebra
        eigenstuff.py
        gram_schmidt.py
        least_squares.py
        linear_systems.py
        matrices.py
    tools/           # helpers for the experiment scripts
        plot.py
        reporting.py
        stats.py
tests/               # one test file per module
experiments/
    NN_name/
        README.md        # the write-up
        run.py
        analyze.py
        make_figures.py
        helpers.py       # only if the experiment needs its own helpers
        results/         # results.npz, analysis.txt, and figures
```