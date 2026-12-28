"""Run the least squares experiment and save its raw results."""

import time
from pathlib import Path

import numpy as np

from numerics.linalg.least_squares import lstsq, polynomial_fit
from numerics.linalg.matrices import randconditioned

RESULTS = Path(__file__).parent / "results"

# Experiment variables
seed = 0
methods = ["normal", "qr", "numpy"]

# Part 1: random matrices with a chosen condition number
shape = (100, 20)
conditions = 10.0 ** np.arange(0, 16)  # 1, 10, ..., 1e15
n_samples = 10

# Part 2: polynomial fits of increasing degree, which has no randomness
n_points = 100
degrees = np.arange(1, 21)


def relative_error(
    method: str, A: np.ndarray, b: np.ndarray, exact: np.ndarray
) -> float:
    """Return the relative error of one method, or NaN if it fails."""
    try:
        if method == "numpy":
            Q, R = np.linalg.qr(A)
            x = np.linalg.solve(R, Q.T @ b)
        else:
            x = lstsq(A, b, method)
    except np.linalg.LinAlgError:
        return np.nan
    return np.linalg.norm(x - exact) / np.linalg.norm(exact)


def main() -> None:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    # ---------- Check with a known answer ----------

    # The best line through (0, 0), (1, 1), (2, 1) has intercept 1/6 and
    # slope 1/2, from solving the 2 x 2 normal equations by hand
    check_fits = np.array(
        [
            polynomial_fit([0.0, 1.0, 2.0], [0.0, 1.0, 1.0], 1, method)
            for method in ("normal", "qr")
        ]
    )

    # ---------- Part 1: random matrices ----------

    # Every problem has b = A x exactly, so its residual is zero. A failed
    # solve is recorded as NaN.
    errors = np.empty((len(methods), len(conditions), n_samples))
    for j, condition in enumerate(conditions):
        for s in range(n_samples):
            A, _ = randconditioned(shape, condition, rng)
            exact = rng.standard_normal(shape[1])
            b = A @ exact
            for i, method in enumerate(methods):
                errors[i, j, s] = relative_error(method, A, b, exact)

    # ---------- Part 2: polynomial fits ----------

    # Fit data that comes from a polynomial with every coefficient equal
    # to 1, so the exact answer is known at every degree
    t = np.linspace(0, 1, n_points)
    fit_conditions = np.empty(len(degrees))
    fit_errors = np.empty((len(methods), len(degrees)))
    for j, degree in enumerate(degrees):
        vandermonde = np.vander(t, degree + 1, increasing=True)
        exact = np.ones(degree + 1)
        y = vandermonde @ exact
        fit_conditions[j] = np.linalg.cond(vandermonde)
        for i, method in enumerate(methods):
            fit_errors[i, j] = relative_error(method, vandermonde, y, exact)

    print(f"Sweep took {time.perf_counter() - t0:.3f} s")
    RESULTS.mkdir(exist_ok=True)
    np.savez(
        RESULTS / "results.npz",
        seed=seed,
        shape=np.array(shape),
        n_samples=n_samples,
        n_points=n_points,
        methods=np.array(methods),
        check_fits=check_fits,
        conditions=conditions,
        errors=errors,
        degrees=degrees,
        fit_conditions=fit_conditions,
        fit_errors=fit_errors,
    )
    print(f"Saved {RESULTS / 'results.npz'}")


if __name__ == "__main__":
    main()
