"""Run the finite difference experiment and save its raw results."""

import time
from pathlib import Path

import numpy as np
from helpers import sum_exp, sum_squares

from numerics.calc.differentiation import (
    derivative,
    gradient,
    second_derivative,
)

RESULTS = Path(__file__).parent / "results"

# Experiment variables
seed = 0
sizes = [2**k for k in range(11)]  # n = 1, 2, 4, ..., 1024
steps = np.logspace(-10, -1, 55)  # six step sizes per factor of 10
methods = ["forward", "central"]

# Each size uses enough random points to pool at least min_components
# gradient components, and at least min_points points.
min_points = 5
min_components = 320

# Number of points used for the second-derivative aside
aside_points = 320


def n_points(n: int) -> int:
    """Return the number of random points used for dimension n."""
    return max(min_points, -(-min_components // n))


def main() -> None:
    rng = np.random.default_rng(seed)
    results = {
        "seed": seed,
        "sizes": np.array(sizes),
        "steps": steps,
        "methods": np.array(methods),
    }

    # ---------- Check with a known answer ----------

    # At integer points with h = 1, every value is exact in float64. The
    # central difference is exact for a quadratic, and the forward
    # difference is off by exactly h * f''/2 = 1 in every component.
    x = np.arange(1.0, 9.0)
    results["check_central"] = (
        gradient(sum_squares, x, h=1.0, method="central") - 2 * x
    )
    results["check_forward"] = (
        gradient(sum_squares, x, h=1.0, method="forward") - 2 * x
    )

    # ---------- Gradient errors ----------

    # The relative error at one point is the 2-norm of the error divided
    # by the 2-norm of the exact gradient
    t0 = time.perf_counter()
    for n in sizes:
        points = np.array(
            [rng.uniform(0, 1, size=n) for _ in range(n_points(n))]
        )
        relative = np.empty((len(methods), len(points), len(steps)))
        for p, x in enumerate(points):
            exact = np.exp(x)
            exact_norm = np.linalg.norm(exact)
            for i, method in enumerate(methods):
                for k, h in enumerate(steps):
                    error = gradient(sum_exp, x, h=h, method=method) - exact
                    relative[i, p, k] = np.linalg.norm(error) / exact_norm
        results[f"points_{n}"] = points
        results[f"relative_errors_{n}"] = relative
        print(f"Finished n = {n} ({len(points)} points)")

    # ---------- Aside: second derivatives ----------

    # The same sweep in one variable, for the first and second derivative
    # of exp, both with central differences
    aside = rng.uniform(0, 1, size=aside_points)
    exact = np.exp(aside)
    aside_first = np.empty((len(steps), aside_points))
    aside_second = np.empty((len(steps), aside_points))
    for k, h in enumerate(steps):
        first = derivative(np.exp, aside, h=h, method="central")
        second = second_derivative(np.exp, aside, h=h)
        aside_first[k] = (first - exact) / exact
        aside_second[k] = (second - exact) / exact
    results["aside_points"] = aside
    results["aside_first"] = aside_first
    results["aside_second"] = aside_second

    print(f"Sweep took {time.perf_counter() - t0:.3f} s")
    RESULTS.mkdir(exist_ok=True)
    np.savez(RESULTS / "results.npz", **results)
    print(f"Saved {RESULTS / 'results.npz'}")


if __name__ == "__main__":
    main()
