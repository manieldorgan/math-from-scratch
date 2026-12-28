"""Run the quadrature experiment and save its raw results."""

import time
from pathlib import Path

import numpy as np
from helpers import PROBLEMS, RULES, apply_rule

from numerics.calc.quadrature import romberg, simpson, trapezoid

RESULTS = Path(__file__).parent / "results"

# Experiment variables. The experiment is deterministic, so it has no seed.
sizes = [2**k for k in range(1, 17)]  # n = 2, 4, ..., 65536 slices
periodic_sizes = list(range(2, 26, 2))  # n = 2, 4, ..., 24 slices
romberg_levels = list(range(1, 11))  # for the cost aside


def sweep(
    problem: dict, slice_counts: list[int], rules: list[str]
) -> np.ndarray:
    """Return signed errors (estimate minus exact) per rule and size.

    Rules that are not run on the problem keep NaN in their row.
    """
    errors = np.full((len(RULES), len(slice_counts)), np.nan)
    for rule in rules:
        i = RULES.index(rule)
        for j, n in enumerate(slice_counts):
            errors[i, j] = apply_rule(rule, problem, n) - problem["exact"]
    return errors


def main() -> None:
    t0 = time.perf_counter()
    results = {
        "rules": np.array(RULES),
        "sizes": np.array(sizes),
        "periodic_sizes": np.array(periodic_sizes),
        "romberg_levels": np.array(romberg_levels),
    }

    # ---------- Check with a known answer ----------

    # For x^2 on [0, 1], f'' is constant, so the trapezoid error is exactly
    # h^2 / 12 * (f'(1) - f'(0)) = 1/96 with four slices. Simpson's rule is
    # exact for cubics.
    results["check_trapezoid"] = trapezoid(lambda x: x**2, 0, 1, 4) - 1 / 3
    results["check_simpson"] = simpson(lambda x: x**3, 0, 1, 2) - 1 / 4

    # ---------- Sweeps ----------

    for name in ("smooth", "root"):
        problem = PROBLEMS[name]
        results[f"errors_{name}"] = sweep(
            problem, sizes, list(problem["leading"])
        )
    results["errors_periodic"] = sweep(
        PROBLEMS["periodic"], periodic_sizes, RULES
    )
    results["exact_periodic"] = PROBLEMS["periodic"]["exact"]

    # ---------- Aside: Romberg integration on the smooth integrand ----------

    smooth = PROBLEMS["smooth"]
    results["romberg_errors"] = np.array(
        [
            romberg(smooth["f"], smooth["a"], smooth["b"], level)
            - smooth["exact"]
            for level in romberg_levels
        ]
    )

    print(f"Sweep took {time.perf_counter() - t0:.3f} s")
    RESULTS.mkdir(exist_ok=True)
    np.savez(RESULTS / "results.npz", **results)
    print(f"Saved {RESULTS / 'results.npz'}")


if __name__ == "__main__":
    main()
