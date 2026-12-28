"""Compute the statistics of the least squares experiment from its saved results."""

from pathlib import Path

import numpy as np

from numerics.tools.plot import method_label
from numerics.tools.reporting import Report, load_results
from numerics.tools.stats import fitted_slope, median_of_successes

RESULTS = Path(__file__).parent / "results"

# Slopes are fitted where the median error is above the rounding level and
# below saturation
fit_low = 1e-13
fit_high = 1e-2

# Condition number at which each error is compared with its predicted scale
reference_condition = 1e4

predicted_slopes = {"normal": 2, "qr": 1, "numpy": 1}
eps = np.finfo(np.float64).eps


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    methods = [str(method) for method in results["methods"]]
    conditions = results["conditions"]
    errors = results["errors"]
    median_error = median_of_successes(errors)
    failures = np.isnan(errors).sum(axis=2)

    with Report(RESULTS / "analysis.txt") as report:
        # ---------- Check with a known answer ----------

        report(
            "Best line through (0, 0), (1, 1), (2, 1), should be [1/6, 1/2]:"
        )
        for method, fit in zip(("normal", "qr"), results["check_fits"]):
            report(f"  {method_label(method):<18} {fit}")

        # ---------- Part 1: random matrices ----------

        n_samples = int(results["n_samples"])
        report(
            f"\n----- Part 1: median relative error, {n_samples} matrices -----"
        )
        report(
            f"{'condition':>10} "
            + " ".join(f"{method_label(method):>22}" for method in methods)
            + f" {'normal failures':>16}"
        )
        normal = methods.index("normal")
        for j, condition in enumerate(conditions):
            report(
                f"{condition:>10.0e} "
                + " ".join(
                    f"{median_error[i, j]:>22.3e}" for i in range(len(methods))
                )
                + f" {failures[normal, j]:>16}"
            )
        others = failures.sum() - failures[normal].sum()
        report(f"Failures of the other methods: {others}")

        report("\n----- Fitted slope against the condition number -----")
        for i, method in enumerate(methods):
            error = median_error[i]
            slope = fitted_slope(
                conditions, error, (error > fit_low) & (error < fit_high)
            )
            report(
                f"{method_label(method):<22} {slope:.3f} measured, "
                f"{predicted_slopes[method]} predicted"
            )

        k = int(np.argmin(np.abs(conditions - reference_condition)))
        condition = conditions[k]
        report(
            f"\n----- Error over its predicted scale, at condition {condition:.0e} -----"
        )
        report(
            "Normal equations, error / (condition^2 * eps): "
            f"{median_error[normal, k] / (condition**2 * eps):.3f}"
        )
        report(
            "QR, error / (condition * eps): "
            f"{median_error[methods.index('qr'), k] / (condition * eps):.3f}"
        )

        # ---------- Part 2: polynomial fits ----------

        fit_errors = results["fit_errors"]
        report(
            f"\n----- Part 2: polynomial fits on {int(results['n_points'])} "
            "points in [0, 1] -----"
        )
        report(
            f"{'degree':>6} {'condition':>10} "
            + " ".join(f"{method_label(method):>22}" for method in methods)
        )
        for j, degree in enumerate(results["degrees"]):
            cells = []
            for i in range(len(methods)):
                if np.isnan(fit_errors[i, j]):
                    cells.append(f"{'failed':>22}")
                else:
                    cells.append(f"{fit_errors[i, j]:>22.3e}")
            report(
                f"{degree:>6} {results['fit_conditions'][j]:>10.2e} "
                + " ".join(cells)
            )


if __name__ == "__main__":
    main()
