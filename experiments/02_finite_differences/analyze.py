"""Compute the statistics of the finite difference experiment from its saved results."""

from pathlib import Path

import numpy as np
from helpers import eps, orders, summarize

from numerics.tools.plot import method_label
from numerics.tools.reporting import Report, load_results
from numerics.tools.stats import fitted_slope

RESULTS = Path(__file__).parent / "results"

# The size and step-size windows used to measure the truncation slopes
slope_size = 32
trunc_windows = {"forward": (1e-5, 1e-2), "central": (1e-3, 1e-1)}


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    summary = summarize(results)
    methods = [str(method) for method in results["methods"]]
    sizes = results["sizes"]
    steps = results["steps"]

    with Report(RESULTS / "analysis.txt") as report:
        # ---------- Check with a known answer ----------

        report(
            "Central error on a quadratic (should be 0): "
            f"{np.max(np.abs(results['check_central']))}"
        )
        report(
            "Forward error on a quadratic (should be 1): "
            f"min {results['check_forward'].min()}, "
            f"max {results['check_forward'].max()}"
        )

        # ---------- Best step size and smallest error ----------

        for i, method in enumerate(methods):
            p = orders[method]
            report(f"\n----- {method_label(method)} difference -----")
            report(
                f"{'n':>5} {'points':>6} {'best h':>10} {'model h':>10} "
                f"{'best error':>11} {'model error':>11} {'ratio':>6}"
            )
            for j, n in enumerate(sizes):
                best_error = summary["best_errors"][i, j]
                model_floor = summary["model_floors"][i, j]
                report(
                    f"{n:>5} {len(results[f'points_{n}']):>6} "
                    f"{summary['best_steps'][i, j]:>10.2e} "
                    f"{summary['model_steps'][i, j]:>10.2e} "
                    f"{best_error:>11.2e} {model_floor:>11.2e} "
                    f"{best_error / model_floor:>6.2f}"
                )

            report(
                "Slope of best h against n: "
                f"{fitted_slope(sizes, summary['best_steps'][i]):.3f} measured, "
                f"{1 / (p + 1):.3f} predicted"
            )
            report(
                "Slope of best error against n: "
                f"{fitted_slope(sizes, summary['best_errors'][i]):.3f} measured, "
                f"{p / (p + 1):.3f} predicted"
            )

            low, high = trunc_windows[method]
            j = list(sizes).index(slope_size)
            trunc_slope = fitted_slope(
                steps,
                summary["pooled"][i, j],
                (steps >= low) & (steps <= high),
            )
            report(
                f"Slope of error against h for n = {slope_size}, "
                f"h in [{low:g}, {high:g}]: {trunc_slope:.3f} measured, "
                f"{p} predicted"
            )

        # ---------- Aside: second derivatives ----------

        first_errors = np.sqrt(np.mean(results["aside_first"] ** 2, axis=1))
        second_errors = np.sqrt(np.mean(results["aside_second"] ** 2, axis=1))

        # Rough model: truncation h**2 / 12, rounding 4 * eps / h**2
        second_model_step = (48 * eps) ** (1 / 4)
        second_model_error = second_model_step**2 / 6

        report("\n----- Aside: second derivative in one variable -----")
        report(
            "First derivative (central): smallest error "
            f"{first_errors.min():.2e} at h = "
            f"{steps[np.argmin(first_errors)]:.2e}"
        )
        report(
            "Second derivative: smallest error "
            f"{second_errors.min():.2e} at h = "
            f"{steps[np.argmin(second_errors)]:.2e}"
        )
        report(
            "Second derivative, rough model: smallest error "
            f"{second_model_error:.2e} at h = {second_model_step:.2e}"
        )


if __name__ == "__main__":
    main()
