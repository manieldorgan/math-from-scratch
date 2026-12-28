"""Compute the statistics of the Gram-Schmidt experiment from its saved results."""

from pathlib import Path

import numpy as np

from numerics.tools.plot import method_label
from numerics.tools.reporting import Report, load_results
from numerics.tools.stats import fitted_slope

RESULTS = Path(__file__).parent / "results"

# Slopes are fitted where the median loss is above the rounding level and
# below saturation
fit_low = 1e-13
fit_high = 1e-2

# Condition number at which each loss is compared with its predicted scale
reference_condition = 1e4

predicted_slopes = {"classical": 2, "modified": 1}
eps = np.finfo(np.float64).eps


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    methods = [str(method) for method in results["methods"]]
    versions = [str(version) for version in results["versions"]]
    conditions = results["conditions"]
    median_loss = np.median(results["losses"], axis=2)

    with Report(RESULTS / "analysis.txt") as report:
        # ---------- Check with a known answer ----------

        report("Dot product of columns 2 and 3 of Q on the Lauchli matrix:")
        for version, dot in zip(versions, results["check_dots"]):
            target = 0.5 if version == "classical" else 0
            report(
                f"  {method_label(version):<17} (should be {target}): {dot:.3e}"
            )

        # ---------- Loss of orthogonality ----------

        n_samples = int(results["n_samples"])
        report(
            f"\n----- Median loss of orthogonality, {n_samples} matrices -----"
        )
        report(
            f"{'condition':>10} "
            + " ".join(f"{method_label(method):>22}" for method in methods)
        )
        for j, condition in enumerate(conditions):
            report(
                f"{condition:>10.0e} "
                + " ".join(
                    f"{median_loss[i, j]:>22.3e}" for i in range(len(methods))
                )
            )

        report("\n----- Fitted slope against the condition number -----")
        for method, predicted in predicted_slopes.items():
            loss = median_loss[methods.index(method)]
            slope = fitted_slope(
                conditions, loss, (loss > fit_low) & (loss < fit_high)
            )
            report(
                f"{method_label(method):<22} {slope:.3f} measured, "
                f"{predicted} predicted"
            )
        for method in ("reorthogonalized", "numpy"):
            largest = median_loss[methods.index(method)].max()
            report(
                f"{method_label(method):<22} largest median loss: {largest:.3e}"
            )

        k = int(np.argmin(np.abs(conditions - reference_condition)))
        condition = conditions[k]
        report(
            f"\n----- Loss over its predicted scale, at condition {condition:.0e} -----"
        )
        report(
            "Classical, loss / (condition^2 * eps): "
            f"{median_loss[methods.index('classical'), k] / (condition**2 * eps):.3f}"
        )
        report(
            "Modified, loss / (condition * eps): "
            f"{median_loss[methods.index('modified'), k] / (condition * eps):.3f}"
        )

        report("\n----- Largest residual, 2-norm of A - Q R -----")
        for i, method in enumerate(methods):
            report(
                f"{method_label(method):<22} {results['residuals'][i].max():.3e}"
            )


if __name__ == "__main__":
    main()
