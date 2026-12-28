"""Draw the figure of the least squares experiment from its saved results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from numerics.tools.plot import method_label, outside_legend
from numerics.tools.reporting import load_results
from numerics.tools.stats import median_of_successes

RESULTS = Path(__file__).parent / "results"

eps = np.finfo(np.float64).eps


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    methods = [str(method) for method in results["methods"]]
    colors = {method: f"C{i}" for i, method in enumerate(methods)}
    conditions = results["conditions"]
    degrees = results["degrees"]
    fit_conditions = results["fit_conditions"]
    median_error = median_of_successes(results["errors"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")

    # Left: random matrices
    for i, method in enumerate(methods):
        axes[0].loglog(
            conditions,
            median_error[i],
            marker="o",
            markersize=4,
            color=colors[method],
            label=method_label(method),
        )
    axes[0].loglog(
        conditions,
        np.minimum(conditions**2 * eps, 1.0),
        color="black",
        linestyle="--",
        linewidth=1,
        label="Condition squared times eps",
    )
    axes[0].loglog(
        conditions,
        np.minimum(conditions * eps, 1.0),
        color="black",
        linestyle=":",
        linewidth=1,
        label="Condition times eps",
    )
    axes[0].set_xlabel("Condition number of A")
    axes[0].set_ylabel("Relative error of the solution")
    axes[0].set_title("Random matrices (median)")

    # Right: polynomial fits
    for i, method in enumerate(methods):
        axes[1].semilogy(
            degrees,
            results["fit_errors"][i],
            marker="o",
            markersize=4,
            color=colors[method],
        )
    axes[1].semilogy(
        degrees,
        np.minimum(fit_conditions**2 * eps, 1.0),
        color="black",
        linestyle="--",
        linewidth=1,
    )
    axes[1].semilogy(
        degrees,
        np.minimum(fit_conditions * eps, 1.0),
        color="black",
        linestyle=":",
        linewidth=1,
    )
    axes[1].set_xlabel("Degree of the polynomial")
    axes[1].set_xticks(degrees[1::2])
    axes[1].set_title("Polynomial fits")

    for ax in axes:
        ax.grid(True, which="major", alpha=0.5)
    # Both panels use the same colors and line styles, so the left panel's
    # entries serve both
    outside_legend(fig, axes[0])
    fig.suptitle("Least squares: error of the solution against conditioning")
    fig.savefig(RESULTS / "error_plot.png", dpi=200)

    plt.show()


if __name__ == "__main__":
    main()
