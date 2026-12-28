"""Draw the figures of the ODE solver experiment from its saved results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from helpers import end_errors, measured_factors

from numerics.calc.ode import amplification
from numerics.tools.plot import method_label, outside_legend
from numerics.tools.reporting import load_results

RESULTS = Path(__file__).parent / "results"


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    methods = [str(method) for method in results["methods"]]
    colors = {method: f"C{i}" for i, method in enumerate(methods)}
    end_time = float(results["end_time"])
    step_counts = results["step_counts"]

    # Error at the end time against the number of steps
    errors, predicted_errors = end_errors(results)
    fig1, ax1 = plt.subplots(figsize=(8, 4), layout="constrained")
    for i, method in enumerate(methods):
        ax1.loglog(
            step_counts,
            errors[i],
            marker="o",
            linestyle="none",
            color=colors[method],
            label=f"{method_label(method)}, measured",
        )
        ax1.loglog(
            step_counts,
            predicted_errors[i],
            linestyle="--",
            color=colors[method],
            label=f"{method_label(method)}, predicted",
        )
    ax1.set_ylim(1e-15, 1e3)
    ax1.set_xlabel("Number of steps n")
    ax1.set_ylabel(f"Largest error at t = {end_time:g}")
    ax1.grid(True, which="major", alpha=0.5)
    outside_legend(fig1)
    fig1.suptitle("Heat equation on a path graph: error against steps")
    fig1.savefig(RESULTS / "error_plot.png", dpi=200)

    # Size of the per-step factor against h * lambda
    z, factors = measured_factors(results)
    z_curve = np.logspace(-3, 2.5, 400)
    nonzero = z > 0
    fig2, ax2 = plt.subplots(figsize=(8, 4), layout="constrained")
    for i, method in enumerate(methods):
        ax2.loglog(
            z[nonzero],
            np.abs(factors[i][nonzero]),
            marker="o",
            markersize=3,
            linestyle="none",
            color=colors[method],
            label=f"{method_label(method)}, measured",
        )
        ax2.loglog(
            z_curve,
            np.abs(amplification(method, z_curve)),
            color=colors[method],
            linewidth=1,
            label=f"{method_label(method)}, predicted",
        )
    ax2.axhline(1.0, color="grey", linestyle=":", label="Stability limit")
    ax2.set_ylim(1e-3, 1e3)
    ax2.set_xlabel("Step size times eigenvalue, h * lambda")
    ax2.set_ylabel("Size of the per-step factor")
    ax2.grid(True, which="major", alpha=0.5)
    outside_legend(fig2)
    fig2.suptitle("Per-step factor of each eigenmode")
    fig2.savefig(RESULTS / "factor_plot.png", dpi=200)

    plt.show()


if __name__ == "__main__":
    main()
