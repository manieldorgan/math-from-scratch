"""Draw the figures of the quadrature experiment from its saved results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from helpers import PROBLEMS, RULES, periodic_predictions

from numerics.tools.plot import method_label, nonzero_abs, outside_legend
from numerics.tools.reporting import load_results

RESULTS = Path(__file__).parent / "results"

colors = {rule: f"C{i}" for i, rule in enumerate(RULES)}

# On the periodic integrand the trapezoid and midpoint errors are equal in
# size, so they get different markers
marker_styles = {
    "trapezoid": {"marker": "o", "markersize": 9, "markerfacecolor": "none"},
    "midpoint": {"marker": "x", "markersize": 6},
    "simpson": {"marker": "o", "markersize": 5},
}
line_styles = {"trapezoid": "--", "midpoint": ":", "simpson": "--"}


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    rules = [str(rule) for rule in results["rules"]]
    sizes = results["sizes"]
    periodic_sizes = results["periodic_sizes"]

    # Figure 1: error against n for the smooth and square-root integrands
    fig1, axes1 = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, name in zip(axes1, ("smooth", "root")):
        problem = PROBLEMS[name]
        errors = results[f"errors_{name}"]
        for rule in problem["leading"]:
            ax.loglog(
                sizes,
                nonzero_abs(errors[rules.index(rule)]),
                marker="o",
                markersize=3,
                color=colors[rule],
                label=method_label(rule),
            )
        ax.set_xlabel("Number of slices n")
        ax.set_title(problem["title"])
        ax.grid(True, which="major", alpha=0.5)
    axes1[0].set_ylabel("Absolute error")
    # The left panel has every rule, so its entries serve both panels
    outside_legend(fig1, axes1[0])
    fig1.suptitle("Quadrature error against the number of slices")
    fig1.savefig(RESULTS / "order_plot.png", dpi=200)

    # Figure 2: error against n for the periodic integrand
    predicted = periodic_predictions(periodic_sizes)
    periodic_errors = results["errors_periodic"]
    fig2, ax2 = plt.subplots(figsize=(8, 4), layout="constrained")
    for rule in ("trapezoid", "midpoint", "simpson"):
        ax2.semilogy(
            periodic_sizes,
            nonzero_abs(periodic_errors[rules.index(rule)]),
            linestyle="none",
            color=colors[rule],
            label=f"{method_label(rule)}, measured",
            **marker_styles[rule],
        )
        ax2.semilogy(
            periodic_sizes,
            np.abs(predicted[rule]),
            linestyle=line_styles[rule],
            color=colors[rule],
            label=f"{method_label(rule)}, predicted",
        )
    ax2.set_ylim(1e-17, 1e1)
    ax2.set_xlabel("Number of slices n")
    ax2.set_ylabel("Absolute error")
    ax2.set_xticks(periodic_sizes)
    ax2.grid(True, which="major", alpha=0.5)
    outside_legend(fig2)
    fig2.suptitle("Quadrature error for exp(cos(x)) on [0, 2 pi]")
    fig2.savefig(RESULTS / "periodic_plot.png", dpi=200)

    plt.show()


if __name__ == "__main__":
    main()
