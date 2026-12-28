"""Draw the figures of the label propagation experiment from its saved results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from helpers import predicted_rate, predicted_steps

from numerics.tools.plot import method_label, outside_legend
from numerics.tools.reporting import load_results
from numerics.tools.stats import summarize

RESULTS = Path(__file__).parent / "results"


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    methods = [str(method) for method in results["methods"]]
    colors = {method: f"C{i}" for i, method in enumerate(methods)}
    step_sizes = results["step_sizes"]
    mu = results["eigenvalues"]
    tolerance = float(results["tolerance"])
    initial_error = float(results["initial_error"])
    max_steps = int(results["max_steps"])

    # Figure 1: steps to the tolerance against step size. Unstable runs and
    # runs that did not reach the tolerance are not drawn.
    fig1, ax1 = plt.subplots(figsize=(8, 4), layout="constrained")
    for i, method in enumerate(methods):
        measured = results["measured_steps"][i]
        predicted = np.array(
            [
                predicted_steps(
                    predicted_rate(method, h, mu), tolerance, initial_error
                )
                for h in step_sizes
            ]
        )
        ax1.loglog(
            step_sizes,
            np.where(np.isfinite(measured), measured, np.nan),
            marker="o",
            linestyle="none",
            color=colors[method],
            label=f"{method_label(method)}, measured",
        )
        ax1.loglog(
            step_sizes,
            np.where(np.isfinite(predicted), predicted, np.nan),
            linestyle="--",
            color=colors[method],
            label=f"{method_label(method)}, predicted",
        )
    ax1.axhline(max_steps, color="grey", linestyle=":", label="Step limit")
    ax1.set_xlabel("Step size h")
    ax1.set_ylabel(f"Steps to reach an error of {tolerance:g}")
    ax1.grid(True, which="major", alpha=0.5)
    outside_legend(fig1)
    fig1.suptitle(
        "Label propagation as time stepping: steps to the steady state"
    )
    fig1.savefig(RESULTS / "steps_plot.png", dpi=200)

    # Figure 2: accuracy against the number of labels
    label_counts = results["label_counts"]
    means, ses = summarize(results["accuracies"])
    fig2, ax2 = plt.subplots(figsize=(6, 4), layout="constrained")
    ax2.errorbar(label_counts, means, yerr=ses, marker="o", capsize=3)
    ax2.set_xscale("log")
    ax2.set_xticks(label_counts)
    ax2.set_xticklabels([str(count) for count in label_counts])
    ax2.set_xlabel("Labels per class")
    ax2.set_ylabel("Accuracy on unlabeled nodes")
    ax2.grid(True, which="major", alpha=0.5)
    fig2.suptitle("Accuracy of the harmonic solution on two moons")
    fig2.savefig(RESULTS / "accuracy_plot.png", dpi=200)

    plt.show()


if __name__ == "__main__":
    main()
