"""Draw the figures of the finite difference experiment from its saved results."""

from pathlib import Path

import matplotlib.pyplot as plt
from helpers import model_errors, summarize

from numerics.tools.plot import method_label, outside_legend
from numerics.tools.reporting import load_results

RESULTS = Path(__file__).parent / "results"

# Sizes shown in the step-size figure
plot_sizes = [1, 32, 1024]


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    summary = summarize(results)
    methods = [str(method) for method in results["methods"]]
    sizes = list(results["sizes"])
    steps = results["steps"]

    # Figure 1: error against step size for a few dimensions
    fig1, axes1 = plt.subplots(
        1, 2, figsize=(11, 4), sharey=True, layout="constrained"
    )
    for i, (ax, method) in enumerate(zip(axes1, methods)):
        for n in plot_sizes:
            j = sizes.index(n)
            (line,) = ax.loglog(
                steps, summary["pooled"][i, j], label=f"n = {n}"
            )
            ax.loglog(
                steps,
                model_errors(summary["rho"][j], method, steps),
                color=line.get_color(),
                linestyle="--",
                linewidth=1,
            )
        ax.plot([], [], color="black", linestyle="--", label="Model")
        ax.set_xlabel("Step size h")
        ax.set_title(f"{method_label(method)} difference")
        ax.grid(True, which="major", alpha=0.5)
    axes1[0].set_ylabel("Relative error of the gradient")
    outside_legend(fig1)
    fig1.suptitle("Gradient error against step size")
    fig1.savefig(RESULTS / "step_plot.png", dpi=200)

    # Figure 2: best step size and smallest error against dimension
    fig2, axes2 = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    panels = [
        ("best_steps", "model_steps", "Best step size h"),
        ("best_errors", "model_floors", "Smallest relative error"),
    ]
    for ax, (measured, model, ylabel) in zip(axes2, panels):
        for i, method in enumerate(methods):
            (line,) = ax.loglog(
                sizes,
                summary[measured][i],
                marker="o",
                linestyle="none",
                label=f"{method_label(method)}, measured",
            )
            ax.loglog(
                sizes,
                summary[model][i],
                color=line.get_color(),
                linestyle="--",
                label=f"{method_label(method)}, model",
            )
        ax.set_xlabel("Dimension n")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="major", alpha=0.5)
    outside_legend(fig2)
    fig2.suptitle(
        "Best step size and smallest gradient error against dimension"
    )
    fig2.savefig(RESULTS / "dimension_plot.png", dpi=200)

    plt.show()


if __name__ == "__main__":
    main()
