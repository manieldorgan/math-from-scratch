"""Draw the figure of the Gram-Schmidt experiment from its saved results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from numerics.tools.plot import method_label, outside_legend
from numerics.tools.reporting import load_results

RESULTS = Path(__file__).parent / "results"

eps = np.finfo(np.float64).eps


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    methods = [str(method) for method in results["methods"]]
    conditions = results["conditions"]
    median_loss = np.median(results["losses"], axis=2)

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for i, method in enumerate(methods):
        ax.loglog(
            conditions,
            median_loss[i],
            marker="o",
            markersize=4,
            label=method_label(method),
        )
    ax.loglog(
        conditions,
        np.minimum(conditions**2 * eps, 1.0),
        color="black",
        linestyle="--",
        linewidth=1,
        label="Condition squared times eps",
    )
    ax.loglog(
        conditions,
        np.minimum(conditions * eps, 1.0),
        color="black",
        linestyle=":",
        linewidth=1,
        label="Condition times eps",
    )
    ax.set_xlabel("Condition number of A")
    ax.set_ylabel("Loss of orthogonality (median)")
    ax.grid(True, which="major", alpha=0.5)
    outside_legend(fig)
    fig.suptitle("Gram-Schmidt: loss of orthogonality against conditioning")
    fig.savefig(RESULTS / "orthogonality_plot.png", dpi=200)

    plt.show()


if __name__ == "__main__":
    main()
