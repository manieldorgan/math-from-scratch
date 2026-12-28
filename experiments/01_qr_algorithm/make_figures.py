"""Draw the figure of the QR algorithm experiment from its saved results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from helpers import history, predicted_rates

from numerics.tools.plot import method_label, outside_legend
from numerics.tools.reporting import load_results
from numerics.tools.stats import representative_index

RESULTS = Path(__file__).parent / "results"

# Step at which each reference line is anchored to its measured curve, and
# the factor by which it is raised above the curve for visibility
unsh_anchor = 25
sh_anchor = 15
lift = 3


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    versions = [str(version) for version in results["versions"]]
    tolerance = float(results["tolerance"])
    rep_idx = representative_index(results["steps"])

    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")

    # Distance from upper triangular form against step count, for the
    # representative matrix
    curves = {}
    for j, version in enumerate(versions):
        dists = history(results["distances"], rep_idx, j)
        curves[version] = dists
        step_arr = np.arange(len(dists))
        (line,) = ax.semilogy(
            step_arr,
            dists,
            label=method_label(version),
            marker="o",
            markevery=[-1],
        )

        # Label the final step
        ax.annotate(
            f"Step {step_arr[-1]}",
            (step_arr[-1], dists[-1]),
            textcoords="offset points",
            xytext=(-20, -15) if version == "unshifted" else (5, 5),
            color=line.get_color(),
        )

    # Reference lines with the predicted slopes
    first_found = results["eigs"][rep_idx, versions.index("shifted"), 0]
    unshifted_rate, shifted_rate, _ = predicted_rates(
        results["numpy_eigs"][rep_idx], first_found
    )

    unsh_dists = curves["unshifted"]
    unsh_steps = np.arange(unsh_anchor, len(unsh_dists))
    ax.semilogy(
        unsh_steps,
        lift
        * unsh_dists[unsh_anchor]
        * unshifted_rate ** (unsh_steps - unsh_anchor),
        color="black",
        linestyle="--",
        label=f"Predicted unshifted rate ({unshifted_rate:.3f} per step)",
    )

    sh_dists = curves["shifted"]
    sh_steps = np.arange(sh_anchor, len(sh_dists))
    ax.semilogy(
        sh_steps,
        lift * sh_dists[sh_anchor] * shifted_rate ** (sh_steps - sh_anchor),
        color="black",
        linestyle="-.",
        label=f"Predicted shifted rate ({shifted_rate:.3f} per step)",
    )

    ax.axhline(
        tolerance,
        color="grey",
        linestyle=":",
        label=f"Per entry tolerance ({tolerance})",
    )

    ax.set_xlabel("Step count")
    ax.set_ylabel("Frobenius norm of below diagonal part")
    ax.grid(True, which="both", alpha=0.5)
    outside_legend(fig)
    fig.suptitle("Convergence curve of representative matrix for each version")
    fig.savefig(RESULTS / "conv_plot.png", dpi=200)

    plt.show()


if __name__ == "__main__":
    main()
