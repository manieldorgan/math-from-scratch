"""Compute the statistics of the label propagation experiment from its saved results."""

from pathlib import Path

import numpy as np
from helpers import predicted_rate, predicted_steps, stages

from numerics.tools.plot import method_label
from numerics.tools.reporting import Report, load_results
from numerics.tools.stats import summarize

RESULTS = Path(__file__).parent / "results"


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    methods = [str(method) for method in results["methods"]]
    step_sizes = results["step_sizes"]
    mu = results["eigenvalues"]
    tolerance = float(results["tolerance"])
    initial_error = float(results["initial_error"])
    max_steps = int(results["max_steps"])
    measured_steps = results["measured_steps"]

    with Report(RESULTS / "analysis.txt") as report:
        report(
            f"Nodes: {int(results['n_points'])}, "
            f"unlabeled: {int(results['n_unlabeled'])}, "
            f"edges: {int(results['n_edges'])}"
        )
        report(f"Smallest eigenvalue of D^-1 L_UU: {mu[0]:.6e}")
        report(f"Largest eigenvalue of D^-1 L_UU: {mu[-1]:.6f}")

        # ---------- Checks with known answers ----------

        gap = np.max(
            np.abs(results["check_propagated"] - results["check_euler"])
        )
        report(
            "\nLabel propagation against forward Euler with h = 1, after 50 "
            f"steps (should be about 0): {gap:.2e}"
        )
        report(
            "Largest slope at the harmonic solution (should be about 0): "
            f"{np.max(np.abs(results['check_slope'])):.2e}"
        )

        # ---------- Convergence rates and steps ----------

        for i, method in enumerate(methods):
            report(f"\n----- {method_label(method)} -----")
            report(
                f"{'h':>7} {'rate':>10} {'predicted':>10} {'steps':>8} "
                f"{'predicted':>10}"
            )
            for j, h in enumerate(step_sizes):
                rate = predicted_rate(method, h, mu)
                needed = predicted_steps(rate, tolerance, initial_error)

                # Average factor per step over the second half of the run
                first, last = results["rate_steps"][i, j]
                first_error, last_error = results["rate_errors"][i, j]
                measured_rate = np.nan
                if rate < 1 and last - first >= 2 and first_error > 0:
                    measured_rate = (last_error / first_error) ** (
                        1 / (last - first)
                    )

                if np.isfinite(measured_steps[i, j]):
                    steps_text = f"{int(measured_steps[i, j]):>8}"
                elif rate < 1:
                    steps_text = f"{'> ' + str(max_steps):>8}"
                else:
                    steps_text = f"{'unstable':>8}"
                if np.isfinite(needed):
                    needed_text = f"{int(needed):>10}"
                else:
                    needed_text = f"{'unstable':>10}"
                report(
                    f"{h:>7g} {measured_rate:>10.6f} {rate:>10.6f} "
                    f"{steps_text} {needed_text}"
                )

        # Step sizes that theory says are best
        report(
            "\nPredicted best step size, forward Euler, 2 / (mu_min + mu_max): "
            f"{2 / (mu[0] + mu[-1]):.4f}"
        )
        report(
            "Predicted best step size, Crank-Nicolson, 2 / sqrt(mu_min mu_max): "
            f"{2 / np.sqrt(mu[0] * mu[-1]):.2f}"
        )

        report(
            "\n----- Fewest steps to the tolerance, over the step sizes tried -----"
        )
        for i, method in enumerate(methods):
            if not np.any(np.isfinite(measured_steps[i])):
                report(f"{method_label(method):<15} not reached")
                continue
            j = int(np.argmin(measured_steps[i]))
            line = (
                f"{method_label(method):<15} {int(measured_steps[i, j]):>6} steps "
                f"at h = {step_sizes[j]:g}"
            )
            if method in stages:
                evaluations = int(measured_steps[i, j]) * stages[method]
                line += f", {evaluations} evaluations of the right-hand side"
            report(line)

        # ---------- Accuracy ----------

        accuracies = results["accuracies"]
        means, ses = summarize(accuracies)
        report(
            "\n----- Accuracy of the harmonic solution, "
            f"{accuracies.shape[1]} trials -----"
        )
        report(
            f"{'labels per class':>16} {'mean':>8} {'std. error':>11} {'min':>8}"
        )
        for i, per_class in enumerate(results["label_counts"]):
            report(
                f"{per_class:>16} {means[i]:>8.4f} {ses[i]:>11.4f} "
                f"{accuracies[i].min():>8.4f}"
            )


if __name__ == "__main__":
    main()
