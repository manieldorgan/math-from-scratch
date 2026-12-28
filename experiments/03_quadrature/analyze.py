"""Compute the statistics of the quadrature experiment from its saved results."""

from pathlib import Path

import numpy as np
from helpers import PROBLEMS, evaluations, periodic_predictions

from numerics.tools.plot import method_label
from numerics.tools.reporting import Report, load_results
from numerics.tools.stats import fitted_slope

RESULTS = Path(__file__).parent / "results"

# Orders are fitted where n >= fit_min_n and the error is above fit_floor,
# which keeps rounding error out of the fit
fit_min_n = 16
fit_floor = 1e-11

# Size at which each error is compared with its predicted leading term
reference_n = 256

# Accuracy targets for the cost aside
tolerances = [1e-4, 1e-8]


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    rules = [str(rule) for rule in results["rules"]]
    sizes = results["sizes"]
    periodic_sizes = results["periodic_sizes"]
    reference_index = list(sizes).index(reference_n)

    with Report(RESULTS / "analysis.txt") as report:
        # ---------- Check with a known answer ----------

        report(
            f"Trapezoid error on x^2 (should be 1/96 = {1 / 96:.12f}): "
            f"{float(results['check_trapezoid']):.12f}"
        )
        report(
            f"Simpson error on x^3 (should be 0): {float(results['check_simpson'])}"
        )

        # ---------- Smooth and square-root integrands ----------

        for name in ("smooth", "root"):
            problem = PROBLEMS[name]
            errors = results[f"errors_{name}"]
            h = (problem["b"] - problem["a"]) / reference_n
            report(f"\n----- {problem['title']} -----")
            report(
                f"{'rule':<10} {'order':>7} {'predicted':>9} "
                f"{'error at n=' + str(reference_n):>16} {'leading term':>13} "
                f"{'ratio':>6}"
            )
            for rule, (coefficient, order) in problem["leading"].items():
                rule_errors = errors[rules.index(rule)]
                magnitudes = np.abs(rule_errors)
                mask = (sizes >= fit_min_n) & (magnitudes > fit_floor)
                measured_order = -fitted_slope(sizes, magnitudes, mask)
                at_reference = rule_errors[reference_index]
                leading = coefficient * h**order
                report(
                    f"{method_label(rule):<10} {measured_order:>7.3f} "
                    f"{order:>9} {at_reference:>16.3e} {leading:>13.3e} "
                    f"{at_reference / leading:>6.3f}"
                )

        # ---------- Periodic integrand ----------

        periodic_errors = results["errors_periodic"]
        predicted = periodic_predictions(periodic_sizes)
        report(f"\n----- {PROBLEMS['periodic']['title']} -----")
        report(
            f"Exact integral, 2 pi I_0(1): {float(results['exact_periodic']):.15f}"
        )
        report(
            f"{'n':>3} {'trapezoid':>11} {'predicted':>11} {'midpoint':>11} "
            f"{'predicted':>11} {'simpson':>11} {'predicted':>11}"
        )
        for k, n in enumerate(periodic_sizes):
            cells = []
            for rule in ("trapezoid", "midpoint", "simpson"):
                cells.append(f"{periodic_errors[rules.index(rule), k]:>11.3e}")
                cells.append(f"{predicted[rule][k]:>11.3e}")
            report(f"{n:>3} " + " ".join(cells))
        for rule in ("left", "right", "tangent"):
            gap = np.max(
                np.abs(
                    periodic_errors[rules.index(rule)]
                    - periodic_errors[rules.index("trapezoid")]
                )
            )
            report(
                f"Largest gap between {method_label(rule)} and Trapezoid "
                f"(should be about 0): {gap:.2e}"
            )

        # ---------- Aside: cost to reach a tolerance ----------

        # Sample points needed on exp(x), using the smallest power of two
        # (or the smallest Romberg level) that meets each tolerance
        smooth_errors = np.abs(results["errors_smooth"])
        romberg_errors = np.abs(results["romberg_errors"])
        romberg_levels = results["romberg_levels"]

        report(
            "\n----- Aside: evaluations to reach a tolerance on exp(x) -----"
        )
        report(
            f"{'rule':<10} " + " ".join(f"{tol:>12.0e}" for tol in tolerances)
        )
        for rule in rules:
            cells = []
            for tol in tolerances:
                reached = smooth_errors[rules.index(rule)] <= tol
                if reached.any():
                    n = int(sizes[np.argmax(reached)])
                    cells.append(f"{evaluations[rule](n):>12}")
                else:
                    cells.append(f"{'not reached':>12}")
            report(f"{method_label(rule):<10} " + " ".join(cells))
        cells = []
        for tol in tolerances:
            reached = romberg_errors <= tol
            if reached.any():
                level = int(romberg_levels[np.argmax(reached)])
                cells.append(f"{2 ** (level - 1) + 1:>12}")
            else:
                cells.append(f"{'not reached':>12}")
        report(f"{'Romberg':<10} " + " ".join(cells))


if __name__ == "__main__":
    main()
