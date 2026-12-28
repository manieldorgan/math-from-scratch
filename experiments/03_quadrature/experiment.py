import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from numerics.calc.quadrature import (
    riemann_sum,
    romberg,
    simpson,
    tangent_rule,
    trapezoid,
)

RESULTS = Path(__file__).parent / "results"

# Experiment variables. The experiment is deterministic, so it has no seed.
powers = range(1, 17)  # n = 2, 4, ..., 65536 slices
periodic_sizes = list(range(2, 26, 2))  # n = 2, 4, ..., 24 slices

# Orders are fitted where n >= fit_min_n and the error is above fit_floor,
# which keeps rounding error out of the fit
fit_min_n = 16
fit_floor = 1e-11

# Size at which each error is compared with its predicted leading term
reference_n = 256

# Aside: accuracy targets, and the Romberg levels tried
tolerances = [1e-4, 1e-8]
romberg_levels = range(1, 11)

# Riemann zeta function at -1/2, the constant in the trapezoid error for
# the square root
ZETA_HALF = -0.2078862249773546

RULES = ["Left", "Right", "Midpoint", "Tangent", "Trapezoid", "Simpson"]
colors = {rule: f"C{i}" for i, rule in enumerate(RULES)}

# Sample points used by each rule with n slices. The tangent rule also
# evaluates the derivative at n points.
evaluations = {
    "Left": lambda n: n,
    "Right": lambda n: n,
    "Midpoint": lambda n: n,
    "Tangent": lambda n: 2 * n,
    "Trapezoid": lambda n: n + 1,
    "Simpson": lambda n: n + 1,
}

# Each problem lists, per rule, the predicted leading error as
# (coefficient, order), meaning coefficient * h**order.
D = math.e - 1  # f(1) - f(0), f'(1) - f'(0), and f'''(1) - f'''(0) for exp
smooth = {
    "title": "exp(x) on [0, 1]",
    "f": np.exp,
    "fprime": np.exp,
    "a": 0.0,
    "b": 1.0,
    "exact": math.e - 1,
    "leading": {
        "Left": (-D / 2, 1),
        "Right": (D / 2, 1),
        "Midpoint": (-D / 24, 2),
        "Tangent": (-D / 6, 2),
        "Trapezoid": (D / 12, 2),
        "Simpson": (D / 180, 4),
    },
}
# The tangent rule is left out: the derivative is infinite at x = 0
root = {
    "title": "sqrt(x) on [0, 1]",
    "f": np.sqrt,
    "fprime": None,
    "a": 0.0,
    "b": 1.0,
    "exact": 2 / 3,
    "leading": {
        "Left": (-1 / 2, 1),
        "Right": (1 / 2, 1),
        "Midpoint": ((2**-0.5 - 1) * ZETA_HALF, 1.5),
        "Trapezoid": (ZETA_HALF, 1.5),
        "Simpson": ((4 - 2**1.5) / 3 * ZETA_HALF, 1.5),
    },
}


def periodic_f(x: np.ndarray) -> np.ndarray:
    """Return exp(cos(x)), which is smooth and has period 2 pi."""
    return np.exp(np.cos(x))


def periodic_fprime(x: np.ndarray) -> np.ndarray:
    """Return the derivative of exp(cos(x))."""
    return -np.sin(x) * np.exp(np.cos(x))


def bessel_i(k: int) -> float:
    """Return the modified Bessel function I_k(1), from its power series."""
    return math.fsum(
        math.exp(
            (2 * m + k) * math.log(0.5)
            - math.lgamma(m + 1)
            - math.lgamma(m + k + 1)
        )
        for m in range(30)
    )


def trapezoid_alias(n: int) -> float:
    """Return the predicted trapezoid error for exp(cos(x)) on [0, 2 pi].

    The Fourier coefficients of exp(cos(x)) are I_k(1), and the trapezoid
    rule with n slices picks up every coefficient whose index is a nonzero
    multiple of n.
    """
    return 4 * math.pi * math.fsum(bessel_i(j * n) for j in range(1, 41))


def apply_rule(rule: str, f, fprime, a: float, b: float, n: int) -> float:
    """Return the estimate of one rule with n slices."""
    if rule == "Tangent":
        return tangent_rule(f, fprime, a, b, n)
    if rule == "Trapezoid":
        return trapezoid(f, a, b, n)
    if rule == "Simpson":
        return simpson(f, a, b, n)
    return riemann_sum(f, a, b, n, rule.lower())


def sweep(problem: dict, sizes: list[int], rules: list[str]) -> dict:
    """Return each rule's signed errors (estimate minus exact) per size."""
    return {
        rule: np.array(
            [
                apply_rule(
                    rule,
                    problem["f"],
                    problem["fprime"],
                    problem["a"],
                    problem["b"],
                    n,
                )
                - problem["exact"]
                for n in sizes
            ]
        )
        for rule in rules
    }


def measured_order(sizes: np.ndarray, errors: np.ndarray) -> float:
    """Return the fitted order p, where the error shrinks like n**(-p)."""
    mask = (sizes >= fit_min_n) & (np.abs(errors) > fit_floor)
    if mask.sum() < 2:
        return float("nan")
    slope = np.polyfit(
        np.log10(sizes[mask]), np.log10(np.abs(errors[mask])), 1
    )[0]
    return -slope


def nonzero(errors: np.ndarray) -> np.ndarray:
    """Return |errors| with exact zeros as NaN, for a logarithmic axis."""
    magnitudes = np.abs(errors)
    return np.where(magnitudes == 0, np.nan, magnitudes)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)

    # ---------- Check with a known answer ----------

    # For x^2 on [0, 1], f'' is constant, so the trapezoid error is exactly
    # h^2 / 12 * (f'(1) - f'(0)) = 1/96 with four slices. Simpson's rule is
    # exact for cubics.
    trapezoid_error = trapezoid(lambda x: x**2, 0, 1, 4) - 1 / 3
    simpson_error = simpson(lambda x: x**3, 0, 1, 2) - 1 / 4
    print(
        f"Trapezoid error on x^2 (should be 1/96 = {1 / 96:.12f}): "
        f"{trapezoid_error:.12f}"
    )
    print(f"Simpson error on x^3 (should be 0): {simpson_error}\n")

    # ---------- Measurements: smooth and square-root integrands ----------

    sizes = [2**k for k in powers]
    size_array = np.array(sizes)
    reference_index = sizes.index(reference_n)

    errors = {}
    for problem in (smooth, root):
        title = problem["title"]
        errors[title] = sweep(problem, sizes, list(problem["leading"]))

        h = (problem["b"] - problem["a"]) / reference_n
        print(f"----- {title} -----")
        print(
            f"{'rule':<10} {'order':>7} {'predicted':>9} "
            f"{'error at n=' + str(reference_n):>16} {'leading term':>13} "
            f"{'ratio':>6}"
        )
        for rule, (coefficient, order) in problem["leading"].items():
            rule_errors = errors[title][rule]
            at_reference = rule_errors[reference_index]
            leading = coefficient * h**order
            print(
                f"{rule:<10} {measured_order(size_array, rule_errors):>7.3f} "
                f"{order:>9} {at_reference:>16.3e} {leading:>13.3e} "
                f"{at_reference / leading:>6.3f}"
            )
        print()

    # ---------- Measurements: periodic integrand ----------

    periodic = {
        "title": "exp(cos(x)) on [0, 2 pi]",
        "f": periodic_f,
        "fprime": periodic_fprime,
        "a": 0.0,
        "b": math.tau,
        "exact": math.tau * bessel_i(0),
    }
    periodic_errors = sweep(periodic, periodic_sizes, RULES)
    predicted = {
        "Trapezoid": np.array([trapezoid_alias(n) for n in periodic_sizes]),
        "Midpoint": np.array(
            [
                2 * trapezoid_alias(2 * n) - trapezoid_alias(n)
                for n in periodic_sizes
            ]
        ),
        "Simpson": np.array(
            [
                (4 * trapezoid_alias(n) - trapezoid_alias(n // 2)) / 3
                for n in periodic_sizes
            ]
        ),
    }

    print(f"----- {periodic['title']} -----")
    print(f"Exact integral, 2 pi I_0(1): {periodic['exact']:.15f}")
    print(
        f"{'n':>3} {'trapezoid':>11} {'predicted':>11} {'midpoint':>11} "
        f"{'predicted':>11} {'simpson':>11} {'predicted':>11}"
    )
    for k, n in enumerate(periodic_sizes):
        print(
            f"{n:>3} {periodic_errors['Trapezoid'][k]:>11.3e} "
            f"{predicted['Trapezoid'][k]:>11.3e} "
            f"{periodic_errors['Midpoint'][k]:>11.3e} "
            f"{predicted['Midpoint'][k]:>11.3e} "
            f"{periodic_errors['Simpson'][k]:>11.3e} "
            f"{predicted['Simpson'][k]:>11.3e}"
        )
    for rule in ("Left", "Right", "Tangent"):
        gap = np.max(
            np.abs(periodic_errors[rule] - periodic_errors["Trapezoid"])
        )
        print(
            f"Largest gap between {rule} and Trapezoid (should be about 0): "
            f"{gap:.2e}"
        )

    # ---------- Aside: cost to reach a tolerance ----------

    # Function evaluations needed on exp(x), using the smallest power of
    # two (or the smallest Romberg level) that meets each tolerance
    romberg_errors = [
        abs(romberg(np.exp, 0.0, 1.0, level) - smooth["exact"])
        for level in romberg_levels
    ]

    print("\n----- Aside: evaluations to reach a tolerance on exp(x) -----")
    print(f"{'rule':<10} " + " ".join(f"{tol:>12.0e}" for tol in tolerances))
    for rule in RULES:
        cells = []
        for tol in tolerances:
            reached = np.abs(errors[smooth["title"]][rule]) <= tol
            if reached.any():
                n = sizes[int(np.argmax(reached))]
                cells.append(f"{evaluations[rule](n):>12}")
            else:
                cells.append(f"{'not reached':>12}")
        print(f"{rule:<10} " + " ".join(cells))
    cells = []
    for tol in tolerances:
        reached = [error <= tol for error in romberg_errors]
        if any(reached):
            level = list(romberg_levels)[reached.index(True)]
            cells.append(f"{2 ** (level - 1) + 1:>12}")
        else:
            cells.append(f"{'not reached':>12}")
    print(f"{'Romberg':<10} " + " ".join(cells))

    # ---------- Plotting ----------

    # Figure 1: error against n for the smooth and square-root integrands
    fig1, axes1 = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, problem in zip(axes1, (smooth, root)):
        for rule in problem["leading"]:
            ax.loglog(
                sizes,
                nonzero(errors[problem["title"]][rule]),
                marker="o",
                markersize=3,
                color=colors[rule],
                label=rule,
            )
        ax.set_xlabel("Number of slices n")
        ax.set_title(problem["title"])
        ax.grid(True, which="major", alpha=0.5)
    axes1[0].set_ylabel("Absolute error")

    # The left panel has every rule, so its entries serve both panels
    handles, labels = axes1[0].get_legend_handles_labels()
    fig1.legend(handles, labels, loc="outside right center")
    fig1.suptitle("Quadrature error against the number of slices")
    fig1.savefig(RESULTS / "order_plot.png", dpi=200)

    # Figure 2: error against n for the periodic integrand. The trapezoid
    # and midpoint errors are equal in size, so they get different markers.
    marker_styles = {
        "Trapezoid": {
            "marker": "o",
            "markersize": 9,
            "markerfacecolor": "none",
        },
        "Midpoint": {"marker": "x", "markersize": 6},
        "Simpson": {"marker": "o", "markersize": 5},
    }
    line_styles = {"Trapezoid": "--", "Midpoint": ":", "Simpson": "--"}
    fig2, ax2 = plt.subplots(figsize=(8, 4), layout="constrained")
    for rule in ("Trapezoid", "Midpoint", "Simpson"):
        ax2.semilogy(
            periodic_sizes,
            nonzero(periodic_errors[rule]),
            linestyle="none",
            color=colors[rule],
            label=f"{rule}, measured",
            **marker_styles[rule],
        )
        ax2.semilogy(
            periodic_sizes,
            np.abs(predicted[rule]),
            linestyle=line_styles[rule],
            color=colors[rule],
            label=f"{rule}, predicted",
        )
    ax2.set_ylim(1e-17, 1e1)
    ax2.set_xlabel("Number of slices n")
    ax2.set_ylabel("Absolute error")
    ax2.set_xticks(periodic_sizes)
    ax2.grid(True, which="major", alpha=0.5)
    handles, labels = ax2.get_legend_handles_labels()
    fig2.legend(handles, labels, loc="outside right center")
    fig2.suptitle("Quadrature error for exp(cos(x)) on [0, 2 pi]")
    fig2.savefig(RESULTS / "periodic_plot.png", dpi=200)

    plt.show()


if __name__ == "__main__":
    main()
