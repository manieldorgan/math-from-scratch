"""Helpers used only by the quadrature experiment."""

import math

import numpy as np

from numerics.calc.quadrature import (
    riemann_sum,
    simpson,
    tangent_rule,
    trapezoid,
)

RULES = ["left", "right", "midpoint", "tangent", "trapezoid", "simpson"]

# Sample points used by each rule with n slices. The tangent rule also
# evaluates the derivative at n points.
evaluations = {
    "left": lambda n: n,
    "right": lambda n: n,
    "midpoint": lambda n: n,
    "tangent": lambda n: 2 * n,
    "trapezoid": lambda n: n + 1,
    "simpson": lambda n: n + 1,
}

# Riemann zeta function at -1/2, the constant in the trapezoid error for
# the square root
ZETA_HALF = -0.2078862249773546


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


# Each problem lists, per rule, the predicted leading error as
# (coefficient, order), meaning coefficient * h**order. A rule that is
# missing from "leading" is not run on that problem.
D = math.e - 1  # f(1) - f(0), f'(1) - f'(0), and f'''(1) - f'''(0) for exp
PROBLEMS = {
    "smooth": {
        "title": "exp(x) on [0, 1]",
        "f": np.exp,
        "fprime": np.exp,
        "a": 0.0,
        "b": 1.0,
        "exact": math.e - 1,
        "leading": {
            "left": (-D / 2, 1),
            "right": (D / 2, 1),
            "midpoint": (-D / 24, 2),
            "tangent": (-D / 6, 2),
            "trapezoid": (D / 12, 2),
            "simpson": (D / 180, 4),
        },
    },
    # The tangent rule is left out: the derivative is infinite at x = 0
    "root": {
        "title": "sqrt(x) on [0, 1]",
        "f": np.sqrt,
        "fprime": None,
        "a": 0.0,
        "b": 1.0,
        "exact": 2 / 3,
        "leading": {
            "left": (-1 / 2, 1),
            "right": (1 / 2, 1),
            "midpoint": ((2**-0.5 - 1) * ZETA_HALF, 1.5),
            "trapezoid": (ZETA_HALF, 1.5),
            "simpson": ((4 - 2**1.5) / 3 * ZETA_HALF, 1.5),
        },
    },
    "periodic": {
        "title": "exp(cos(x)) on [0, 2 pi]",
        "f": periodic_f,
        "fprime": periodic_fprime,
        "a": 0.0,
        "b": math.tau,
        "exact": math.tau * bessel_i(0),
    },
}


def apply_rule(rule: str, problem: dict, n: int) -> float:
    """Return the estimate of one rule with n slices on one problem."""
    f, a, b = problem["f"], problem["a"], problem["b"]
    if rule == "tangent":
        return tangent_rule(f, problem["fprime"], a, b, n)
    if rule == "trapezoid":
        return trapezoid(f, a, b, n)
    if rule == "simpson":
        return simpson(f, a, b, n)
    return riemann_sum(f, a, b, n, rule)


def trapezoid_alias(n: int) -> float:
    """Return the predicted trapezoid error for exp(cos(x)) on [0, 2 pi].

    The Fourier coefficients of exp(cos(x)) are I_k(1), and the trapezoid
    rule with n slices picks up every coefficient whose index is a nonzero
    multiple of n.
    """
    return 4 * math.pi * math.fsum(bessel_i(j * n) for j in range(1, 41))


def periodic_predictions(sizes: np.ndarray) -> dict:
    """Return the predicted periodic errors of three rules, for each size."""
    sizes = [int(n) for n in sizes]
    return {
        "trapezoid": np.array([trapezoid_alias(n) for n in sizes]),
        "midpoint": np.array(
            [2 * trapezoid_alias(2 * n) - trapezoid_alias(n) for n in sizes]
        ),
        "simpson": np.array(
            [
                (4 * trapezoid_alias(n) - trapezoid_alias(n // 2)) / 3
                for n in sizes
            ]
        ),
    }
