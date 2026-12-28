import math

import numpy as np
import pytest
from scipy import integrate

from numerics.calc.quadrature import (
    RIEMANN_RULES,
    lebesgue_sum,
    riemann_sum,
    romberg,
    simpson,
    tangent_rule,
    trapezoid,
)

EXP_INTEGRAL = math.e - 1  # integral of exp over [0, 1]


def square(x):
    return x**2


def double(x):
    return 2 * x


def line(x):
    return 3 * x - 1


def exp_error(rule, n):
    """Return the signed error of a rule on exp over [0, 1]."""
    if rule == "tangent":
        result = tangent_rule(np.exp, np.exp, 0, 1, n)
    elif rule == "trapezoid":
        result = trapezoid(np.exp, 0, 1, n)
    elif rule == "simpson":
        result = simpson(np.exp, 0, 1, n)
    else:
        result = riemann_sum(np.exp, 0, 1, n, rule)
    return result - EXP_INTEGRAL


# ---------- Known answers, worked out by hand ----------


# For f(x) = x^2 on [0, 1] with two slices, every value is exact in float64
@pytest.mark.parametrize(
    "compute, expected",
    [
        (lambda: riemann_sum(square, 0, 1, 2, "left"), 0.125),
        (lambda: riemann_sum(square, 0, 1, 2, "right"), 0.625),
        (lambda: riemann_sum(square, 0, 1, 2, "midpoint"), 0.3125),
        (lambda: tangent_rule(square, double, 0, 1, 2), 0.25),
        (lambda: trapezoid(square, 0, 1, 2), 0.375),
        (lambda: simpson(square, 0, 1, 2), 1 / 3),
        (lambda: romberg(square, 0, 1, 2), 1 / 3),
        (lambda: lebesgue_sum(lambda x: x, 0, 1, 4, 2), 0.3125),
    ],
    ids=[
        "left",
        "right",
        "midpoint",
        "tangent",
        "trapezoid",
        "simpson",
        "romberg",
        "lebesgue",
    ],
)
def test_known_values(compute, expected):
    assert compute() == pytest.approx(expected)


# The integral of 3x - 1 over [-1, 2] is 1.5, and these rules are exact for
# straight lines
@pytest.mark.parametrize(
    "compute",
    [
        lambda: riemann_sum(line, -1, 2, 5, "midpoint"),
        lambda: tangent_rule(line, lambda x: 3.0, -1, 2, 5),
        lambda: trapezoid(line, -1, 2, 5),
        lambda: simpson(line, -1, 2, 4),
        lambda: romberg(line, -1, 2, 3),
    ],
    ids=["midpoint", "tangent", "trapezoid", "simpson", "romberg"],
)
def test_exact_for_lines(compute):
    assert compute() == pytest.approx(1.5)


# Simpson's rule is exact for cubics
def test_simpson_exact_for_cubic():
    result = simpson(lambda x: x**3 - 2 * x + 1, -1, 2, 4)
    assert result == pytest.approx(3.75)


# Three Romberg levels give Boole's rule, which is exact up to degree 5
def test_romberg_exact_for_quintic():
    assert romberg(lambda x: x**5, 0, 1, 3) == pytest.approx(1 / 6)


# A scalar result is treated as a constant function
def test_constant_function():
    assert trapezoid(lambda x: 3.0, 0, 2, 10) == pytest.approx(6.0)
    assert lebesgue_sum(lambda x: 3.0, 0, 2, 10, 5) == pytest.approx(6.0)


# ---------- Convergence, from theory ----------


# Doubling n must divide the error by 2^order. At these sizes, rounding
# error is negligible.
@pytest.mark.parametrize(
    "rule, coarse, factor",
    [
        ("left", 50, 2.0),
        ("right", 50, 2.0),
        ("midpoint", 20, 4.0),
        ("tangent", 50, 4.0),
        ("trapezoid", 20, 4.0),
        ("simpson", 10, 16.0),
    ],
    ids=["left", "right", "midpoint", "tangent", "trapezoid", "simpson"],
)
def test_convergence_order(rule, coarse, factor):
    ratio = exp_error(rule, coarse) / exp_error(rule, 2 * coarse)
    assert ratio == pytest.approx(factor, rel=0.05)


# The leading trapezoid error is h^2 / 12 * (f'(b) - f'(a))
def test_trapezoid_leading_error():
    n = 100
    predicted = (1 / n) ** 2 / 12 * (math.e - 1)
    assert exp_error("trapezoid", n) == pytest.approx(predicted, rel=0.01)


# The midpoint error is half the trapezoid error with the opposite sign,
# and the tangent rule error is twice it with the opposite sign
@pytest.mark.parametrize(
    "rule, ratio",
    [("midpoint", -0.5), ("tangent", -2.0)],
    ids=["midpoint", "tangent"],
)
def test_error_relative_to_trapezoid(rule, ratio):
    n = 100
    measured = exp_error(rule, n) / exp_error("trapezoid", n)
    assert measured == pytest.approx(ratio, rel=0.02)


# ---------- Properties that must always hold ----------


def test_trapezoid_is_average_of_left_and_right():
    left = riemann_sum(np.sin, 0, 2, 7, "left")
    right = riemann_sum(np.sin, 0, 2, 7, "right")
    assert trapezoid(np.sin, 0, 2, 7) == pytest.approx(
        (left + right) / 2, rel=1e-12
    )


def test_simpson_combines_midpoint_and_trapezoid():
    midpoint = riemann_sum(np.sin, 0, 2, 6, "midpoint")
    trap = trapezoid(np.sin, 0, 2, 6)
    assert simpson(np.sin, 0, 2, 12) == pytest.approx(
        (2 * midpoint + trap) / 3, rel=1e-12
    )


# With the forward difference as the slope, the tangent rule's triangles
# end on the next sample, which gives the trapezoid rule
def test_tangent_rule_with_secant_slope_is_trapezoid():
    n = 10
    h = 1 / n
    result = tangent_rule(
        np.exp, lambda x: (np.exp(x + h) - np.exp(x)) / h, 0, 1, n
    )
    assert result == pytest.approx(trapezoid(np.exp, 0, 1, n), rel=1e-9)


@pytest.mark.parametrize(
    "compute",
    [
        lambda a, b: riemann_sum(np.exp, a, b, 8, "midpoint"),
        lambda a, b: trapezoid(np.exp, a, b, 8),
        lambda a, b: simpson(np.exp, a, b, 8),
        lambda a, b: romberg(np.exp, a, b, 4),
        lambda a, b: lebesgue_sum(np.exp, a, b, 8, 4),
    ],
    ids=["midpoint", "trapezoid", "simpson", "romberg", "lebesgue"],
)
def test_swapping_limits_changes_sign(compute):
    assert compute(2, 0.5) == pytest.approx(-compute(0.5, 2), rel=1e-12)


def test_left_sum_reversed_is_right_sum():
    reversed_left = riemann_sum(np.exp, 2, 0.5, 8, "left")
    right = riemann_sum(np.exp, 0.5, 2, 8, "right")
    assert reversed_left == pytest.approx(-right, rel=1e-12)


@pytest.mark.parametrize(
    "compute",
    [
        lambda: riemann_sum(np.exp, 1, 1, 4, "left"),
        lambda: tangent_rule(np.exp, np.exp, 1, 1, 4),
        lambda: trapezoid(np.exp, 1, 1, 4),
        lambda: simpson(np.exp, 1, 1, 4),
        lambda: romberg(np.exp, 1, 1, 4),
        lambda: lebesgue_sum(np.exp, 1, 1, 4, 3),
    ],
    ids=["riemann", "tangent", "trapezoid", "simpson", "romberg", "lebesgue"],
)
def test_zero_width_interval(compute):
    assert compute() == 0.0


def test_romberg_first_levels():
    one = romberg(np.exp, 0, 1, 1)
    two = romberg(np.exp, 0, 1, 2)
    assert one == pytest.approx(trapezoid(np.exp, 0, 1, 1), rel=1e-12)
    assert two == pytest.approx(simpson(np.exp, 0, 1, 2), rel=1e-12)


def test_default_riemann_rule_is_left():
    assert riemann_sum(np.exp, 0, 1, 5) == riemann_sum(np.exp, 0, 1, 5, "left")


def test_riemann_rules_constant():
    assert RIEMANN_RULES == ["left", "right", "midpoint"]


# Every rule must call f once on an array, not once per point
def test_function_is_called_with_arrays():
    shapes = []

    def recording(x):
        shapes.append(np.shape(x))
        return np.exp(x)

    riemann_sum(recording, 0, 1, 8, "midpoint")
    trapezoid(recording, 0, 1, 8)
    simpson(recording, 0, 1, 8)
    assert shapes == [(8,), (9,), (9,)]


# The function receives a copy, so changing it in place is harmless
def test_function_cannot_modify_nodes():
    def in_place(x):
        x *= 2
        return x

    expected = tangent_rule(double, lambda x: 2.0, 0, 1, 4)
    assert tangent_rule(in_place, lambda x: 2.0, 0, 1, 4) == expected


# The lower Lebesgue sum lies below the midpoint sum by at most
# (b - a) * (max - min) / levels
def test_lebesgue_sum_bounds():
    n, levels = 100, 1000
    midpoint = riemann_sum(np.sin, 0, math.pi, n, "midpoint")
    result = lebesgue_sum(np.sin, 0, math.pi, n, levels)
    assert midpoint - math.pi / levels - 1e-12 <= result <= midpoint + 1e-12


# ---------- Agreement with a trusted library ----------


def test_trapezoid_matches_scipy():
    x = np.linspace(0, 1, 11)
    expected = integrate.trapezoid(np.sin(x), x)
    assert trapezoid(np.sin, 0, 1, 10) == pytest.approx(expected, rel=1e-12)


def test_simpson_matches_scipy():
    x = np.linspace(0, 1, 11)
    expected = integrate.simpson(np.sin(x), x=x)
    assert simpson(np.sin, 0, 1, 10) == pytest.approx(expected, rel=1e-12)


def test_romberg_matches_scipy_quad():
    expected = integrate.quad(np.sin, 0, 1)[0]
    assert romberg(np.sin, 0, 1, 6) == pytest.approx(expected, rel=1e-10)


# ---------- Bad input ----------


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: riemann_sum(square, 0, 1, 4, "upper"), "not a valid"),
        (lambda: riemann_sum(square, 0, 1, 0), "positive"),
        (lambda: trapezoid(square, 0, 1, -3), "positive"),
        (lambda: simpson(square, 0, 1, 3), "even"),
        (lambda: romberg(square, 0, 1, 0), "positive"),
        (lambda: lebesgue_sum(square, 0, 1, 4, 0), "positive"),
        (lambda: trapezoid(square, 0, np.inf, 4), "finite"),
        (lambda: trapezoid(square, np.nan, 1, 4), "finite"),
        (lambda: trapezoid(square, 1j, 1, 4), "Complex"),
        (lambda: trapezoid(square, [0, 1], 1, 4), "not a scalar"),
        (lambda: trapezoid(lambda x: x[:-1], 0, 1, 4), "f must return"),
        (lambda: trapezoid(lambda x: [x, x], 0, 1, 4), "f must return"),
        (lambda: trapezoid(lambda x: 1j * x, 0, 1, 4), "Complex"),
        (
            lambda: tangent_rule(square, lambda x: x[:-1], 0, 1, 4),
            "fprime must return",
        ),
        (lambda: lebesgue_sum(lambda x: np.inf, 0, 1, 4, 2), "finite"),
    ],
    ids=[
        "rule",
        "n-zero",
        "n-negative",
        "simpson-odd",
        "romberg-levels",
        "lebesgue-levels",
        "b-infinite",
        "a-nan",
        "a-complex",
        "a-not-scalar",
        "f-wrong-length",
        "f-wrong-shape",
        "f-returns-complex",
        "fprime-wrong-length",
        "lebesgue-infinite-value",
    ],
)
def test_invalid_input_raises(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_non_integer_count_raises():
    with pytest.raises(TypeError):
        trapezoid(square, 0, 1, 2.5)


# ---------- Known limitations ----------


# The integral of x^(-1/2) over [0, 1] is 2. The tolerance is loose because
# any rule converges slowly here; the point is that the result is infinite.
@pytest.mark.filterwarnings("ignore:divide by zero")
@pytest.mark.xfail(
    strict=True,
    reason="Endpoint singularities are not handled: the trapezoid rule "
    "evaluates f at the endpoint, where it is infinite.",
)
def test_integrable_endpoint_singularity():
    result = trapezoid(lambda x: x**-0.5, 0, 1, 100)
    assert result == pytest.approx(2.0, rel=0.1)
