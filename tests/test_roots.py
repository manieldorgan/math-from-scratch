import numpy as np
import pytest
from scipy import optimize

from numerics.roots import newton

SQRT2 = np.sqrt(2.0)


def square_minus_two(x):
    return x**2 - 2


def double(x):
    return 2 * x


# ---------- Known answers, worked out by hand ----------


# The tangent line of a straight line is the line itself, so one step
# lands on the root exactly: from 10, the step is (3 * 10 - 6) / 3 = 8
def test_linear_function_takes_one_step():
    root, history = newton(lambda x: 3 * x - 6, 10.0, lambda x: 3.0 + 0 * x)
    assert root == 2.0
    assert history[0] == 10.0
    assert history[1] == 2.0


# From x = 1, the first step for x^2 - 2 is (1 - 2) / 2 = -0.5
def test_first_step_by_hand():
    _, history = newton(square_minus_two, 1.0, double)
    assert history[1] == 1.5


def test_square_root_of_two():
    root, _ = newton(square_minus_two, 1.0, double)
    assert root == pytest.approx(SQRT2, rel=1e-12)


# ---------- Convergence, from theory ----------


# For x^2 - 2, each error e satisfies e_next = e^2 / (2 x) exactly, so
# convergence is quadratic
def test_quadratic_convergence():
    _, history = newton(square_minus_two, 1.0, double)
    errors = np.abs(history - SQRT2)
    assert errors[3] / errors[2] ** 2 == pytest.approx(
        1 / (2 * history[2]), rel=1e-6
    )


# ---------- Properties that must always hold ----------


def test_finite_difference_derivative_agrees_with_exact():
    exact, _ = newton(square_minus_two, 1.0, double)
    approximate, _ = newton(square_minus_two, 1.0)
    assert approximate == pytest.approx(exact, rel=1e-10)


def test_many_starting_points():
    x0 = np.array([[1.0, -1.0], [3.0, -0.5]])
    root, history = newton(square_minus_two, x0, double)
    expected = np.array([[SQRT2, -SQRT2], [SQRT2, -SQRT2]])
    assert root.shape == (2, 2)
    assert root == pytest.approx(expected, rel=1e-12)
    assert history.shape[1:] == (2, 2)
    assert np.array_equal(history[0], x0)
    assert np.array_equal(history[-1], root)


def test_scalar_input_gives_float():
    root, history = newton(square_minus_two, 1.0, double)
    assert isinstance(root, float)
    assert history.ndim == 1
    assert history[-1] == root


def test_start_at_root_stops_immediately():
    root, history = newton(lambda x: x**2, 0.0, double)
    assert root == 0.0
    assert len(history) == 2


def test_input_not_modified():
    x0 = np.array([1.0, -1.0])
    x0_original = x0.copy()
    newton(square_minus_two, x0, double)
    assert np.array_equal(x0, x0_original)


# ---------- Agreement with a trusted library ----------


def test_matches_scipy():
    def f(x):
        return np.cos(x) - x

    def fprime(x):
        return -np.sin(x) - 1

    root, _ = newton(f, 1.0, fprime)
    expected = optimize.newton(f, 1.0, fprime=fprime)
    assert root == pytest.approx(expected, rel=1e-10)


# ---------- Bad input and failures ----------


@pytest.mark.parametrize(
    "call, message",
    [
        (
            lambda: newton(square_minus_two, 1.0, double, tolerance=0),
            "positive",
        ),
        (
            lambda: newton(square_minus_two, 1.0, double, tolerance=np.inf),
            "positive",
        ),
        (lambda: newton(square_minus_two, 1.0, double, maxiter=0), "positive"),
        (lambda: newton(square_minus_two, 1j, double), "Complex"),
        (lambda: newton(square_minus_two, np.inf, double), "finite"),
        (lambda: newton(square_minus_two, [1.0, np.nan], double), "finite"),
        (lambda: newton(lambda x: x[:1], [1.0, 2.0], double), "f must return"),
        (
            lambda: newton(square_minus_two, [1.0, 2.0], lambda x: x[:1]),
            "fprime must return",
        ),
        (lambda: newton(lambda x: 1j * x, 1.0, double), "Complex"),
    ],
    ids=[
        "tolerance-zero",
        "tolerance-infinite",
        "maxiter-zero",
        "x0-complex",
        "x0-infinite",
        "x0-nan",
        "f-wrong-length",
        "fprime-wrong-length",
        "f-returns-complex",
    ],
)
def test_invalid_input_raises(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_non_integer_maxiter_raises():
    with pytest.raises(TypeError):
        newton(square_minus_two, 1.0, double, maxiter=2.5)


# The tangent line at x = 0 is horizontal, so it has no root
def test_zero_derivative_raises():
    with pytest.raises(ZeroDivisionError, match="Derivative is zero"):
        newton(square_minus_two, 0.0, double)


# For x^3 - 2x + 2, the iterates from 0 cycle between 0 and 1 forever
def test_cycle_raises():
    with pytest.raises(RuntimeError, match="not converged"):
        newton(lambda x: x**3 - 2 * x + 2, 0.0, lambda x: 3 * x**2 - 2)
