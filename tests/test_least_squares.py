import numpy as np
import pytest

from numerics.linalg.least_squares import LS_METHODS, lstsq, polynomial_fit
from numerics.linalg.matrices import randconditioned


# Every test that takes method as an argument runs once per method
@pytest.fixture(params=LS_METHODS)
def method(request):
    return request.param


@pytest.fixture
def problem():
    rng = np.random.default_rng(0)
    return rng.standard_normal((20, 5)), rng.standard_normal(20)


def ill_conditioned_problem(condition):
    """Return A, b, and the exact solution of a zero-residual problem."""
    A, _ = randconditioned((30, 8), condition, rng=0)
    x = np.random.default_rng(1).standard_normal(8)
    return A, A @ x, x


# ---------- Known answers, worked out by hand ----------


# The best line through (0, 0), (1, 1), (2, 1). The normal equations are
# 3 c0 + 3 c1 = 2 and 3 c0 + 5 c1 = 3, so c1 = 1/2 and c0 = 1/6.
def test_known_values(method):
    A = [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]
    x = lstsq(A, [0.0, 1.0, 1.0], method)
    assert x == pytest.approx(np.array([1 / 6, 1 / 2]))


# The points (0, 1), (1, 3), (2, 5) lie exactly on the line 1 + 2 t
def test_exact_fit(method):
    coefficients = polynomial_fit([0.0, 1.0, 2.0], [1.0, 3.0, 5.0], 1, method)
    assert coefficients == pytest.approx(np.array([1.0, 2.0]))


# A square system with independent columns has a unique exact solution
def test_square_system(method):
    x = lstsq([[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0], method)
    assert x == pytest.approx(np.array([0.8, 1.4]))


# A fit of degree 0 is the mean of the data
def test_degree_zero_is_mean(method):
    coefficients = polynomial_fit(
        [0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 6.0, 7.0], 0, method
    )
    assert coefficients == pytest.approx(np.array([4.0]))


# ---------- Properties that must always hold ----------


# At the minimum, the residual is orthogonal to every column of A
def test_residual_is_orthogonal_to_columns(method, problem):
    A, b = problem
    x = lstsq(A, b, method)
    assert A.T @ (A @ x - b) == pytest.approx(np.zeros(5), abs=1e-10)


def test_solution_minimizes_residual(method, problem):
    A, b = problem
    x = lstsq(A, b, method)
    best = np.linalg.norm(A @ x - b)
    rng = np.random.default_rng(1)
    for _ in range(10):
        other = x + 0.1 * rng.standard_normal(5)
        assert np.linalg.norm(A @ other - b) >= best


def test_methods_agree(problem):
    A, b = problem
    assert lstsq(A, b, "normal") == pytest.approx(lstsq(A, b, "qr"), rel=1e-10)


def test_default_method_is_qr(problem):
    A, b = problem
    assert np.array_equal(lstsq(A, b), lstsq(A, b, "qr"))


def test_polynomial_fit_recovers_polynomial(method):
    t = np.linspace(-1, 1, 10)
    y = 1 + 2 * t - 3 * t**2
    coefficients = polynomial_fit(t, y, 2, method)
    assert coefficients == pytest.approx(np.array([1.0, 2.0, -3.0]), abs=1e-12)


def test_input_not_modified(method, problem):
    A, b = problem
    A_original, b_original = A.copy(), b.copy()
    lstsq(A, b, method)
    assert np.array_equal(A, A_original)
    assert np.array_equal(b, b_original)


# ---------- Accuracy, from theory ----------


# With a condition number of 1e6 and a zero residual, theory gives an error
# of roughly 1e-4 for the normal equations and 1e-10 for QR. The bounds
# below leave wide margins for the constants.
def test_qr_is_more_accurate_when_ill_conditioned():
    A, b, exact = ill_conditioned_problem(1e6)
    scale = np.linalg.norm(exact)
    qr_error = np.linalg.norm(lstsq(A, b, "qr") - exact) / scale
    normal_error = np.linalg.norm(lstsq(A, b, "normal") - exact) / scale
    assert qr_error < 1e-7
    assert normal_error > 10 * qr_error


# ---------- Agreement with a trusted library ----------


def test_lstsq_matches_numpy(method, problem):
    A, b = problem
    expected = np.linalg.lstsq(A, b, rcond=None)[0]
    assert lstsq(A, b, method) == pytest.approx(expected, rel=1e-8)


def test_polynomial_fit_matches_numpy(method):
    rng = np.random.default_rng(0)
    t = np.linspace(-1, 1, 30)
    y = rng.standard_normal(30)
    expected = np.polynomial.polynomial.polyfit(t, y, 4)
    assert polynomial_fit(t, y, 4, method) == pytest.approx(expected, rel=1e-8)


# ---------- Bad input and failures ----------


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: lstsq(np.eye(2), [1.0, 2.0], "svd"), "not a valid"),
        (lambda: lstsq([1.0, 2.0], [1.0, 2.0]), "2-D"),
        (lambda: lstsq(np.empty((0, 0)), []), "empty"),
        (lambda: lstsq(np.ones((2, 3)), [1.0, 2.0]), "at least as many rows"),
        (lambda: lstsq(np.eye(2), [1.0, 2.0, 3.0]), "b must have"),
        (lambda: lstsq([[1.0, np.nan], [0.0, 1.0]], [1.0, 2.0]), "finite"),
        (lambda: lstsq(np.eye(2), [1.0, np.inf]), "finite"),
        (lambda: lstsq(np.eye(2), [1j, 0.0]), "Complex"),
        (lambda: polynomial_fit([[0.0, 1.0]], [1.0, 2.0], 1), "1-D"),
        (lambda: polynomial_fit([0.0, 1.0], [1.0], 1), "same length"),
        (lambda: polynomial_fit([0.0, 1.0], [1.0, 2.0], -1), "non-negative"),
        (
            lambda: polynomial_fit([0.0, 1.0], [1.0, 2.0], 2),
            "at least 3 points",
        ),
        (lambda: polynomial_fit([0.0, np.nan], [1.0, 2.0], 1), "finite"),
    ],
    ids=[
        "method",
        "A-1d",
        "A-empty",
        "A-wide",
        "b-length",
        "A-nan",
        "b-infinite",
        "b-complex",
        "t-2d",
        "lengths",
        "degree-negative",
        "too-few-points",
        "t-nan",
    ],
)
def test_invalid_input_raises(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_non_integer_degree_raises():
    with pytest.raises(TypeError):
        polynomial_fit([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], 1.5)


def test_zero_column_raises(method):
    with pytest.raises(np.linalg.LinAlgError):
        lstsq([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], [1.0, 2.0, 3.0], method)


# ---------- Known limitations ----------


@pytest.mark.xfail(
    strict=True,
    reason="The normal equations square the condition number, which is 1e10 "
    "here, so the computed A^T A has no accurate digits left.",
)
def test_normal_equations_when_ill_conditioned():
    A, b, exact = ill_conditioned_problem(1e10)
    assert lstsq(A, b, "normal") == pytest.approx(exact, rel=1e-6)
