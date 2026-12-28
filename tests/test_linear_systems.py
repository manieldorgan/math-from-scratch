import numpy as np
import pytest
from scipy import linalg

from numerics.linalg.linear_systems import (
    cholesky,
    lu_factor,
    lu_solve,
    solve_triangular,
)


@pytest.fixture
def system():
    rng = np.random.default_rng(0)
    return rng.standard_normal((6, 6)), rng.standard_normal(6)


def unpack(lu, pivots):
    """Return P, L, and U as full matrices, with P A = L U."""
    n = lu.shape[0]
    lower = np.tril(lu, -1) + np.eye(n)
    upper = np.triu(lu)
    permutation = np.eye(n)
    for k, p in enumerate(pivots):
        permutation[[k, p]] = permutation[[p, k]]
    return permutation, lower, upper


# ---------- Known answers, worked out by hand ----------


# For [[4, 3], [6, 3]], the rows swap because 6 > 4. The multiplier is
# 4/6, and the remaining entry is 3 - (4/6) * 3 = 1.
def test_lu_factor_known_value():
    lu, pivots = lu_factor([[4.0, 3.0], [6.0, 3.0]])
    assert lu == pytest.approx(np.array([[6.0, 3.0], [2 / 3, 1.0]]))
    assert np.array_equal(pivots, [1, 1])


# A zero in the first pivot position needs a row swap. The solution of
# 2 x1 = 2 and x0 + x1 = 3 is x = (2, 1).
def test_solve_needs_pivoting():
    lu, pivots = lu_factor([[0.0, 2.0], [1.0, 1.0]])
    assert lu_solve(lu, pivots, [2.0, 3.0]) == pytest.approx(
        np.array([2.0, 1.0])
    )


def test_identity():
    lu, pivots = lu_factor(np.eye(4))
    assert np.array_equal(lu, np.eye(4))
    assert np.array_equal(pivots, np.arange(4))
    assert np.array_equal(
        lu_solve(lu, pivots, [1.0, 2.0, 3.0, 4.0]), [1, 2, 3, 4]
    )


# ---------- Properties that must always hold ----------


def test_factors_reproduce_matrix(system):
    A, _ = system
    permutation, lower, upper = unpack(*lu_factor(A))
    assert permutation @ A == pytest.approx(lower @ upper, abs=1e-12)


# Partial pivoting keeps every multiplier at most 1 in absolute value
def test_multipliers_are_bounded(system):
    A, _ = system
    lu, _ = lu_factor(A)
    assert np.all(np.abs(np.tril(lu, -1)) <= 1.0)


def test_solution_satisfies_system(system):
    A, b = system
    x = lu_solve(*lu_factor(A), b)
    assert A @ x == pytest.approx(b, abs=1e-12)


def test_one_factorization_serves_many_right_hand_sides(system):
    A, _ = system
    lu, pivots = lu_factor(A)
    for column in np.eye(6):
        x = lu_solve(lu, pivots, column)
        assert A @ x == pytest.approx(column, abs=1e-12)


def test_input_not_modified(system):
    A, b = system
    A_original, b_original = A.copy(), b.copy()
    lu, pivots = lu_factor(A)
    lu_original, pivots_original = lu.copy(), pivots.copy()
    lu_solve(lu, pivots, b)
    assert np.array_equal(A, A_original)
    assert np.array_equal(b, b_original)
    assert np.array_equal(lu, lu_original)
    assert np.array_equal(pivots, pivots_original)


# ---------- Agreement with a trusted library ----------


def test_solve_matches_numpy(system):
    A, b = system
    x = lu_solve(*lu_factor(A), b)
    assert x == pytest.approx(np.linalg.solve(A, b), rel=1e-10, abs=1e-12)


# SciPy calls LAPACK, which uses the same algorithm and pivot convention
def test_factorization_matches_scipy(system):
    A, _ = system
    lu, pivots = lu_factor(A)
    expected_lu, expected_pivots = linalg.lu_factor(A)
    assert lu == pytest.approx(expected_lu, rel=1e-10, abs=1e-12)
    assert np.array_equal(pivots, expected_pivots)


# ---------- Cholesky factorization and triangular solves ----------


@pytest.fixture
def positive_definite():
    B = np.random.default_rng(0).standard_normal((6, 6))
    return B @ B.T + np.eye(6)


# For [[4, 2], [2, 5]]: the first column is (2, 1), and the last entry is
# sqrt(5 - 1) = 2
def test_cholesky_known_value():
    L = cholesky([[4.0, 2.0], [2.0, 5.0]])
    assert L == pytest.approx(np.array([[2.0, 0.0], [1.0, 2.0]]))


def test_cholesky_properties(positive_definite):
    L = cholesky(positive_definite)
    assert L @ L.T == pytest.approx(positive_definite, abs=1e-12)
    assert np.all(np.triu(L, 1) == 0)
    assert np.all(np.diag(L) > 0)


def test_cholesky_matches_numpy(positive_definite):
    assert cholesky(positive_definite) == pytest.approx(
        np.linalg.cholesky(positive_definite), rel=1e-10, abs=1e-12
    )


def test_cholesky_input_not_modified(positive_definite):
    original = positive_definite.copy()
    cholesky(positive_definite)
    assert np.array_equal(positive_definite, original)


@pytest.mark.parametrize(
    "matrix",
    [[[1.0, 2.0], [2.0, 1.0]], np.zeros((2, 2)), [[-1.0]]],
    ids=["indefinite", "zero", "negative"],
)
def test_cholesky_not_positive_definite_raises(matrix):
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        cholesky(matrix)


def test_cholesky_not_symmetric_raises():
    with pytest.raises(ValueError, match="symmetric"):
        cholesky([[2.0, 1.0], [0.0, 2.0]])


# Lower: 2 x0 = 4, and x0 + 2 x1 = 5. Upper: 2 x1 = 4, and 2 x0 + x1 = 5.
def test_solve_triangular_known_values():
    lower = solve_triangular([[2.0, 0.0], [1.0, 2.0]], [4.0, 5.0], lower=True)
    upper = solve_triangular([[2.0, 1.0], [0.0, 2.0]], [5.0, 4.0])
    assert lower == pytest.approx(np.array([2.0, 1.5]))
    assert upper == pytest.approx(np.array([1.5, 2.0]))


# Entries on the other side of the diagonal are ignored
def test_solve_triangular_ignores_other_triangle(system):
    A, b = system
    upper = solve_triangular(A, b)
    lower = solve_triangular(A, b, lower=True)
    assert upper == pytest.approx(solve_triangular(np.triu(A), b), rel=1e-12)
    assert lower == pytest.approx(
        solve_triangular(np.tril(A), b, lower=True), rel=1e-12
    )


@pytest.mark.parametrize("lower", [False, True], ids=["upper", "lower"])
def test_solve_triangular_matches_scipy(system, lower):
    A, b = system
    expected = linalg.solve_triangular(A, b, lower=lower)
    assert solve_triangular(A, b, lower=lower) == pytest.approx(
        expected, rel=1e-10, abs=1e-12
    )


def test_solve_triangular_zero_diagonal_raises():
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        solve_triangular([[1.0, 2.0], [0.0, 0.0]], [1.0, 2.0])


def test_solve_triangular_wrong_length_raises():
    with pytest.raises(ValueError, match="b must have"):
        solve_triangular(np.eye(2), [1.0, 2.0, 3.0])


# ---------- Bad input and failures ----------


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: lu_factor(np.ones((2, 3))), "square"),
        (lambda: lu_factor([1.0, 2.0]), "square"),
        (lambda: lu_factor(np.empty((0, 0))), "empty"),
        (lambda: lu_factor([[1.0, np.nan], [0.0, 1.0]]), "finite"),
        (lambda: lu_factor([[1j, 0.0], [0.0, 1.0]]), "Complex"),
        (lambda: lu_solve(np.eye(2), [0, 1], [1.0, 2.0, 3.0]), "b must have"),
        (lambda: lu_solve(np.eye(2), [0, 1], [1.0, np.inf]), "finite"),
        (lambda: lu_solve(np.eye(2), [0, 1], [1j, 0.0]), "Complex"),
        (lambda: lu_solve(np.eye(2), [0], [1.0, 2.0]), "pivots must be"),
        (
            lambda: lu_solve(np.eye(2), [0.0, 1.0], [1.0, 2.0]),
            "pivots must be",
        ),
        (
            lambda: lu_solve(np.eye(2), [0, 5], [1.0, 2.0]),
            "pivots must satisfy",
        ),
        (
            lambda: lu_solve(np.eye(2), [0, 0], [1.0, 2.0]),
            "pivots must satisfy",
        ),
    ],
    ids=[
        "A-not-square",
        "A-1d",
        "A-empty",
        "A-nan",
        "A-complex",
        "b-length",
        "b-infinite",
        "b-complex",
        "pivots-length",
        "pivots-not-integer",
        "pivots-too-large",
        "pivots-too-small",
    ],
)
def test_invalid_input_raises(call, message):
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.parametrize(
    "matrix",
    [np.zeros((3, 3)), [[1.0, 2.0], [2.0, 4.0]]],
    ids=["zero", "rank-one"],
)
def test_singular_matrix_raises(matrix):
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        lu_factor(matrix)
