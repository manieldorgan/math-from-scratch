import numpy as np
import pytest

from numerics.linalg.matrices import (
    randconditioned,
    randiagonalizable,
    randiagonalizable_from_eigs,
)

# ---------- randiagonalizable ----------


# A 1 x 1 matrix P D P^{-1} is just its eigenvalue
def test_randiagonalizable_single_entry():
    A, eigs = randiagonalizable((1, 1), rng=0)
    assert A.shape == (1, 1)
    assert A[0, 0] == pytest.approx(eigs[0])


def test_randiagonalizable_shapes_and_range():
    A, eigs = randiagonalizable((5, 5), rng=0)
    assert A.shape == (5, 5)
    assert eigs.shape == (5,)
    assert A.dtype == np.float64
    assert np.all((eigs >= 1) & (eigs < 10))


def test_randiagonalizable_has_the_returned_eigenvalues():
    A, eigs = randiagonalizable((5, 5), rng=0)
    computed = np.sort(np.real(np.linalg.eigvals(A)))
    assert computed == pytest.approx(np.sort(eigs), rel=1e-8)


# The trace is the sum of the eigenvalues, and the determinant is their
# product
def test_randiagonalizable_trace_and_determinant():
    A, eigs = randiagonalizable((5, 5), rng=0)
    assert np.trace(A) == pytest.approx(eigs.sum(), rel=1e-10)
    assert np.linalg.det(A) == pytest.approx(eigs.prod(), rel=1e-8)


def test_randiagonalizable_seed():
    first, first_eigs = randiagonalizable((4, 4), rng=0)
    second, second_eigs = randiagonalizable((4, 4), rng=0)
    different, _ = randiagonalizable((4, 4), rng=1)
    assert np.array_equal(first, second)
    assert np.array_equal(first_eigs, second_eigs)
    assert not np.array_equal(first, different)


def test_randiagonalizable_accepts_generator():
    from_seed, _ = randiagonalizable((4, 4), rng=0)
    from_generator, _ = randiagonalizable((4, 4), rng=np.random.default_rng(0))
    assert np.array_equal(from_seed, from_generator)


def test_randiagonalizable_advances_the_generator():
    rng = np.random.default_rng(0)
    first, _ = randiagonalizable((4, 4), rng)
    second, _ = randiagonalizable((4, 4), rng)
    assert not np.array_equal(first, second)


# The eigenvector matrix must be drawn before the eigenvalues. Experiment
# 01 depends on this order, so changing it would change its matrices.
def test_randiagonalizable_draw_order():
    rng = np.random.default_rng(0)
    while True:
        P = rng.standard_normal(size=(4, 4))
        if np.linalg.cond(P) < 1000:
            break
    eigs = rng.uniform(1, 10, size=4)
    expected = P @ np.diag(eigs) @ np.linalg.inv(P)

    A, returned = randiagonalizable((4, 4), rng=0)
    assert np.array_equal(A, expected)
    assert np.array_equal(returned, eigs)


@pytest.mark.parametrize(
    "shape", [(2, 3), (3,), (0, 0)], ids=["not-square", "one-entry", "empty"]
)
def test_randiagonalizable_invalid_shape_raises(shape):
    with pytest.raises(ValueError, match="square"):
        randiagonalizable(shape, rng=0)


# ---------- randiagonalizable_from_eigs ----------


# With every eigenvalue equal to 2, P (2 I) P^{-1} is 2 I for any P
def test_from_eigs_repeated_eigenvalue():
    A, _ = randiagonalizable_from_eigs([2.0, 2.0, 2.0], rng=0)
    assert A == pytest.approx(2 * np.eye(3), abs=1e-10)


def test_from_eigs_single_eigenvalue():
    A, eigs = randiagonalizable_from_eigs([5.0], rng=0)
    assert A == pytest.approx(np.array([[5.0]]))
    assert np.array_equal(eigs, [5.0])


def test_from_eigs_has_the_given_eigenvalues():
    given = [-3.0, 0.5, 2.0, 7.0]
    A, eigs = randiagonalizable_from_eigs(given, rng=0)
    assert A.shape == (4, 4)
    assert np.array_equal(eigs, given)
    computed = np.sort(np.real(np.linalg.eigvals(A)))
    assert computed == pytest.approx(np.sort(given), rel=1e-8)


# A zero eigenvalue gives a singular matrix
def test_from_eigs_zero_eigenvalue():
    A, _ = randiagonalizable_from_eigs([0.0, 1.0, 2.0], rng=0)
    assert np.linalg.det(A) == pytest.approx(0.0, abs=1e-10)


# From the same seed, both functions draw the same eigenvector matrix
def test_from_eigs_matches_randiagonalizable():
    A, eigs = randiagonalizable((4, 4), rng=0)
    rebuilt, _ = randiagonalizable_from_eigs(eigs, rng=0)
    assert np.array_equal(rebuilt, A)


def test_from_eigs_returns_a_float_copy():
    given = np.array([1, 2, 3])
    _, eigs = randiagonalizable_from_eigs(given, rng=0)
    assert eigs.dtype == np.float64
    assert not np.shares_memory(eigs, given)

    _, from_list = randiagonalizable_from_eigs([1, 2, 3], rng=0)
    assert isinstance(from_list, np.ndarray)


def test_from_eigs_input_not_modified():
    given = np.array([1.0, 2.0, 3.0])
    original = given.copy()
    randiagonalizable_from_eigs(given, rng=0)
    assert np.array_equal(given, original)


def test_from_eigs_seed_and_default_generator():
    first, _ = randiagonalizable_from_eigs([1.0, 2.0], rng=0)
    second, _ = randiagonalizable_from_eigs([1.0, 2.0], rng=0)
    assert np.array_equal(first, second)

    # Leaving rng out must work, and gives a fresh random matrix
    A, _ = randiagonalizable_from_eigs([1.0, 2.0])
    assert A.shape == (2, 2)


@pytest.mark.parametrize(
    "eigs, message",
    [
        ([1j, 2.0], "Complex"),
        ([[1.0, 2.0]], "1-D"),
        ([], "1-D"),
        ([1.0, np.nan], "finite"),
        ([1.0, np.inf], "finite"),
    ],
    ids=["complex", "2d", "empty", "nan", "infinite"],
)
def test_from_eigs_invalid_input_raises(eigs, message):
    with pytest.raises(ValueError, match=message):
        randiagonalizable_from_eigs(eigs, rng=0)


# ---------- randconditioned ----------


def test_randconditioned_singular_values():
    A, singular_values = randconditioned((12, 6), 1e4, rng=0)
    assert A.shape == (12, 6)
    assert singular_values[0] == pytest.approx(1.0)
    assert singular_values[-1] == pytest.approx(1e-4)
    assert np.linalg.svd(A, compute_uv=False) == pytest.approx(
        singular_values, rel=1e-8
    )
    assert np.linalg.cond(A) == pytest.approx(1e4, rel=1e-6)


# With a condition number of 1, every singular value is 1, so the columns
# are orthonormal
def test_randconditioned_condition_one():
    A, singular_values = randconditioned((8, 4), 1.0, rng=0)
    assert np.array_equal(singular_values, np.ones(4))
    assert A.T @ A == pytest.approx(np.eye(4), abs=1e-12)


def test_randconditioned_single_column():
    A, singular_values = randconditioned((5, 1), 100.0, rng=0)
    assert np.array_equal(singular_values, [1.0])
    assert np.linalg.norm(A) == pytest.approx(1.0)


def test_randconditioned_square():
    A, _ = randconditioned((6, 6), 1e3, rng=0)
    assert A.shape == (6, 6)
    assert np.linalg.cond(A) == pytest.approx(1e3, rel=1e-6)


def test_randconditioned_seed():
    first, _ = randconditioned((6, 4), 100.0, rng=0)
    second, _ = randconditioned((6, 4), 100.0, rng=0)
    assert np.array_equal(first, second)


def test_randconditioned_accepts_generator():
    from_seed, _ = randconditioned((6, 4), 100.0, rng=0)
    from_generator, _ = randconditioned(
        (6, 4), 100.0, np.random.default_rng(0)
    )
    assert np.array_equal(from_seed, from_generator)


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: randconditioned((3,), 10.0), "shape must be"),
        (lambda: randconditioned((2, 3), 10.0), "m >= n >= 1"),
        (lambda: randconditioned((3, 0), 10.0), "m >= n >= 1"),
        (lambda: randconditioned((3, 2), 0.5), "at least 1"),
        (lambda: randconditioned((3, 2), np.inf), "at least 1"),
        (lambda: randconditioned((3, 2), np.nan), "at least 1"),
    ],
    ids=[
        "shape-length",
        "shape-wide",
        "shape-no-columns",
        "condition-small",
        "condition-infinite",
        "condition-nan",
    ],
)
def test_randconditioned_invalid_input_raises(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_randconditioned_non_integer_shape_raises():
    with pytest.raises(TypeError):
        randconditioned((3.5, 2), 10.0)
