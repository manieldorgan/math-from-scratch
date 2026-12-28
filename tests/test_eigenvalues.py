import numpy as np
import pytest

from numerics.linalg.eigenstuff import (
    QR_VERSIONS,
    qr_eigvals,
)
from numerics.linalg.matrices import randiagonalizable

TOLERANCE = 1e-8  # convergence tolerance passed to qr_eigvals

# (matrix, eigenvalues worked out by hand in increasing order)
KNOWN_CASES = {
    "1x1": ([[5.0]], [5.0]),
    "2x2": ([[4.0, 1.0], [2.0, 3.0]], [2.0, 5.0]),
    "negative": ([[-4.0, 1.0], [2.0, -3.0]], [-5.0, -2.0]),
    "symmetric": (
        [[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]],
        [3 - np.sqrt(3), 3.0, 3 + np.sqrt(3)],
    ),
}


# A test that takes version as an argument runs once for each version
@pytest.fixture(params=QR_VERSIONS)
def version(request):
    return request.param


# A test that takes random_case as an argument runs once for each size
@pytest.fixture(params=[2, 3, 4, 5])
def random_case(request):
    """Return a random matrix with real eigenvalues, and those eigenvalues."""
    size = request.param
    return randiagonalizable((size, size), rng=0)


def eig_tolerance(A):
    """Return size * cond(V) * TOLERANCE, where V is NumPy's eigenvector matrix.

    By the Bauer-Fike theorem, the error in the eigenvalues can grow with the
    condition number of the eigenvectors, so a fixed tolerance would not be fair.
    """
    V = np.linalg.eig(A)[1]
    return len(A) * np.linalg.cond(V) * TOLERANCE


###
### Eigenvalues are correct
###


@pytest.mark.parametrize(
    "A, expected", KNOWN_CASES.values(), ids=KNOWN_CASES.keys()
)
def test_known_eigenvalues(A, expected, version):
    eigs, _ = qr_eigvals(A, TOLERANCE, version=version)
    assert np.sort(eigs) == pytest.approx(expected, abs=eig_tolerance(A))


def test_matches_eigenvalues_used_to_build_matrix(random_case, version):
    A, expected = random_case
    eigs, _ = qr_eigvals(A, TOLERANCE, version=version)
    assert np.sort(eigs) == pytest.approx(
        np.sort(expected), abs=eig_tolerance(A)
    )


def test_matches_numpy(random_case, version):
    A, _ = random_case
    eigs, _ = qr_eigvals(A, TOLERANCE, version=version)
    expected = np.sort(np.linalg.eigvals(A))
    assert np.sort(eigs) == pytest.approx(expected, abs=eig_tolerance(A))


def test_sum_is_trace_and_product_is_determinant(random_case, version):
    A, _ = random_case
    eigs, _ = qr_eigvals(A, TOLERANCE, version=version)
    assert np.sum(eigs) == pytest.approx(np.trace(A))
    assert np.prod(eigs) == pytest.approx(
        np.linalg.det(A), rel=eig_tolerance(A)
    )


###
### Distance history and step limit
###


def test_upper_triangular_takes_no_steps(version):
    A = np.array([[3.0, 1.0, 4.0], [0.0, 1.0, 5.0], [0.0, 0.0, 2.0]])
    eigs, distances = qr_eigvals(A, version=version)
    assert eigs == pytest.approx([2.0, 1.0, 3.0])  # bottom-right entry first
    assert distances == pytest.approx([0.0])


def test_distances_start_at_input_and_end_converged(random_case, version):
    A, _ = random_case
    _, distances = qr_eigvals(A, TOLERANCE, version=version)
    n_below = len(A) * (len(A) - 1) / 2  # number of below-diagonal entries

    assert distances[0] == pytest.approx(np.linalg.norm(np.tril(A, k=-1)))
    # Each entry is at most TOLERANCE, which bounds the Frobenius norm
    assert distances[-1] <= np.sqrt(n_below) * TOLERANCE


def test_distances_include_deflated_rows():
    # The last row is already below TOLERANCE, so it is deflated before any step
    A = [[4.0, 1.0, 0.0], [2.0, 3.0, 0.0], [1e-9, 1e-9, 1.0]]
    _, distances = qr_eigvals(A, TOLERANCE, version="shifted_deflation")
    assert distances[-1] >= np.sqrt(2) * 1e-9


def test_maxiter_is_exact(version):
    A = [[4.0, 1.0], [2.0, 3.0]]
    _, distances = qr_eigvals(A, version=version)
    steps = len(distances) - 1

    qr_eigvals(A, maxiter=steps, version=version)  # just enough steps
    with pytest.raises(np.linalg.LinAlgError):
        qr_eigvals(A, maxiter=steps - 1, version=version)


###
### Input handling
###


def test_input_not_modified(random_case, version):
    A, _ = random_case
    original = A.copy()
    qr_eigvals(A, version=version)
    assert np.array_equal(A, original)


@pytest.mark.parametrize(
    "A, message",
    [
        ([[1.0 + 0j, 2.0], [3.0, 4.0]], "Complex"),
        ([1.0, 2.0, 3.0], "not a matrix"),
        ([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], "not square"),
        ([[1.0, np.nan], [3.0, 4.0]], "finite"),
        ([[1.0, np.inf], [3.0, 4.0]], "finite"),
        (np.empty((0, 0)), "empty"),
    ],
    ids=["complex", "1d", "not_square", "nan", "inf", "empty"],
)
def test_invalid_matrix_raises(A, message):
    with pytest.raises(ValueError, match=message):
        qr_eigvals(A)


def test_invalid_version_raises():
    with pytest.raises(ValueError, match="not a valid"):
        qr_eigvals([[1.0]], version="not_a_version")


###
### Limitations
###


def test_complex_eigenvalues_raise(version):
    rotation = [[0.0, -1.0], [1.0, 0.0]]  # eigenvalues are i and -i
    with pytest.raises(np.linalg.LinAlgError):
        qr_eigvals(rotation, maxiter=100, version=version)


# The two tests below describe correct behavior that the code doesn't have yet.
# xfail means "expected to fail", and strict=True makes pytest report a failure
# once they start passing, as a reminder to remove the marker.


@pytest.mark.xfail(
    raises=np.linalg.LinAlgError,
    strict=True,
    reason="the bottom-right shift gets stuck on these matrices",
)
@pytest.mark.parametrize("shifted_version", ["shifted", "shifted_deflation"])
@pytest.mark.parametrize(
    "A, expected",
    [
        ([[1.0, 2.0], [2.0, 1.0]], [-1.0, 3.0]),
        (
            [[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]],
            [2 - np.sqrt(2), 2.0, 2 + np.sqrt(2)],
        ),
    ],
    ids=["2x2", "3x3"],
)
def test_shifted_converges_when_shift_is_stuck(A, expected, shifted_version):
    eigs, _ = qr_eigvals(A, TOLERANCE, version=shifted_version)
    assert np.sort(eigs) == pytest.approx(expected, abs=eig_tolerance(A))


@pytest.mark.xfail(
    raises=AssertionError,
    strict=True,
    reason="the tolerance is absolute, not relative to the matrix",
)
def test_small_matrix_is_accurate(version):
    A = 1e-9 * np.array([[4.0, 1.0], [2.0, 3.0]])
    eigs, _ = qr_eigvals(A, version=version)
    assert np.sort(eigs) == pytest.approx([2e-9, 5e-9], rel=1e-6, abs=0)


###
### randiagonalizable
###


def test_randiagonalizable_has_returned_eigenvalues():
    A, eigs = randiagonalizable((4, 4), rng=0)
    assert A.shape == (4, 4)
    assert np.all((eigs >= 1) & (eigs < 10))
    expected = np.sort(np.linalg.eigvals(A))
    assert np.sort(eigs) == pytest.approx(expected)


def test_randiagonalizable_is_reproducible():
    A, _ = randiagonalizable((4, 4), rng=0)
    same, _ = randiagonalizable((4, 4), rng=0)
    different, _ = randiagonalizable((4, 4), rng=1)
    assert np.array_equal(A, same)
    assert not np.array_equal(A, different)
