import numpy as np
import pytest

from numerics.linalg.gram_schmidt import (
    GS_VERSIONS,
    gram_schmidt,
)
from numerics.linalg.matrices import randconditioned

# The Lauchli matrix: three nearly parallel columns. The square of DELTA is
# below the machine epsilon, so 1 + DELTA**2 rounds to 1.
DELTA = 1e-8
LAUCHLI = np.array(
    [
        [1.0, 1.0, 1.0],
        [DELTA, 0.0, 0.0],
        [0.0, DELTA, 0.0],
        [0.0, 0.0, DELTA],
    ]
)


def orthogonality_loss(Q):
    """Return the 2-norm of Q^T Q - I."""
    return np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]), 2)


# Every test that takes version as an argument runs once per version
@pytest.fixture(params=GS_VERSIONS)
def version(request):
    return request.param


@pytest.fixture
def well_conditioned():
    return np.random.default_rng(0).standard_normal((8, 5))


@pytest.fixture
def ill_conditioned():
    A, _ = randconditioned((30, 10), 1e6, rng=0)
    return A


# ---------- Known answers, worked out by hand ----------


# For [[3, 1], [4, 2]]: the first column has length 5, the second has
# component 2.2 along it, and what is left, (-0.32, 0.24), has length 0.4
def test_known_values(version):
    Q, R = gram_schmidt([[3.0, 1.0], [4.0, 2.0]], version)
    assert Q == pytest.approx(np.array([[0.6, -0.8], [0.8, 0.6]]))
    assert R == pytest.approx(np.array([[5.0, 2.2], [0.0, 0.4]]))


def test_identity(version):
    Q, R = gram_schmidt(np.eye(4), version)
    assert np.array_equal(Q, np.eye(4))
    assert np.array_equal(R, np.eye(4))


# On the Lauchli matrix, classical Gram-Schmidt computes the second and
# third columns of Q as (0, -1, 1, 0) and (0, -1, 0, 1) over sqrt(2), whose
# dot product is 1/2. The other versions keep them orthogonal.
def test_lauchli_matrix_classical():
    Q, _ = gram_schmidt(LAUCHLI, "classical")
    assert Q[:, 1] @ Q[:, 2] == pytest.approx(0.5)


@pytest.mark.parametrize("name", ["modified", "reorthogonalized"])
def test_lauchli_matrix_other_versions(name):
    Q, _ = gram_schmidt(LAUCHLI, name)
    assert abs(Q[:, 1] @ Q[:, 2]) < 1e-12


# ---------- Properties that must always hold ----------


def test_factors_reproduce_matrix(version, well_conditioned):
    Q, R = gram_schmidt(well_conditioned, version)
    assert Q @ R == pytest.approx(well_conditioned, abs=1e-12)


# The product Q R stays accurate even when Q is far from orthogonal
def test_factors_reproduce_ill_conditioned_matrix(version, ill_conditioned):
    Q, R = gram_schmidt(ill_conditioned, version)
    assert Q @ R == pytest.approx(ill_conditioned, abs=1e-12)


def test_columns_are_orthonormal(version, well_conditioned):
    Q, _ = gram_schmidt(well_conditioned, version)
    assert orthogonality_loss(Q) < 1e-12


def test_shapes_and_triangular_factor(version, well_conditioned):
    Q, R = gram_schmidt(well_conditioned, version)
    assert Q.shape == (8, 5)
    assert R.shape == (5, 5)
    assert np.all(np.tril(R, -1) == 0)
    assert np.all(np.diag(R) > 0)


def test_versions_agree_when_well_conditioned(well_conditioned):
    Q_modified, R_modified = gram_schmidt(well_conditioned, "modified")
    for name in ("classical", "reorthogonalized"):
        Q, R = gram_schmidt(well_conditioned, name)
        assert Q == pytest.approx(Q_modified, abs=1e-10)
        assert R == pytest.approx(R_modified, abs=1e-10)


def test_default_version_is_modified(well_conditioned):
    Q_default, R_default = gram_schmidt(well_conditioned)
    Q, R = gram_schmidt(well_conditioned, "modified")
    assert np.array_equal(Q_default, Q)
    assert np.array_equal(R_default, R)


def test_single_column(version):
    Q, R = gram_schmidt([[3.0], [4.0]], version)
    assert Q == pytest.approx(np.array([[0.6], [0.8]]))
    assert R == pytest.approx(np.array([[5.0]]))


def test_input_not_modified(version, well_conditioned):
    original = well_conditioned.copy()
    gram_schmidt(well_conditioned, version)
    assert np.array_equal(well_conditioned, original)


# ---------- Loss of orthogonality, from theory ----------


# With a condition number of 1e6, theory gives a loss of roughly 1e-4 for
# classical, 1e-10 for modified, and 1e-16 for reorthogonalized. The
# bounds below leave wide margins for the constants.
def test_loss_of_orthogonality_ordering(ill_conditioned):
    losses = {
        name: orthogonality_loss(gram_schmidt(ill_conditioned, name)[0])
        for name in GS_VERSIONS
    }
    assert losses["reorthogonalized"] < 1e-12
    assert losses["modified"] < 1e-7
    assert losses["classical"] > 10 * losses["modified"]
    assert losses["modified"] > losses["reorthogonalized"]


# ---------- The test matrix generator ----------


def test_randconditioned_singular_values():
    A, singular_values = randconditioned((12, 6), 1e4, rng=0)
    assert A.shape == (12, 6)
    assert singular_values[0] == pytest.approx(1.0)
    assert singular_values[-1] == pytest.approx(1e-4)
    assert np.linalg.svd(A, compute_uv=False) == pytest.approx(
        singular_values, rel=1e-8
    )
    assert np.linalg.cond(A) == pytest.approx(1e4, rel=1e-6)


def test_randconditioned_seed():
    first, _ = randconditioned((6, 4), 100.0, rng=0)
    second, _ = randconditioned((6, 4), 100.0, rng=0)
    assert np.array_equal(first, second)


def test_randconditioned_single_column():
    A, singular_values = randconditioned((5, 1), 100.0, rng=0)
    assert np.array_equal(singular_values, [1.0])
    assert np.linalg.norm(A) == pytest.approx(1.0)


# ---------- Agreement with a trusted library ----------


# NumPy's factors can differ in sign, so make the diagonal of R positive
def test_matches_numpy(version, well_conditioned):
    Q, R = gram_schmidt(well_conditioned, version)
    Q_numpy, R_numpy = np.linalg.qr(well_conditioned)
    signs = np.sign(np.diag(R_numpy))
    assert Q == pytest.approx(Q_numpy * signs, abs=1e-10)
    assert R == pytest.approx(R_numpy * signs[:, np.newaxis], abs=1e-10)


# ---------- Bad input and failures ----------


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: gram_schmidt(np.eye(2), "stable"), "not a valid"),
        (lambda: gram_schmidt([1.0, 2.0]), "2-D"),
        (lambda: gram_schmidt(np.empty((0, 0))), "empty"),
        (lambda: gram_schmidt(np.ones((2, 3))), "at least as many rows"),
        (lambda: gram_schmidt([[1.0, np.nan], [0.0, 1.0]]), "finite"),
        (lambda: gram_schmidt([[1j, 0.0], [0.0, 1.0]]), "Complex"),
        (lambda: randconditioned((3,), 10.0), "shape must be"),
        (lambda: randconditioned((2, 3), 10.0), "m >= n >= 1"),
        (lambda: randconditioned((3, 2), 0.5), "at least 1"),
        (lambda: randconditioned((3, 2), np.inf), "at least 1"),
    ],
    ids=[
        "version",
        "A-1d",
        "A-empty",
        "A-wide",
        "A-nan",
        "A-complex",
        "shape-length",
        "shape-wide",
        "condition-small",
        "condition-infinite",
    ],
)
def test_invalid_input_raises(call, message):
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.parametrize(
    "matrix",
    [[[0.0, 1.0], [0.0, 2.0]], [[1.0, 0.0], [2.0, 0.0]]],
    ids=["first-column", "second-column"],
)
def test_zero_column_raises(version, matrix):
    with pytest.raises(np.linalg.LinAlgError, match="rank deficient"):
        gram_schmidt(matrix, version)


# ---------- Known limitations ----------


@pytest.mark.xfail(
    strict=True,
    reason="Classical Gram-Schmidt loses orthogonality in proportion to "
    "the square of the condition number, which is 1e6 here.",
)
def test_classical_stays_orthogonal(ill_conditioned):
    Q, _ = gram_schmidt(ill_conditioned, "classical")
    assert orthogonality_loss(Q) < 1e-10
