import operator

import numpy as np
import numpy.typing as npt
from numba import njit

__all__ = ["GS_VERSIONS", "gram_schmidt", "randconditioned"]

GS_VERSIONS = ["classical", "modified", "reorthogonalized"]

# Codes that the compiled kernel uses in place of the version names
_VERSION_CODES = {"classical": 0, "modified": 1, "reorthogonalized": 2}


def gram_schmidt(
    A: npt.ArrayLike, version: str = "modified"
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a QR factorization A = Q R by Gram-Schmidt orthogonalization.

    Works through the columns of A in order. Each column has its components
    along the earlier columns of Q removed, and what is left is normalized
    to give the next column of Q. The three versions differ in how the
    components are removed:

    - "classical": every coefficient is computed from the original column,
      and then all are subtracted.
    - "modified": each coefficient is computed from the partly reduced
      column and subtracted before the next one is computed.
    - "reorthogonalized": the classical step is applied twice.

    The versions agree in exact arithmetic. In floating point, with kappa
    the condition number of A and eps the machine epsilon, Q loses
    orthogonality by roughly kappa^2 * eps for "classical" and kappa * eps
    for "modified", and stays orthogonal to roughly eps for
    "reorthogonalized". The cost is of order m n^2.

    Parameters
    ----------
    A : array_like of shape (m, n)
        Real matrix with m >= n >= 1, finite entries, and linearly
        independent columns.
    version : {"classical", "modified", "reorthogonalized"}, default="modified"
        How the components along earlier columns are removed.

    Returns
    -------
    Q : ndarray of shape (m, n)
        Matrix whose columns are orthonormal in exact arithmetic.
    R : ndarray of shape (n, n)
        Upper triangular matrix with a positive diagonal.

    Raises
    ------
    ValueError
        If `version` is invalid, or if `A` has a complex dtype, is not 2-D,
        is empty, has more columns than rows, or contains NaN or infinite
        entries.
    numpy.linalg.LinAlgError
        If a column is reduced to exactly zero, so that `A` is rank
        deficient. Columns that are only nearly dependent are not detected.
    """
    if version not in GS_VERSIONS:
        raise ValueError(f"{version} is not a valid Gram-Schmidt version")
    if np.iscomplexobj(A):
        raise ValueError("Complex input not allowed")
    A = np.array(A, dtype=np.float64, order="C")
    if A.ndim != 2:
        raise ValueError("A must be a 2-D matrix")
    if A.size == 0:
        raise ValueError("A must not be empty")
    if A.shape[0] < A.shape[1]:
        raise ValueError("A must have at least as many rows as columns")
    if not np.all(np.isfinite(A)):
        raise ValueError("A must be finite")
    return _gram_schmidt_kernel(A, _VERSION_CODES[version])


def randconditioned(
    shape: tuple[int, int],
    condition: float,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a random matrix with a chosen condition number.

    Builds U S V^T, where U and V have orthonormal columns, taken from
    NumPy QR factorizations of matrices with standard normal entries, and
    S is diagonal with singular values spaced evenly on a logarithmic
    scale from 1 down to 1 / condition.

    Parameters
    ----------
    shape : tuple of int
        Shape (m, n) of the matrix, with m >= n >= 1.
    condition : float
        Ratio of the largest singular value to the smallest, at least 1 and
        finite. With n = 1 the only singular value is 1.
    rng : numpy.random.Generator, optional
        Random generator or seed.

    Returns
    -------
    A : ndarray of shape (m, n)
        The matrix.
    singular_values : ndarray of shape (n,)
        Its singular values, in decreasing order.

    Raises
    ------
    ValueError
        If `shape` is not two integers with m >= n >= 1, or if `condition`
        is below 1 or not finite.
    TypeError
        If an entry of `shape` is not an integer.
    """
    if len(shape) != 2:
        raise ValueError("shape must be (m, n)")
    m, n = operator.index(shape[0]), operator.index(shape[1])
    if n < 1 or m < n:
        raise ValueError("shape must satisfy m >= n >= 1")
    if not (np.isfinite(condition) and condition >= 1):
        raise ValueError("condition must be at least 1 and finite")
    rng = np.random.default_rng(rng)

    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    singular_values = np.logspace(0, -np.log10(condition), n)
    return (U * singular_values) @ V.T, singular_values


@njit
def _gram_schmidt_kernel(A, code):
    """Compiled Gram-Schmidt orthogonalization, without checks.

    Parameters
    ----------
    A : ndarray of shape (m, n), dtype float64
        Matrix with m >= n. Not modified.
    code : int
        0 for classical, 1 for modified, and 2 for reorthogonalized.

    Returns
    -------
    Q : ndarray of shape (m, n)
        The orthonormal columns.
    R : ndarray of shape (n, n)
        The upper triangular factor.

    Raises
    ------
    numpy.linalg.LinAlgError
        If a column is reduced to exactly zero.
    """
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    v = np.empty(m)
    coefficients = np.empty(n)
    for j in range(n):
        for k in range(m):
            v[k] = A[k, j]

        if code == 1:
            # Modified: use the partly reduced column for each coefficient
            for i in range(j):
                total = 0.0
                for k in range(m):
                    total += Q[k, i] * v[k]
                R[i, j] = total
                for k in range(m):
                    v[k] -= total * Q[k, i]
        else:
            # Classical: compute every coefficient, and then subtract.
            # The reorthogonalized version does this twice.
            sweeps = 1 if code == 0 else 2
            for sweep in range(sweeps):
                for i in range(j):
                    total = 0.0
                    for k in range(m):
                        total += Q[k, i] * v[k]
                    coefficients[i] = total
                for i in range(j):
                    R[i, j] += coefficients[i]
                    for k in range(m):
                        v[k] -= coefficients[i] * Q[k, i]

        norm = 0.0
        for k in range(m):
            norm += v[k] * v[k]
        norm = np.sqrt(norm)
        if norm == 0.0:
            raise np.linalg.LinAlgError("Matrix is rank deficient")
        R[j, j] = norm
        for k in range(m):
            Q[k, j] = v[k] / norm
    return Q, R
