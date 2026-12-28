import numpy as np
import numpy.typing as npt
from numba import njit

__all__ = [
    "back_substitution_kernel",
    "cholesky",
    "cholesky_kernel",
    "forward_substitution_kernel",
    "lu_factor",
    "lu_factor_kernel",
    "lu_solve",
    "lu_solve_kernel",
    "solve_triangular",
]


def lu_factor(A: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Factor a square matrix as P A = L U, with partial pivoting.

    Gaussian elimination, where at each column the row with the largest
    entry in absolute value is swapped into the pivot position. L is lower
    triangular with ones on its diagonal, U is upper triangular, and P is
    the permutation from the row swaps. The cost is of order n^3.

    Parameters
    ----------
    A : array_like of shape (n, n)
        Real square matrix with n >= 1 and finite entries.

    Returns
    -------
    lu : ndarray of shape (n, n)
        U on and above the diagonal, and the entries of L below it. The
        unit diagonal of L is not stored.
    pivots : ndarray of shape (n,), dtype int64
        Row swaps: at step k, row k was swapped with row pivots[k].

    Raises
    ------
    ValueError
        If `A` has a complex dtype, is not a square 2-D matrix, is empty,
        or contains NaN or infinite entries.
    numpy.linalg.LinAlgError
        If `A` is exactly singular.
    """
    return lu_factor_kernel(_check_square(A, "A"))


def lu_solve(
    lu: npt.ArrayLike, pivots: npt.ArrayLike, b: npt.ArrayLike
) -> np.ndarray:
    """Solve A x = b from the LU factorization of A.

    Applies the row swaps to b, and then solves with L by forward
    substitution and with U by back substitution. The cost is of order
    n^2, so one factorization can serve many right-hand sides.

    Parameters
    ----------
    lu : array_like of shape (n, n)
        The factors, as returned by `lu_factor`.
    pivots : array_like of shape (n,)
        The row swaps, as returned by `lu_factor`.
    b : array_like of shape (n,)
        Right-hand side, real and finite.

    Returns
    -------
    ndarray of shape (n,)
        The solution x.

    Raises
    ------
    ValueError
        If `lu` is not a real, finite, square matrix, if `pivots` is not a
        1-D array of n integers with k <= pivots[k] < n, or if `b` has a
        complex dtype, does not have shape (n,), or contains NaN or
        infinite entries.
    """
    lu = _check_square(lu, "lu")
    n = lu.shape[0]

    pivots = np.asarray(pivots)
    if pivots.shape != (n,) or not np.issubdtype(pivots.dtype, np.integer):
        raise ValueError(f"pivots must be an array of {n} integers")
    if np.any(pivots < np.arange(n)) or np.any(pivots >= n):
        raise ValueError("pivots must satisfy k <= pivots[k] < n")

    if np.iscomplexobj(b):
        raise ValueError("Complex input not allowed")
    b = np.array(b, dtype=np.float64)
    if b.shape != (n,):
        raise ValueError(f"b must have shape ({n},)")
    if not np.all(np.isfinite(b)):
        raise ValueError("b must be finite")
    return lu_solve_kernel(lu, pivots.astype(np.int64), b)


def cholesky(A: npt.ArrayLike) -> np.ndarray:
    """Factor a symmetric positive definite matrix as A = L L^T.

    L is lower triangular with a positive diagonal. Each column of L
    follows from the earlier ones, at about half the cost of an LU
    factorization, and no pivoting is needed.

    Parameters
    ----------
    A : array_like of shape (n, n)
        Real symmetric positive definite matrix with n >= 1 and finite
        entries. Only its lower triangle is used in the factorization.

    Returns
    -------
    ndarray of shape (n, n)
        The lower triangular factor L.

    Raises
    ------
    ValueError
        If `A` has a complex dtype, is not a square 2-D matrix, is empty,
        contains NaN or infinite entries, or is not symmetric.
    numpy.linalg.LinAlgError
        If `A` is not positive definite, which shows up as a pivot that is
        zero or negative.
    """
    A = _check_square(A, "A")
    if np.max(np.abs(A - A.T)) > 1e-12 * np.max(np.abs(A)):
        raise ValueError("A must be symmetric")
    return cholesky_kernel(A)


def solve_triangular(
    T: npt.ArrayLike, b: npt.ArrayLike, lower: bool = False
) -> np.ndarray:
    """Solve T x = b for a triangular matrix T by substitution.

    Uses back substitution for an upper triangular matrix, and forward
    substitution for a lower triangular one. The cost is of order n^2.

    Parameters
    ----------
    T : array_like of shape (n, n)
        Real triangular matrix with n >= 1, finite entries, and a nonzero
        diagonal. Entries on the other side of the diagonal are ignored.
    b : array_like of shape (n,)
        Right-hand side, real and finite.
    lower : bool, default=False
        True if `T` is lower triangular, and False if it is upper
        triangular.

    Returns
    -------
    ndarray of shape (n,)
        The solution x.

    Raises
    ------
    ValueError
        If `T` is not a real, finite, square matrix, or if `b` has a
        complex dtype, does not have shape (n,), or contains NaN or
        infinite entries.
    numpy.linalg.LinAlgError
        If `T` has a zero on its diagonal.
    """
    T = _check_square(T, "T")
    b = _check_vector(b, T.shape[0])
    if np.any(np.diag(T) == 0):
        raise np.linalg.LinAlgError("Matrix is singular")
    if lower:
        return forward_substitution_kernel(T, b)
    return back_substitution_kernel(T, b)


@njit
def lu_factor_kernel(A):
    """Compiled LU factorization with partial pivoting, without checks.

    Parameters
    ----------
    A : ndarray of shape (n, n), dtype float64
        Square matrix. Not modified.

    Returns
    -------
    lu : ndarray of shape (n, n)
        U on and above the diagonal, and the entries of L below it.
    pivots : ndarray of shape (n,), dtype int64
        Row swaps: at step k, row k was swapped with row pivots[k].

    Raises
    ------
    numpy.linalg.LinAlgError
        If a pivot is exactly zero, so that `A` is singular.
    """
    n = A.shape[0]
    lu = A.copy()
    pivots = np.empty(n, dtype=np.int64)
    for k in range(n):
        # Find the largest entry on or below the diagonal in column k
        p = k
        largest = abs(lu[k, k])
        for i in range(k + 1, n):
            if abs(lu[i, k]) > largest:
                largest = abs(lu[i, k])
                p = i
        pivots[k] = p
        if largest == 0.0:
            raise np.linalg.LinAlgError("Matrix is singular")

        if p != k:
            for j in range(n):
                held = lu[k, j]
                lu[k, j] = lu[p, j]
                lu[p, j] = held

        for i in range(k + 1, n):
            factor = lu[i, k] / lu[k, k]
            lu[i, k] = factor
            for j in range(k + 1, n):
                lu[i, j] -= factor * lu[k, j]
    return lu, pivots


@njit
def lu_solve_kernel(lu, pivots, b):
    """Compiled solve from an LU factorization, without checks.

    Parameters
    ----------
    lu : ndarray of shape (n, n), dtype float64
        The factors from `lu_factor_kernel`.
    pivots : ndarray of shape (n,), dtype int64
        The row swaps from `lu_factor_kernel`.
    b : ndarray of shape (n,), dtype float64
        Right-hand side. Not modified.

    Returns
    -------
    ndarray of shape (n,)
        The solution of A x = b.
    """
    n = lu.shape[0]
    x = b.copy()
    for k in range(n):
        p = pivots[k]
        if p != k:
            held = x[k]
            x[k] = x[p]
            x[p] = held

    # Forward substitution with L, whose diagonal is all ones
    for i in range(n):
        total = x[i]
        for j in range(i):
            total -= lu[i, j] * x[j]
        x[i] = total

    # Back substitution with U
    for i in range(n - 1, -1, -1):
        total = x[i]
        for j in range(i + 1, n):
            total -= lu[i, j] * x[j]
        x[i] = total / lu[i, i]
    return x


@njit
def cholesky_kernel(A):
    """Compiled Cholesky factorization, without checks.

    Parameters
    ----------
    A : ndarray of shape (n, n), dtype float64
        Symmetric positive definite matrix. Only its lower triangle is
        read. Not modified.

    Returns
    -------
    ndarray of shape (n, n)
        The lower triangular factor L, with A = L L^T.

    Raises
    ------
    numpy.linalg.LinAlgError
        If a pivot is zero or negative, so that `A` is not positive
        definite.
    """
    n = A.shape[0]
    L = np.zeros((n, n))
    for j in range(n):
        total = A[j, j]
        for k in range(j):
            total -= L[j, k] * L[j, k]
        if total <= 0.0:
            raise np.linalg.LinAlgError("Matrix is not positive definite")
        L[j, j] = np.sqrt(total)
        for i in range(j + 1, n):
            total = A[i, j]
            for k in range(j):
                total -= L[i, k] * L[j, k]
            L[i, j] = total / L[j, j]
    return L


@njit
def forward_substitution_kernel(L, b):
    """Compiled solve of L x = b for lower triangular L, without checks.

    Parameters
    ----------
    L : ndarray of shape (n, n), dtype float64
        Lower triangular matrix with a nonzero diagonal. Entries above the
        diagonal are ignored.
    b : ndarray of shape (n,), dtype float64
        Right-hand side. Not modified.

    Returns
    -------
    ndarray of shape (n,)
        The solution x.
    """
    n = L.shape[0]
    x = np.empty(n)
    for i in range(n):
        total = b[i]
        for j in range(i):
            total -= L[i, j] * x[j]
        x[i] = total / L[i, i]
    return x


@njit
def back_substitution_kernel(U, b):
    """Compiled solve of U x = b for upper triangular U, without checks.

    Parameters
    ----------
    U : ndarray of shape (n, n), dtype float64
        Upper triangular matrix with a nonzero diagonal. Entries below the
        diagonal are ignored.
    b : ndarray of shape (n,), dtype float64
        Right-hand side. Not modified.

    Returns
    -------
    ndarray of shape (n,)
        The solution x.
    """
    n = U.shape[0]
    x = np.empty(n)
    for i in range(n - 1, -1, -1):
        total = b[i]
        for j in range(i + 1, n):
            total -= U[i, j] * x[j]
        x[i] = total / U[i, i]
    return x


def _check_square(A: npt.ArrayLike, name: str) -> np.ndarray:
    """Return a float64 copy of A, after checking that it is square.

    Parameters
    ----------
    A : array_like
        Matrix to check.
    name : str
        Name used in error messages.

    Returns
    -------
    ndarray of shape (n, n)
        A new C-ordered array.

    Raises
    ------
    ValueError
        If `A` has a complex dtype, is not a square 2-D matrix, is empty,
        or contains NaN or infinite entries.
    """
    if np.iscomplexobj(A):
        raise ValueError("Complex input not allowed")
    A = np.array(A, dtype=np.float64, order="C")
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"{name} must be a square matrix")
    if A.shape[0] == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(A)):
        raise ValueError(f"{name} must be finite")
    return A


def _check_vector(b: npt.ArrayLike, n: int) -> np.ndarray:
    """Return a float64 copy of b, after checking that it has length n.

    Parameters
    ----------
    b : array_like
        Right-hand side to check.
    n : int
        Required length.

    Returns
    -------
    ndarray of shape (n,)
        A new array.

    Raises
    ------
    ValueError
        If `b` has a complex dtype, does not have shape (n,), or contains
        NaN or infinite entries.
    """
    if np.iscomplexobj(b):
        raise ValueError("Complex input not allowed")
    b = np.array(b, dtype=np.float64)
    if b.shape != (n,):
        raise ValueError(f"b must have shape ({n},)")
    if not np.all(np.isfinite(b)):
        raise ValueError("b must be finite")
    return b
