import numpy as np
import numpy.typing as npt
from numba import njit

__all__ = ["lu_factor", "lu_factor_kernel", "lu_solve", "lu_solve_kernel"]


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
