import operator

import numpy as np
import numpy.typing as npt

from numerics.linalg.gram_schmidt import gram_schmidt
from numerics.linalg.linear_systems import (
    back_substitution_kernel,
    cholesky_kernel,
    forward_substitution_kernel,
)

__all__ = ["LS_METHODS", "lstsq", "polynomial_fit"]

LS_METHODS = ["normal", "qr"]


def lstsq(
    A: npt.ArrayLike, b: npt.ArrayLike, method: str = "qr"
) -> np.ndarray:
    """Solve a linear least squares problem, minimizing ||A x - b||.

    Two methods are available:

    - "normal": form the normal equations A^T A x = A^T b, and solve them
      with a Cholesky factorization and two triangular solves.
    - "qr": factor A = Q R with reorthogonalized Gram-Schmidt, and solve
      R x = Q^T b by back substitution.

    Forming A^T A squares the condition number kappa of A. For a problem
    with a small residual, the relative error of the solution is roughly
    kappa^2 * eps for "normal" and kappa * eps for "qr", where eps is the
    machine epsilon. The normal equations fail once kappa^2 * eps
    approaches 1.

    Parameters
    ----------
    A : array_like of shape (m, n)
        Real matrix with m >= n >= 1, finite entries, and linearly
        independent columns.
    b : array_like of shape (m,)
        Right-hand side, real and finite.
    method : {"normal", "qr"}, default="qr"
        How the problem is solved.

    Returns
    -------
    ndarray of shape (n,)
        The solution x that minimizes the 2-norm of A x - b.

    Raises
    ------
    ValueError
        If `method` is invalid, if `A` has a complex dtype, is not 2-D, is
        empty, has more columns than rows, or contains NaN or infinite
        entries, or if `b` has a complex dtype, does not have shape (m,),
        or contains NaN or infinite entries.
    numpy.linalg.LinAlgError
        If `A` is found to be rank deficient. For "normal" this also
        happens when `A` is so ill-conditioned that the computed A^T A is
        not positive definite.
    """
    if method not in LS_METHODS:
        raise ValueError(f"{method} is not a valid least squares method")
    if np.iscomplexobj(A) or np.iscomplexobj(b):
        raise ValueError("Complex input not allowed")
    A = np.array(A, dtype=np.float64, order="C")
    if A.ndim != 2:
        raise ValueError("A must be a 2-D matrix")
    if A.size == 0:
        raise ValueError("A must not be empty")
    if A.shape[0] < A.shape[1]:
        raise ValueError("A must have at least as many rows as columns")
    b = np.array(b, dtype=np.float64)
    if b.shape != (A.shape[0],):
        raise ValueError(f"b must have shape ({A.shape[0]},)")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
        raise ValueError("A and b must be finite")

    if method == "normal":
        factor = cholesky_kernel(np.ascontiguousarray(A.T @ A))
        y = forward_substitution_kernel(factor, A.T @ b)
        return back_substitution_kernel(np.ascontiguousarray(factor.T), y)

    Q, R = gram_schmidt(A, "reorthogonalized")
    return back_substitution_kernel(R, Q.T @ b)


def polynomial_fit(
    t: npt.ArrayLike, y: npt.ArrayLike, degree: int, method: str = "qr"
) -> np.ndarray:
    """Fit a polynomial to data by least squares.

    Builds the Vandermonde matrix with columns 1, t, t^2, ..., and solves
    the least squares problem for the coefficients with `lstsq`.

    Parameters
    ----------
    t : array_like of shape (m,)
        Sample points, real and finite, with at least degree + 1 distinct
        values.
    y : array_like of shape (m,)
        Data values at the sample points, real and finite.
    degree : int
        Degree of the polynomial, at least 0.
    method : {"normal", "qr"}, default="qr"
        Passed to `lstsq`.

    Returns
    -------
    ndarray of shape (degree + 1,)
        The coefficients, lowest power first, so that the fitted
        polynomial is c[0] + c[1] t + ... + c[degree] t^degree.

    Raises
    ------
    ValueError
        If `t` or `y` has a complex dtype, is not 1-D, or contains NaN or
        infinite entries, if they differ in length, if `degree` is
        negative, if there are fewer than degree + 1 points, or if `method`
        is invalid.
    numpy.linalg.LinAlgError
        If the Vandermonde matrix is found to be rank deficient.
    TypeError
        If `degree` is not an integer.
    """
    if np.iscomplexobj(t) or np.iscomplexobj(y):
        raise ValueError("Complex input not allowed")
    t = np.array(t, dtype=np.float64)
    y = np.array(y, dtype=np.float64)
    if t.ndim != 1 or y.ndim != 1:
        raise ValueError("t and y must be 1-D arrays")
    if t.size != y.size:
        raise ValueError("t and y must have the same length")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
        raise ValueError("t and y must be finite")
    degree = operator.index(degree)
    if degree < 0:
        raise ValueError("degree must be non-negative")
    if t.size < degree + 1:
        raise ValueError(
            f"A fit of degree {degree} needs at least {degree + 1} points"
        )
    return lstsq(np.vander(t, degree + 1, increasing=True), y, method)
