"""Functions for generating matrices with various desired properties."""

import operator

import numpy as np
import numpy.typing as npt


# TODO: make it so this takes the eigenvalue range and sampling type as additional kwargs
def randiagonalizable(
    shape: tuple[int, int], rng: np.random.Generator | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Generate real eigenvalues and form a random diagonalizable matrix from them.

    Builds P D P^{-1}, where P has standard normal entries (resampled until
    its condition number is below 1000, so the eigenvectors are not nearly
    dependent) and D is diagonal with eigenvalues drawn uniformly from
    [1, 10).

    Parameters
    ----------
    shape : tuple of int
        Shape of the matrix; must be square, (m, m).
    rng : numpy.random.Generator, optional
        Random generator or seed, used for P and the eigenvalues.

    Returns
    -------
    A : ndarray of shape (m, m)
        The diagonalizable matrix P D P^{-1}.
    eigenvalues : ndarray of shape (m,)
        Its eigenvalues, in the order they appear in D.

    Raises
    ------
    ValueError
        If `shape` is not two equal, positive integers.
    """

    if len(shape) != 2 or shape[0] != shape[1] or shape[0] < 1:
        raise ValueError("shape must be square, (m, m), with m >= 1")

    rng = np.random.default_rng(rng)
    eigenrange = (1, 10)

    P = _random_good_condition(shape[0], rng)
    eigs = rng.uniform(eigenrange[0], eigenrange[1], size=(shape[0],))
    return P @ np.diag(eigs) @ np.linalg.inv(P), eigs


# TODO: make it so this takes sampling type as an additional kwarg
def randiagonalizable_from_eigs(
    eigs: npt.ArrayLike, rng: np.random.Generator | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Form a random diagonalizable matrix with chosen real eigenvalues.

    Builds P D P^{-1}, where P has standard normal entries (resampled until
    its condition number is below 1000, so the eigenvectors are not nearly
    dependent) and D is diagonal with the given eigenvalues.

    Parameters
    ----------
    eigs : array_like of shape (m,)
        The eigenvalues, real and finite, with m >= 1.
    rng : numpy.random.Generator, optional
        Random generator or seed, used for P.

    Returns
    -------
    A : ndarray of shape (m, m)
        The diagonalizable matrix P D P^{-1}.
    eigenvalues : ndarray of shape (m,)
        A float64 copy of `eigs`, in the order they appear in D.

    Raises
    ------
    ValueError
        If `eigs` has a complex dtype, is not 1-D, is empty, or contains
        NaN or infinite entries.
    """
    if np.iscomplexobj(eigs):
        raise ValueError("Complex eigenvalues not allowed")
    eigs = np.array(eigs, dtype=np.float64)
    if eigs.ndim != 1 or eigs.size == 0:
        raise ValueError("eigs must be a non-empty 1-D array")
    if not np.all(np.isfinite(eigs)):
        raise ValueError("eigs must be finite")
    rng = np.random.default_rng(rng)

    P = _random_good_condition(eigs.size, rng)
    return P @ np.diag(eigs) @ np.linalg.inv(P), eigs


def _random_good_condition(m: int, rng: np.random.Generator) -> np.ndarray:
    """Return a random m x m matrix whose condition number is below 1000.

    Parameters
    ----------
    m : int
        Size of the matrix.
    rng : numpy.random.Generator
        Random generator.

    Returns
    -------
    ndarray of shape (m, m)
        A matrix with standard normal entries, resampled until its
        condition number is below 1000.
    """
    while True:
        P = rng.standard_normal(size=(m, m))
        if np.linalg.cond(P) < 1000:
            return P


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
