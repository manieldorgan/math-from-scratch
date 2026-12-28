"""Functions for generating matrices with various desired properties."""

import operator

import numpy as np
import numpy.typing as npt


# TODO: make it so this takes the eigenvalue range and sampling type as additional kwargs
def randiagonalizable(
    shape: tuple[int, int], rng: np.random.Generator = None
) -> tuple[np.ndarray, np.ndarray]:
    """Generate real eigenvalues and form a random diagonalizable matrix from them.

    Builds P D P^{-1}, where P has standard normal entries (resampled until
    its condition number is at most 1000, so the eigenvectors are not nearly
    dependent) and D is diagonal with eigenvalues drawn uniformly from
    [1, 10).

    Parameters
    ----------
    shape : tuple of int
        Shape of the matrix; must be square, (m, m).
    rng : numpy.random.Generator
        Random generator used for P and the eigenvalues.

    Returns
    -------
    A : ndarray of shape (m, m)
        The diagonalizable matrix P D P^{-1}.
    eigenvalues : ndarray of shape (m,)
        Its eigenvalues, in the order they appear in D.
    """
    rng = np.random.default_rng(rng)

    eigenrange = (1, 10)
    good_cond = False

    while not good_cond:
        P = rng.standard_normal(size=shape)
        cond = np.linalg.cond(P)

        if cond < 1000:
            good_cond = True

    eigs = rng.uniform(eigenrange[0], eigenrange[1], size=(shape[0],))
    D = np.diag(eigs)
    return P @ D @ np.linalg.inv(P), eigs


# TODO: make it so this takes sampling type as an additional kwarg
def randiagonalizable_from_eigs(
    eigs: npt.ArrayLike, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Form a random diagonalizable matrix from a list of real eigenvalues.

    Builds P D P^{-1}, where P has standard normal entries (resampled until
    its condition number is at most 1000, so the eigenvectors are not nearly
    dependent) and D is diagonal with eigenvalues from eigs.

    Parameters
    ----------
    eigs : 1D ArrayLike of length m
        The eigenvalues of the diagonal matrix D.
    rng : numpy.random.Generator
        Random generator used for P and the eigenvalues.

    Returns
    -------
    A : ndarray of shape (m, m)
        The diagonalizable matrix P D P^{-1}.
    eigenvalues : ndarray of shape (m,)
        Its eigenvalues, in the order they appear in D.
    """
    good_cond = False

    while not good_cond:
        P = rng.standard_normal(size=(len(eigs), len(eigs)))
        cond = np.linalg.cond(P)

        if cond < 1000:
            good_cond = True

    return P @ np.diag(eigs) @ np.linalg.inv(P), eigs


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
