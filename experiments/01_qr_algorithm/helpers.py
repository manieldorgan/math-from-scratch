"""Helpers used only by the QR algorithm experiment."""

import numpy as np


def history(distances: np.ndarray, i: int, j: int) -> np.ndarray:
    """Return the distance history of matrix i and version j, without padding."""
    row = distances[i, j]
    return row[~np.isnan(row)]


def predicted_rates(
    reference_eigs: np.ndarray, shift: float
) -> tuple[float, float, float]:
    """Return the predicted linear rates, from reference eigenvalues.

    Parameters
    ----------
    reference_eigs : ndarray
        Eigenvalues of the matrix from a trusted library.
    shift : float
        The eigenvalue that the shifted version found first, which is where
        its shift settles.

    Returns
    -------
    unshifted_rate : float
        The largest ratio of consecutive eigenvalues, by absolute value.
    shifted_rate : float
        The same ratio for the remaining eigenvalues minus the shift.
    settled_shift : float
        The reference eigenvalue closest to `shift`.
    """
    magnitudes = np.sort(np.abs(reference_eigs))
    unshifted_rate = (magnitudes[:-1] / magnitudes[1:]).max()

    settled_index = np.argmin(np.abs(reference_eigs - shift))
    settled_shift = reference_eigs[settled_index]
    gaps = np.sort(
        np.abs(np.delete(reference_eigs, settled_index) - settled_shift)
    )
    shifted_rate = (gaps[:-1] / gaps[1:]).max()
    return unshifted_rate, shifted_rate, settled_shift
