"""Statistics shared by the experiments."""

import numpy as np
import numpy.typing as npt
from scipy.stats import rankdata


def representative_index(scores: npt.ArrayLike) -> int:
    """Pick the case whose ranks lie closest to the median ranks.

    Each case is ranked within each column, with ties sharing their average
    rank. A case's distance is the sum, over the columns, of how far its
    rank is from the median rank. This gives a typical case to plot when
    several methods are compared on the same set of cases.

    Parameters
    ----------
    scores : array_like of shape (n_cases, n_methods)
        One score per case and method, such as a step count. An infinite
        score marks a failure, and a case with any failure is never chosen.

    Returns
    -------
    int
        Row index of the chosen case. Ties go to the lowest index.

    Raises
    ------
    ValueError
        If `scores` is not 2-D, is empty, contains NaN, or has a failure in
        every case.
    """
    scores = np.array(scores, dtype=np.float64)
    if scores.ndim != 2 or scores.size == 0:
        raise ValueError("scores must be a non-empty 2-D array")
    if np.any(np.isnan(scores)):
        raise ValueError("scores must not contain NaN")
    failed = np.any(np.isinf(scores), axis=1)
    if np.all(failed):
        raise ValueError("Every case has a failure")

    ranked = rankdata(scores, method="average", axis=0) - 1
    medians = np.median(ranked, axis=0)
    distances = np.sum(np.abs(ranked - medians), axis=1)
    distances[failed] = np.inf
    return int(np.argmin(distances))


def measured_rate(values: npt.ArrayLike, start: int, stop: int) -> float:
    """Return the average factor by which a sequence changes per step.

    This is the geometric mean of the ratios of consecutive values between
    two positions, (values[stop] / values[start]) ** (1 / (stop - start)).
    For an error that shrinks linearly it is the convergence rate.

    Parameters
    ----------
    values : array_like of shape (n,)
        The sequence, with positive entries at `start` and `stop`.
    start, stop : int
        Positions to compare, with 0 <= start < stop < n.

    Returns
    -------
    float
        The average factor per step.

    Raises
    ------
    ValueError
        If `values` is not 1-D, if the positions are out of order or out of
        range, or if either value is not positive.
    """
    values = np.array(values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("values must be a 1-D array")
    if not 0 <= start < stop < values.size:
        raise ValueError("start and stop must satisfy 0 <= start < stop < n")
    if not (values[start] > 0 and values[stop] > 0):
        raise ValueError("values[start] and values[stop] must be positive")
    return float((values[stop] / values[start]) ** (1 / (stop - start)))
