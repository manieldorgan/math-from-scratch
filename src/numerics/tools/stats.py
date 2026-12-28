"""Statistics shared by the experiments."""

import warnings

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


def fitted_slope(
    x: npt.ArrayLike, y: npt.ArrayLike, mask: npt.ArrayLike | None = None
) -> float:
    """Return the least-squares slope of log10(y) against log10(x).

    For data that follow a power law y = c * x**p, the slope is p. A mask
    restricts the fit to part of the data, for example to leave out points
    dominated by rounding error.

    Parameters
    ----------
    x, y : array_like of shape (n,)
        The data. Entries used in the fit must be positive and finite.
    mask : array_like of bool, shape (n,), optional
        True for the entries to use. All entries are used if it is not
        given.

    Returns
    -------
    float
        The fitted slope, or NaN if fewer than two entries are used.

    Raises
    ------
    ValueError
        If `x` and `y` are not 1-D arrays of the same length, if `mask` has
        a different shape, or if an entry used in the fit is not positive
        and finite.
    """
    x = np.array(x, dtype=np.float64)
    y = np.array(y, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be 1-D arrays of the same length")
    keep = (
        np.ones(x.size, dtype=bool)
        if mask is None
        else np.array(mask, dtype=bool)
    )
    if keep.shape != x.shape:
        raise ValueError("mask must have the same shape as x")
    if keep.sum() < 2:
        return float("nan")

    used_x, used_y = x[keep], y[keep]
    valid = (
        np.isfinite(used_x) & np.isfinite(used_y) & (used_x > 0) & (used_y > 0)
    )
    if not np.all(valid):
        raise ValueError("Entries used in the fit must be positive and finite")
    return float(np.polyfit(np.log10(used_x), np.log10(used_y), 1)[0])


def summarize(values: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean and its standard error over the last axis.

    Parameters
    ----------
    values : array_like of shape (..., n_runs)
        One value per run, with at least two runs.

    Returns
    -------
    means : ndarray of shape (...)
        Mean over the runs.
    ses : ndarray of shape (...)
        Standard error of the mean: the sample standard deviation (ddof=1)
        divided by sqrt(n_runs).

    Raises
    ------
    ValueError
        If `values` has fewer than two entries along its last axis.
    """
    values = np.array(values, dtype=np.float64)
    if values.ndim == 0 or values.shape[-1] < 2:
        raise ValueError("values must have at least two runs on its last axis")
    n_runs = values.shape[-1]
    return values.mean(axis=-1), values.std(axis=-1, ddof=1) / np.sqrt(n_runs)


def median_of_successes(values: npt.ArrayLike) -> np.ndarray:
    """Return the median over the last axis, leaving out failed runs.

    Parameters
    ----------
    values : array_like of shape (..., n_runs)
        One value per run, with NaN marking a run that failed.

    Returns
    -------
    ndarray of shape (...)
        Median of the runs that are not NaN, or NaN where every run failed.

    Raises
    ------
    ValueError
        If `values` is a scalar.
    """
    values = np.array(values, dtype=np.float64)
    if values.ndim == 0:
        raise ValueError("values must have at least one axis")
    with warnings.catch_warnings():
        # NumPy warns when every run in a slice failed; NaN is what we want
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=-1)
