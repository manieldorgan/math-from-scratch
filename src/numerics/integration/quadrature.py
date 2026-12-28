import operator
from collections.abc import Callable

import numpy as np

__all__ = [
    "RIEMANN_RULES",
    "lebesgue_sum",
    "riemann_sum",
    "romberg",
    "simpson",
    "tangent_rule",
    "trapezoid",
]

RIEMANN_RULES = ["left", "right", "midpoint"]


def riemann_sum(
    f: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    n: int,
    rule: str = "left",
) -> float:
    """Approximate a definite integral with a Riemann sum.

    Splits [a, b] into n slices of equal width h = (b - a) / n and sums
    h * f(x) over one sample point x per slice. For a smooth integrand the
    error is O(h) for "left" and "right", and O(h^2) for "midpoint".

    Parameters
    ----------
    f : callable
        Vectorized function. It is called once with an ndarray of shape
        (n,) holding every sample point, and must return one real value per
        point. A scalar result is treated as a constant function.
    a, b : float
        Limits of integration, real and finite. If a > b, the result is the
        negative of the integral from b to a.
    n : int
        Number of slices, at least 1.
    rule : {"left", "right", "midpoint"}, default="left"
        Sample point in each slice: the end nearer `a`, the end nearer `b`,
        or the middle.

    Returns
    -------
    float
        The Riemann sum.

    Raises
    ------
    ValueError
        If `rule` is invalid, if `a` or `b` is not a real, finite scalar,
        if `n` is less than 1, or if `f` does not return one real value per
        point.
    TypeError
        If `n` is not an integer.
    """
    if rule not in RIEMANN_RULES:
        raise ValueError(f"{rule} is not a valid Riemann sum rule")
    a, b = _check_scalar(a, "a"), _check_scalar(b, "b")
    n = _check_count(n)

    h = (b - a) / n
    if rule == "midpoint":
        points = a + (np.arange(n) + 0.5) * h
    elif rule == "left":
        points = _nodes(a, b, n)[:-1]
    else:
        points = _nodes(a, b, n)[1:]
    return float(h * np.sum(_evaluate(f, points)))


def tangent_rule(
    f: Callable[[np.ndarray], np.ndarray],
    fprime: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    n: int,
) -> float:
    """Approximate a definite integral with tangent lines at left endpoints.

    Adds a triangle of area f'(x) * h^2 / 2 to each rectangle of the left
    Riemann sum, which integrates the tangent line at the left endpoint x
    of each slice exactly. For a smooth integrand the error is O(h^2),
    about twice that of the trapezoid rule and of the opposite sign.

    Parameters
    ----------
    f : callable
        Vectorized function. It is called once with an ndarray of shape
        (n,) and must return one real value per point. A scalar result is
        treated as a constant function.
    fprime : callable
        Derivative of `f`, with the same signature.
    a, b : float
        Limits of integration, real and finite. If a > b, the tangents are
        taken at the end of each slice nearer `a`.
    n : int
        Number of slices, at least 1.

    Returns
    -------
    float
        The approximate integral.

    Raises
    ------
    ValueError
        If `a` or `b` is not a real, finite scalar, if `n` is less than 1,
        or if `f` or `fprime` does not return one real value per point.
    TypeError
        If `n` is not an integer.
    """
    a, b = _check_scalar(a, "a"), _check_scalar(b, "b")
    n = _check_count(n)

    h = (b - a) / n
    points = _nodes(a, b, n)[:-1]
    rectangles = h * np.sum(_evaluate(f, points))
    triangles = 0.5 * h**2 * np.sum(_evaluate(fprime, points, name="fprime"))
    return float(rectangles + triangles)


def trapezoid(
    f: Callable[[np.ndarray], np.ndarray], a: float, b: float, n: int
) -> float:
    """Approximate a definite integral with the composite trapezoid rule.

    Joins the n + 1 equally spaced samples with straight lines and
    integrates the result. For a smooth integrand the error is O(h^2), with
    leading term h^2 / 12 * (f'(b) - f'(a)).

    Parameters
    ----------
    f : callable
        Vectorized function. It is called once with an ndarray of shape
        (n + 1,) and must return one real value per point. A scalar result
        is treated as a constant function.
    a, b : float
        Limits of integration, real and finite. If a > b, the result is the
        negative of the integral from b to a.
    n : int
        Number of slices, at least 1.

    Returns
    -------
    float
        The approximate integral.

    Raises
    ------
    ValueError
        If `a` or `b` is not a real, finite scalar, if `n` is less than 1,
        or if `f` does not return one real value per point.
    TypeError
        If `n` is not an integer.
    """
    a, b = _check_scalar(a, "a"), _check_scalar(b, "b")
    n = _check_count(n)

    h = (b - a) / n
    values = _evaluate(f, _nodes(a, b, n))
    total = 0.5 * values[0] + np.sum(values[1:-1]) + 0.5 * values[-1]
    return float(h * total)


def simpson(
    f: Callable[[np.ndarray], np.ndarray], a: float, b: float, n: int
) -> float:
    """Approximate a definite integral with the composite Simpson's rule.

    Fits a parabola through the samples of each pair of neighboring slices
    and integrates the result, which gives the weights 1, 4, 2, 4, ..., 2,
    4, 1 times h / 3. For a smooth integrand the error is O(h^4), with
    leading term h^4 / 180 * (f'''(b) - f'''(a)).

    Parameters
    ----------
    f : callable
        Vectorized function. It is called once with an ndarray of shape
        (n + 1,) and must return one real value per point. A scalar result
        is treated as a constant function.
    a, b : float
        Limits of integration, real and finite. If a > b, the result is the
        negative of the integral from b to a.
    n : int
        Number of slices, positive and even.

    Returns
    -------
    float
        The approximate integral.

    Raises
    ------
    ValueError
        If `a` or `b` is not a real, finite scalar, if `n` is less than 1
        or odd, or if `f` does not return one real value per point.
    TypeError
        If `n` is not an integer.
    """
    a, b = _check_scalar(a, "a"), _check_scalar(b, "b")
    n = _check_count(n)
    if n % 2 != 0:
        raise ValueError("n must be even for Simpson's rule")

    h = (b - a) / n
    values = _evaluate(f, _nodes(a, b, n))
    weights = np.ones(n + 1)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    return float(h / 3 * np.dot(weights, values))


def romberg(
    f: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    levels: int = 5,
) -> float:
    """Approximate a definite integral with Romberg integration.

    Computes trapezoid estimates with 1, 2, 4, ..., 2^(levels - 1) slices,
    reusing earlier samples, and applies Richardson extrapolation to cancel
    the h^2, h^4, ... error terms in turn. Two levels give Simpson's rule
    and three give Boole's rule.

    Parameters
    ----------
    f : callable
        Vectorized function. It is called once per level, with an ndarray
        holding that level's new sample points, and must return one real
        value per point. A scalar result is treated as a constant function.
    a, b : float
        Limits of integration, real and finite. If a > b, the result is the
        negative of the integral from b to a.
    levels : int, default=5
        Number of trapezoid estimates, at least 1. The rule uses
        2^(levels - 1) + 1 sample points in total.

    Returns
    -------
    float
        The most extrapolated estimate, the last diagonal entry of the
        Romberg table.

    Raises
    ------
    ValueError
        If `a` or `b` is not a real, finite scalar, if `levels` is less
        than 1, or if `f` does not return one real value per point.
    TypeError
        If `levels` is not an integer.
    """
    a, b = _check_scalar(a, "a"), _check_scalar(b, "b")
    levels = _check_count(levels, name="levels")

    h = b - a
    row = [0.5 * h * float(np.sum(_evaluate(f, np.array([a, b]))))]
    for k in range(1, levels):
        # Halve the step: the new samples are the midpoints of the old slices
        h /= 2
        points = a + (2 * np.arange(2 ** (k - 1)) + 1) * h
        new_row = [0.5 * row[0] + h * float(np.sum(_evaluate(f, points)))]
        for j in range(1, k + 1):
            new_row.append(
                new_row[j - 1] + (new_row[j - 1] - row[j - 1]) / (4**j - 1)
            )
        row = new_row
    return row[-1]


def lebesgue_sum(
    f: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    n: int,
    levels: int,
) -> float:
    """Approximate a definite integral with a lower Lebesgue sum.

    Slices the range of f, not its domain. The range of the sampled values
    is split into `levels` equal bands, and the sum adds, for each band,
    its lower value times the measure of the set where f lies in the band.
    That measure is estimated by counting samples at the midpoints of n
    equal slices of [a, b].

    Numerically this is the midpoint Riemann sum with every sample rounded
    down to the bottom of its band, so it lies below that sum by at most
    |b - a| * (max - min) / levels.

    Parameters
    ----------
    f : callable
        Vectorized function. It is called once with an ndarray of shape
        (n,) and must return one real, finite value per point. A scalar
        result is treated as a constant function.
    a, b : float
        Limits of integration, real and finite. If a > b, the result is the
        negative of the sum from b to a.
    n : int
        Number of sample points used to estimate measures, at least 1.
    levels : int
        Number of bands in the range, at least 1.

    Returns
    -------
    float
        The lower Lebesgue sum.

    Raises
    ------
    ValueError
        If `a` or `b` is not a real, finite scalar, if `n` or `levels` is
        less than 1, or if `f` does not return one real, finite value per
        point.
    TypeError
        If `n` or `levels` is not an integer.
    """
    a, b = _check_scalar(a, "a"), _check_scalar(b, "b")
    n = _check_count(n)
    levels = _check_count(levels, name="levels")

    h = (b - a) / n
    values = _evaluate(f, a + (np.arange(n) + 0.5) * h)
    if not np.all(np.isfinite(values)):
        raise ValueError("f must return finite values")

    low, high = values.min(), values.max()
    if high == low:
        return float((b - a) * low)

    band = (high - low) / levels
    # The largest sample sits on the top edge, so it goes in the last band
    index = np.minimum(
        np.floor((values - low) / band).astype(np.int64), levels - 1
    )
    measures = h * np.bincount(index, minlength=levels)
    band_values = low + band * np.arange(levels)
    return float(np.dot(band_values, measures))


def _nodes(a: float, b: float, n: int) -> np.ndarray:
    """Return the n + 1 equally spaced nodes from a to b.

    Parameters
    ----------
    a, b : float
        Checked limits of integration.
    n : int
        Checked number of slices.

    Returns
    -------
    ndarray of shape (n + 1,)
        The nodes, with `a` and `b` themselves as the first and last
        entries.
    """
    return np.linspace(a, b, n + 1)


def _evaluate(f: Callable, points: np.ndarray, name: str = "f") -> np.ndarray:
    """Call f once on every point, and check the result.

    Parameters
    ----------
    f : callable
        User function.
    points : ndarray of shape (m,)
        Sample points. `f` receives a copy, so it cannot modify them.
    name : str, default="f"
        Name used in error messages.

    Returns
    -------
    ndarray of shape (m,)
        The values as a new float64 array. A scalar result is repeated for
        every point.

    Raises
    ------
    ValueError
        If `f` returns complex values, or an array whose shape is neither
        scalar nor the shape of `points`.
    """
    values = np.asarray(f(points.copy()))
    if np.iscomplexobj(values):
        raise ValueError("Complex function values not allowed")
    if values.ndim == 0:
        values = np.broadcast_to(values, points.shape)
    if values.shape != points.shape:
        raise ValueError(f"{name} must return one real value per input point")
    return values.astype(np.float64)


def _check_scalar(x: float, name: str) -> float:
    """Return x as a float, after checking that it is a real, finite scalar.

    Parameters
    ----------
    x : float
        Value to check.
    name : str
        Name used in error messages.

    Returns
    -------
    float
        The value.

    Raises
    ------
    ValueError
        If `x` has a complex dtype, is not a scalar, or is NaN or infinite.
    """
    if np.iscomplexobj(x):
        raise ValueError("Complex input not allowed")
    x = np.array(x, dtype=np.float64)
    if x.ndim != 0:
        raise ValueError(f"{name} is not a scalar")
    if not np.isfinite(x):
        raise ValueError(f"{name} must be finite")
    return float(x)


def _check_count(n: int, name: str = "n") -> int:
    """Return n as an int, after checking that it is a positive integer.

    Parameters
    ----------
    n : int
        Count to check.
    name : str, default="n"
        Name used in error messages.

    Returns
    -------
    int
        The count.

    Raises
    ------
    ValueError
        If `n` is less than 1.
    TypeError
        If `n` is not an integer.
    """
    n = operator.index(n)
    if n < 1:
        raise ValueError(f"{name} must be a positive integer")
    return n
