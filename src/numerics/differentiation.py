import operator
from collections.abc import Callable
from functools import partial

import numpy as np
import numpy.typing as npt

__all__ = [
    "FD_METHODS",
    "curl",
    "derivative",
    "directional_derivative",
    "divergence",
    "gradient",
    "hessian",
    "jacobian",
    "laplacian",
    "partial_derivative",
    "second_derivative",
]

FD_METHODS = ["forward", "backward", "central"]

_EPS = float(np.finfo(np.float64).eps)

# Default step for second differences, which balances a truncation error of
# order h^2 against a rounding error of order eps / h^2.
_SECOND_STEP = _EPS ** (1 / 4)


def derivative(
    f: Callable[[np.ndarray], np.ndarray],
    x: npt.ArrayLike,
    h: float | None = None,
    method: str = "central",
) -> float | np.ndarray:
    """Approximate the derivative of a function of one variable.

    Uses the difference quotient (f(x + h) - f(x)) / h for "forward",
    (f(x) - f(x - h)) / h for "backward", and (f(x + h) - f(x - h)) / (2h)
    for "central". The truncation error is O(h) for the one-sided methods
    and O(h^2) for the central method.

    Parameters
    ----------
    f : callable
        Vectorized function. It is called once with a 1-D ndarray holding
        every sample point, and must return one real value per point.
    x : float or array_like
        Point or points at which to differentiate, real and finite.
    h : float, optional
        Step size, positive and finite. The step is absolute: it is not
        scaled by the size of `x`. Defaults to eps**(1/2) for "forward" and
        "backward", and eps**(1/3) for "central", where eps is the float64
        machine epsilon.
    method : {"forward", "backward", "central"}, default="central"
        Difference scheme.

    Returns
    -------
    float or ndarray
        The approximate derivative at each point: a float if `x` is a
        scalar, and otherwise an array with the shape of `x`.

    Raises
    ------
    ValueError
        If `method` is invalid, if `h` is not a positive, finite number, if
        `x` has a complex dtype or contains NaN or infinite entries, if `h`
        is too small to change an entry of `x` in float64, or if `f` does
        not return one real value per point.
    """
    _check_method(method)
    h = _check_step(h, _default_step(method))
    x = _check_points(x)
    flat = x.ravel()

    if method == "central":
        start, end = _moved(flat, -h), _moved(flat, h)
    elif method == "forward":
        start, end = flat, _moved(flat, h)
    else:
        start, end = _moved(flat, -h), flat

    values = _evaluate_elementwise(f, np.concatenate([start, end]))
    m = flat.size
    return _match_shape((values[m:] - values[:m]) / (end - start), x)


def second_derivative(
    f: Callable[[np.ndarray], np.ndarray],
    x: npt.ArrayLike,
    h: float | None = None,
) -> float | np.ndarray:
    """Approximate the second derivative of a function of one variable.

    Uses the central second difference
    (f(x + h) - 2 f(x) + f(x - h)) / h^2, with truncation error O(h^2).

    Parameters
    ----------
    f : callable
        Vectorized function. It is called once with a 1-D ndarray holding
        every sample point, and must return one real value per point.
    x : float or array_like
        Point or points at which to differentiate, real and finite.
    h : float, optional
        Absolute step size, positive and finite. Defaults to eps**(1/4).

    Returns
    -------
    float or ndarray
        The approximate second derivative at each point: a float if `x` is
        a scalar, and otherwise an array with the shape of `x`.

    Raises
    ------
    ValueError
        If `h` is not a positive, finite number, if `x` has a complex dtype
        or contains NaN or infinite entries, if `h` is too small to change
        an entry of `x` in float64, or if `f` does not return one real
        value per point.
    """
    h = _check_step(h, _SECOND_STEP)
    x = _check_points(x)
    flat = x.ravel()

    upper, lower = _moved(flat, h), _moved(flat, -h)
    values = _evaluate_elementwise(f, np.concatenate([flat, upper, lower]))
    m = flat.size
    base, above, below = values[:m], values[m : 2 * m], values[2 * m :]
    return _match_shape(((above - base) + (below - base)) / h**2, x)


def partial_derivative(
    f: Callable[[np.ndarray], np.ndarray],
    x: npt.ArrayLike,
    i: int,
    h: float | None = None,
    method: str = "central",
) -> float:
    """Approximate one partial derivative of a scalar function on R^n.

    Applies the one-variable difference quotient to coordinate `i` and
    holds the other coordinates fixed.

    Parameters
    ----------
    f : callable
        Vectorized function. It is called once with an ndarray of shape
        (m, n) holding m points as rows, and must return an array of shape
        (m,) with one real value per point.
    x : array_like of shape (n,)
        Point at which to differentiate, with n >= 1 and finite entries.
        Converted to a float64 array.
    i : int
        Index of the coordinate, with 0 <= i < n.
    h : float, optional
        Absolute step size, positive and finite. Defaults to eps**(1/2) for
        "forward" and "backward", and eps**(1/3) for "central".
    method : {"forward", "backward", "central"}, default="central"
        Difference scheme.

    Returns
    -------
    float
        The approximate partial derivative of f with respect to x[i].

    Raises
    ------
    ValueError
        If `method` is invalid, if `h` is not a positive, finite number, if
        `x` has a complex dtype, is not 1-D, is empty, or contains NaN or
        infinite entries, if `h` is too small to change `x[i]` in float64,
        or if `f` does not return one real value per point.
    IndexError
        If `i` is not in the range 0 <= i < n.
    TypeError
        If `i` is not an integer.
    """
    _check_method(method)
    h = _check_step(h, _default_step(method))
    x = _check_point(x)
    i = operator.index(i)
    if not 0 <= i < x.size:
        raise IndexError(
            f"Index {i} is out of range for a point of length {x.size}"
        )

    if method == "central":
        start, end = _step(x, i, -h), _step(x, i, h)
    elif method == "forward":
        start, end = x, _step(x, i, h)
    else:
        start, end = _step(x, i, -h), x

    values = _evaluate_scalar(f, np.stack([start, end]))
    return float((values[1] - values[0]) / (end[i] - start[i]))


def directional_derivative(
    f: Callable[[np.ndarray], np.ndarray],
    x: npt.ArrayLike,
    v: npt.ArrayLike,
    h: float | None = None,
    method: str = "central",
) -> float:
    """Approximate the derivative of a scalar function along a vector.

    Differentiates t -> f(x + t v) at t = 0 with a single difference
    quotient, so it uses two points in any dimension. The vector `v` is not
    normalized: the result approximates the dot product of the gradient
    with `v`.

    Parameters
    ----------
    f : callable
        Vectorized function. It is called once with an ndarray of shape
        (m, n) holding m points as rows, and must return an array of shape
        (m,) with one real value per point.
    x : array_like of shape (n,)
        Point at which to differentiate, with n >= 1 and finite entries.
    v : array_like of shape (n,)
        Direction, with finite entries. The zero vector gives 0.
    h : float, optional
        Absolute step size in t, positive and finite. Defaults to
        eps**(1/2) for "forward" and "backward", and eps**(1/3) for
        "central".
    method : {"forward", "backward", "central"}, default="central"
        Difference scheme.

    Returns
    -------
    float
        The approximate directional derivative.

    Raises
    ------
    ValueError
        If `method` is invalid, if `h` is not a positive, finite number, if
        `x` or `v` has a complex dtype, is not 1-D, is empty, or contains
        NaN or infinite entries, if `v` and `x` differ in length, if `h` is
        too small for the step along a nonzero `v` to change `x` in
        float64, or if `f` does not return one real value per point.
    """
    _check_method(method)
    h = _check_step(h, _default_step(method))
    x = _check_point(x)
    v = _check_point(v, name="v")
    if v.size != x.size:
        raise ValueError("v must have the same length as x")

    if method == "central":
        start, end, length = x - h * v, x + h * v, 2 * h
    elif method == "forward":
        start, end, length = x, x + h * v, h
    else:
        start, end, length = x - h * v, x, h

    if np.any(v != 0) and np.array_equal(start, end):
        raise ValueError("Step h is too small to change x")
    values = _evaluate_scalar(f, np.stack([start, end]))
    return float((values[1] - values[0]) / length)


def gradient(
    f: Callable[[np.ndarray], np.ndarray],
    x: npt.ArrayLike,
    h: float | None = None,
    method: str = "central",
) -> np.ndarray:
    """Approximate the gradient of a scalar function on R^n.

    Computes every partial derivative with the chosen difference scheme, in
    one call to `f`. The one-sided methods use n + 1 points, and the
    central method uses 2n.

    Parameters
    ----------
    f : callable
        Vectorized function. It is called once with an ndarray of shape
        (m, n) holding m points as rows, and must return an array of shape
        (m,) with one real value per point.
    x : array_like of shape (n,)
        Point at which to differentiate, with n >= 1 and finite entries.
        Converted to a float64 array.
    h : float, optional
        Absolute step size, positive and finite, used for every coordinate.
        Defaults to eps**(1/2) for "forward" and "backward", and eps**(1/3)
        for "central".
    method : {"forward", "backward", "central"}, default="central"
        Difference scheme.

    Returns
    -------
    ndarray of shape (n,)
        The approximate gradient.

    Raises
    ------
    ValueError
        If `method` is invalid, if `h` is not a positive, finite number, if
        `x` has a complex dtype, is not 1-D, is empty, or contains NaN or
        infinite entries, if `h` is too small to change an entry of `x` in
        float64, or if `f` does not return one real value per point.
    """
    _check_method(method)
    h = _check_step(h, _default_step(method))
    x = _check_point(x)
    return _first_differences(partial(_evaluate_scalar, f), x, h, method)


def laplacian(
    f: Callable[[np.ndarray], np.ndarray],
    x: npt.ArrayLike,
    h: float | None = None,
) -> float:
    """Approximate the Laplacian of a scalar function on R^n.

    Sums the central second difference
    (f(x + h e_i) - 2 f(x) + f(x - h e_i)) / h^2 over every coordinate i,
    with truncation error O(h^2). Uses 2n + 1 points in one call to `f`.

    Parameters
    ----------
    f : callable
        Vectorized function. It is called once with an ndarray of shape
        (m, n) holding m points as rows, and must return an array of shape
        (m,) with one real value per point.
    x : array_like of shape (n,)
        Point at which to differentiate, with n >= 1 and finite entries.
    h : float, optional
        Absolute step size, positive and finite. Defaults to eps**(1/4).

    Returns
    -------
    float
        The approximate Laplacian, the sum of the unmixed second partial
        derivatives.

    Raises
    ------
    ValueError
        If `h` is not a positive, finite number, if `x` has a complex
        dtype, is not 1-D, is empty, or contains NaN or infinite entries,
        if `h` is too small to change an entry of `x` in float64, or if `f`
        does not return one real value per point.
    """
    h = _check_step(h, _SECOND_STEP)
    x = _check_point(x)
    n = x.size
    points = np.vstack([x[np.newaxis, :], _shifted(x, h), _shifted(x, -h)])
    values = _evaluate_scalar(f, points)
    base, above, below = values[0], values[1 : n + 1], values[n + 1 :]
    return float(np.sum((above - base) + (below - base)) / h**2)


def hessian(
    f: Callable[[np.ndarray], np.ndarray],
    x: npt.ArrayLike,
    h: float | None = None,
) -> np.ndarray:
    """Approximate the Hessian of a scalar function on R^n.

    Diagonal entries use the central second difference. Off-diagonal
    entries use the four-point formula
    (f(x + h e_i + h e_j) - f(x + h e_i - h e_j) - f(x - h e_i + h e_j)
    + f(x - h e_i - h e_j)) / (4 h^2). Both have truncation error O(h^2).
    Uses 2n^2 + 1 points. `f` is called once for the diagonal and once per
    row for the mixed entries, so memory use stays of order n^2.

    Parameters
    ----------
    f : callable
        Vectorized function. Each call passes an ndarray of shape (m, n)
        holding m points as rows, and must return an array of shape (m,)
        with one real value per point.
    x : array_like of shape (n,)
        Point at which to differentiate, with n >= 1 and finite entries.
    h : float, optional
        Absolute step size, positive and finite. Defaults to eps**(1/4).

    Returns
    -------
    ndarray of shape (n, n)
        The approximate Hessian. It is exactly symmetric, because each
        off-diagonal pair is computed once.

    Raises
    ------
    ValueError
        If `h` is not a positive, finite number, if `x` has a complex
        dtype, is not 1-D, is empty, or contains NaN or infinite entries,
        if `h` is too small to change an entry of `x` in float64, or if `f`
        does not return one real value per point.
    """
    h = _check_step(h, _SECOND_STEP)
    x = _check_point(x)
    n = x.size
    upper, lower = _shifted(x, h), _shifted(x, -h)

    values = _evaluate_scalar(f, np.vstack([x[np.newaxis, :], upper, lower]))
    base, above, below = values[0], values[1 : n + 1], values[n + 1 :]
    H = np.empty((n, n))
    H[np.diag_indices(n)] = ((above - base) + (below - base)) / h**2

    for i in range(n - 1):
        # Row i of upper and lower is x with coordinate i already shifted.
        # Shift coordinate j as well, for every j > i at once.
        columns = np.arange(i + 1, n)
        m = columns.size
        rows = np.arange(m)
        blocks = []
        for start in (upper[i], lower[i]):
            for delta in (h, -h):
                block = np.tile(start, (m, 1))
                block[rows, columns] += delta
                blocks.append(block)
        values = _evaluate_scalar(f, np.vstack(blocks))
        mixed = (
            values[:m]
            - values[m : 2 * m]
            - values[2 * m : 3 * m]
            + values[3 * m :]
        ) / (4 * h**2)
        H[i, columns] = mixed
        H[columns, i] = mixed
    return H


def jacobian(
    F: Callable[[np.ndarray], np.ndarray],
    x: npt.ArrayLike,
    h: float | None = None,
    method: str = "central",
) -> np.ndarray:
    """Approximate the Jacobian of a vector-valued function on R^n.

    Column j holds the difference quotient of F along coordinate j. All
    columns are computed in one call to `F`.

    Parameters
    ----------
    F : callable
        Vectorized function. It is called once with an ndarray of shape
        (m, n) holding m points as rows, and must return an array of shape
        (m, k) with one real vector of length k >= 1 per point.
    x : array_like of shape (n,)
        Point at which to differentiate, with n >= 1 and finite entries.
    h : float, optional
        Absolute step size, positive and finite. Defaults to eps**(1/2) for
        "forward" and "backward", and eps**(1/3) for "central".
    method : {"forward", "backward", "central"}, default="central"
        Difference scheme.

    Returns
    -------
    ndarray of shape (k, n)
        The approximate Jacobian, whose entry [i, j] is the partial
        derivative of F_i with respect to x[j].

    Raises
    ------
    ValueError
        If `method` is invalid, if `h` is not a positive, finite number, if
        `x` has a complex dtype, is not 1-D, is empty, or contains NaN or
        infinite entries, if `h` is too small to change an entry of `x` in
        float64, or if `F` does not return one non-empty real vector per
        point.
    """
    _check_method(method)
    h = _check_step(h, _default_step(method))
    x = _check_point(x)
    quotients = _first_differences(partial(_evaluate_vector, F), x, h, method)
    return quotients.T.copy()


def divergence(
    F: Callable[[np.ndarray], np.ndarray],
    x: npt.ArrayLike,
    h: float | None = None,
    method: str = "central",
) -> float:
    """Approximate the divergence of a vector field on R^n.

    Sums the partial derivative of F_i with respect to x[i] over every
    coordinate i.

    Parameters
    ----------
    F : callable
        Vectorized function. It is called once with an ndarray of shape
        (m, n) holding m points as rows, and must return an array of shape
        (m, n) with one real vector per point.
    x : array_like of shape (n,)
        Point at which to differentiate, with n >= 1 and finite entries.
    h : float, optional
        Absolute step size, positive and finite. Defaults to eps**(1/2) for
        "forward" and "backward", and eps**(1/3) for "central".
    method : {"forward", "backward", "central"}, default="central"
        Difference scheme.

    Returns
    -------
    float
        The approximate divergence, the trace of the Jacobian.

    Raises
    ------
    ValueError
        If `method` is invalid, if `h` is not a positive, finite number, if
        `x` has a complex dtype, is not 1-D, is empty, or contains NaN or
        infinite entries, if `h` is too small to change an entry of `x` in
        float64, or if `F` does not return one real vector of length n per
        point.
    """
    _check_method(method)
    h = _check_step(h, _default_step(method))
    x = _check_point(x)
    evaluate = partial(_evaluate_vector, F, size=x.size)
    return float(np.trace(_first_differences(evaluate, x, h, method)))


def curl(
    F: Callable[[np.ndarray], np.ndarray],
    x: npt.ArrayLike,
    h: float | None = None,
    method: str = "central",
) -> np.ndarray:
    """Approximate the curl of a vector field on R^3.

    Builds the Jacobian J by finite differences and returns
    (J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]).

    Parameters
    ----------
    F : callable
        Vectorized function. It is called once with an ndarray of shape
        (m, 3) holding m points as rows, and must return an array of shape
        (m, 3) with one real vector per point.
    x : array_like of shape (3,)
        Point at which to differentiate, with finite entries.
    h : float, optional
        Absolute step size, positive and finite. Defaults to eps**(1/2) for
        "forward" and "backward", and eps**(1/3) for "central".
    method : {"forward", "backward", "central"}, default="central"
        Difference scheme.

    Returns
    -------
    ndarray of shape (3,)
        The approximate curl.

    Raises
    ------
    ValueError
        If `method` is invalid, if `h` is not a positive, finite number, if
        `x` has a complex dtype, is not 1-D, does not have length 3, or
        contains NaN or infinite entries, if `h` is too small to change an
        entry of `x` in float64, or if `F` does not return one real vector
        of length 3 per point.
    """
    _check_method(method)
    h = _check_step(h, _default_step(method))
    x = _check_point(x)
    if x.size != 3:
        raise ValueError("The curl is defined only in 3 dimensions")
    evaluate = partial(_evaluate_vector, F, size=3)
    J = _first_differences(evaluate, x, h, method).T
    return np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])


def _first_differences(
    evaluate: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    h: float,
    method: str,
) -> np.ndarray:
    """Return the difference quotient along every coordinate, in one call.

    Divides by the step that was actually taken in float64, for example
    (x[i] + h) - x[i], which can differ from h by rounding. This removes
    the rounding error of the step from the quotient.

    Parameters
    ----------
    evaluate : callable
        `_evaluate_scalar` or `_evaluate_vector` with the user function
        already filled in.
    x : ndarray of shape (n,)
        Checked point. Not modified.
    h : float
        Checked step size.
    method : str
        Checked difference scheme.

    Returns
    -------
    ndarray of shape (n,) or (n, k)
        Entry i is the quotient along coordinate i. For a vector-valued
        function this is the transpose of the Jacobian.
    """
    n = x.size
    if method == "central":
        upper, lower = _shifted(x, h), _shifted(x, -h)
        values = evaluate(np.vstack([upper, lower]))
        change = values[:n] - values[n:]
        dx = np.diagonal(upper) - np.diagonal(lower)
    else:
        moved = _shifted(x, h if method == "forward" else -h)
        values = evaluate(np.vstack([x[np.newaxis, :], moved]))
        change = values[1:] - values[0]
        dx = np.diagonal(moved) - x

    if change.ndim == 2:
        dx = dx[:, np.newaxis]
    return change / dx


def _shifted(x: np.ndarray, delta: float) -> np.ndarray:
    """Return the n points x + delta * e_i, one per row.

    Parameters
    ----------
    x : ndarray of shape (n,)
        Point to step from. Not modified.
    delta : float
        Signed step.

    Returns
    -------
    ndarray of shape (n, n)
        Row i is `x` with `delta` added to entry i.

    Raises
    ------
    ValueError
        If the step is too small to change some x[i] in float64.
    """
    points = np.tile(x, (x.size, 1))
    points[np.diag_indices(x.size)] += delta
    stuck = np.diagonal(points) == x
    if np.any(stuck):
        i = int(np.argmax(stuck))
        raise ValueError(
            f"Step h is too small to change x[{i}] = {x[i]} in float64"
        )
    return points


def _step(x: np.ndarray, i: int, delta: float) -> np.ndarray:
    """Return a copy of x with delta added to entry i.

    Parameters
    ----------
    x : ndarray of shape (n,)
        Point to step from. Not modified.
    i : int
        Coordinate to change.
    delta : float
        Signed step.

    Returns
    -------
    ndarray of shape (n,)
        The new point.

    Raises
    ------
    ValueError
        If the step is too small to change x[i] in float64.
    """
    point = x.copy()
    point[i] += delta
    if point[i] == x[i]:
        raise ValueError(
            f"Step h is too small to change x[{i}] = {x[i]} in float64"
        )
    return point


def _moved(points: np.ndarray, delta: float) -> np.ndarray:
    """Return points + delta, after checking that every point moved.

    Parameters
    ----------
    points : ndarray of shape (m,)
        One-variable sample points. Not modified.
    delta : float
        Signed step.

    Returns
    -------
    ndarray of shape (m,)
        The shifted points.

    Raises
    ------
    ValueError
        If the step is too small to change some point in float64.
    """
    moved = points + delta
    stuck = moved == points
    if np.any(stuck):
        value = points[int(np.argmax(stuck))]
        raise ValueError(
            f"Step h is too small to change x = {value} in float64"
        )
    return moved


def _match_shape(values: np.ndarray, x: np.ndarray) -> float | np.ndarray:
    """Return values with the shape of x, or as a float if x is a scalar.

    Parameters
    ----------
    values : ndarray of shape (m,)
        One result per point of `x`, in flattened order.
    x : ndarray
        The checked points.

    Returns
    -------
    float or ndarray
        The reshaped results.
    """
    if x.ndim == 0:
        return float(values[0])
    return values.reshape(x.shape)


def _evaluate_elementwise(f: Callable, points: np.ndarray) -> np.ndarray:
    """Call a one-variable function on every point, and check the result.

    Parameters
    ----------
    f : callable
        User function.
    points : ndarray of shape (m,)
        Sample points, in an array that is not used again.

    Returns
    -------
    ndarray of shape (m,)
        The values as a float64 array.

    Raises
    ------
    ValueError
        If `f` returns complex values, or does not return one value per
        point.
    """
    values = np.asarray(f(points))
    if np.iscomplexobj(values):
        raise ValueError("Complex function values not allowed")
    if values.shape != points.shape:
        raise ValueError(
            "f must return one real value per input point: it receives a "
            "1-D array and must return an array of the same shape"
        )
    return values.astype(np.float64)


def _evaluate_scalar(f: Callable, points: np.ndarray) -> np.ndarray:
    """Call a scalar function on a batch of points, and check the result.

    If the batch happens to be square, one extra row is added for the call.
    A function written for a single point then returns the wrong number of
    values and is caught, instead of being mistaken for a batch function.

    Parameters
    ----------
    f : callable
        User function.
    points : ndarray of shape (m, n)
        One point per row, in an array that is not used again.

    Returns
    -------
    ndarray of shape (m,)
        The values as a float64 array.

    Raises
    ------
    ValueError
        If `f` returns complex values, or does not return an array of shape
        (m,).
    """
    m, n = points.shape
    padded = m == n
    if padded:
        points = np.vstack([points, points[:1]])

    values = np.asarray(f(points))
    if np.iscomplexobj(values):
        raise ValueError("Complex function values not allowed")
    if values.shape != (points.shape[0],):
        raise ValueError(
            "f must return one real value per input point: it receives an "
            "array of shape (m, n) with one point per row, and must return "
            "an array of shape (m,)"
        )
    values = values.astype(np.float64)
    return values[:-1] if padded else values


def _evaluate_vector(
    F: Callable, points: np.ndarray, size: int | None = None
) -> np.ndarray:
    """Call a vector field on a batch of points, and check the result.

    Parameters
    ----------
    F : callable
        User function.
    points : ndarray of shape (m, n)
        One point per row, in an array that is not used again.
    size : int, optional
        Required length k of each output vector. Any positive length is
        accepted if it is not given.

    Returns
    -------
    ndarray of shape (m, k)
        The values as a float64 array.

    Raises
    ------
    ValueError
        If `F` returns complex values, does not return a non-empty array of
        shape (m, k), or returns vectors of the wrong length.
    """
    values = np.asarray(F(points))
    if np.iscomplexobj(values):
        raise ValueError("Complex function values not allowed")
    if (
        values.ndim != 2
        or values.shape[0] != points.shape[0]
        or values.shape[1] == 0
    ):
        raise ValueError(
            "F must return one non-empty real vector per input point: it "
            "receives an array of shape (m, n) with one point per row, and "
            "must return an array of shape (m, k)"
        )
    if size is not None and values.shape[1] != size:
        raise ValueError(f"F must return vectors of length {size}")
    return values.astype(np.float64)


def _default_step(method: str) -> float:
    """Return the default step size for a first-derivative scheme.

    Parameters
    ----------
    method : str
        Checked difference scheme.

    Returns
    -------
    float
        eps**(1/3) for "central", which balances a truncation error of
        order h^2 against a rounding error of order eps / h, and eps**(1/2)
        otherwise, which balances a truncation error of order h.
    """
    if method == "central":
        return _EPS ** (1 / 3)
    return _EPS ** (1 / 2)


def _check_method(method: str) -> None:
    """Raise an error unless method names a difference scheme.

    Parameters
    ----------
    method : str
        Scheme name to check.

    Raises
    ------
    ValueError
        If `method` is not in `FD_METHODS`.
    """
    if method not in FD_METHODS:
        raise ValueError(f"{method} is not a valid finite difference method")


def _check_step(h: float | None, default: float) -> float:
    """Return the step size as a float, or the default if h is None.

    Parameters
    ----------
    h : float or None
        Step size to check.
    default : float
        Value to use when `h` is None.

    Returns
    -------
    float
        The step size.

    Raises
    ------
    ValueError
        If `h` is not a positive, finite, real scalar.
    """
    if h is None:
        return default
    if np.ndim(h) != 0 or np.iscomplexobj(h):
        raise ValueError("h must be a positive, finite number")
    h = float(h)
    if not (np.isfinite(h) and h > 0):
        raise ValueError("h must be a positive, finite number")
    return h


def _check_points(x: npt.ArrayLike) -> np.ndarray:
    """Return a float64 copy of one-variable points of any shape.

    Parameters
    ----------
    x : float or array_like
        Point or points to check.

    Returns
    -------
    ndarray
        A new array with the shape of `x`.

    Raises
    ------
    ValueError
        If `x` has a complex dtype or contains NaN or infinite entries.
    """
    if np.iscomplexobj(x):
        raise ValueError("Complex input not allowed")
    x = np.array(x, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("x must be finite")
    return x


def _check_point(x: npt.ArrayLike, name: str = "x") -> np.ndarray:
    """Return a float64 copy of x, after checking that it is a real vector.

    Parameters
    ----------
    x : array_like
        Point or direction to check.
    name : str, default="x"
        Name used in error messages.

    Returns
    -------
    ndarray of shape (n,)
        A new array, so that the caller's input is never modified.

    Raises
    ------
    ValueError
        If `x` has a complex dtype, is not 1-D, is empty, or contains NaN
        or infinite entries.
    """
    if np.iscomplexobj(x):
        raise ValueError("Complex input not allowed")
    x = np.array(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"{name} is not a vector")
    if x.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} entries must be finite")
    return x
