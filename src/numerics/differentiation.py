import operator
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

FD_METHODS = ["forward", "backward", "central"]

_EPS = float(np.finfo(np.float64).eps)

# Default step for second differences, which balances a truncation error of
# order h^2 against a rounding error of order eps / h^2.
_SECOND_STEP = _EPS ** (1 / 4)


def derivative(
    f: Callable[[float], float],
    x: float,
    h: float | None = None,
    method: str = "central",
) -> float:
    """Approximate the derivative of a function of one variable.

    Uses the difference quotient (f(x + h) - f(x)) / h for "forward",
    (f(x) - f(x - h)) / h for "backward", and (f(x + h) - f(x - h)) / (2h)
    for "central". The truncation error is O(h) for the one-sided methods
    and O(h^2) for the central method.

    Parameters
    ----------
    f : callable
        Function that takes a float and returns a real scalar.
    x : float
        Point at which to differentiate. Must be real and finite.
    h : float, optional
        Step size, positive and finite. The step is absolute: it is not
        scaled by the size of `x`. Defaults to eps**(1/2) for "forward" and
        "backward", and eps**(1/3) for "central", where eps is the float64
        machine epsilon.
    method : {"forward", "backward", "central"}, default="central"
        Difference scheme.

    Returns
    -------
    float
        The approximate derivative f'(x).

    Raises
    ------
    ValueError
        If `method` is invalid, if `h` is not a positive, finite number, if
        `x` is not a real, finite scalar, if `h` is too small to change `x`
        in float64, or if `f` does not return a real scalar.
    """
    x = _check_scalar_point(x)
    return partial_derivative(
        lambda point: f(float(point[0])), [x], 0, h, method
    )


def second_derivative(
    f: Callable[[float], float], x: float, h: float | None = None
) -> float:
    """Approximate the second derivative of a function of one variable.

    Uses the central second difference
    (f(x + h) - 2 f(x) + f(x - h)) / h^2, with truncation error O(h^2).

    Parameters
    ----------
    f : callable
        Function that takes a float and returns a real scalar.
    x : float
        Point at which to differentiate. Must be real and finite.
    h : float, optional
        Absolute step size, positive and finite. Defaults to eps**(1/4).

    Returns
    -------
    float
        The approximate second derivative f''(x).

    Raises
    ------
    ValueError
        If `h` is not a positive, finite number, if `x` is not a real,
        finite scalar, if `h` is too small to change `x` in float64, or if
        `f` does not return a real scalar.
    """
    x = _check_scalar_point(x)
    return laplacian(lambda point: f(float(point[0])), [x], h)


def partial_derivative(
    f: Callable[[np.ndarray], float],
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
        Function that takes an ndarray of shape (n,) and returns a real
        scalar.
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
        or if `f` does not return a real scalar.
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
    return float(_difference(_scalar_function(f), x, i, h, method))


def directional_derivative(
    f: Callable[[np.ndarray], float],
    x: npt.ArrayLike,
    v: npt.ArrayLike,
    h: float | None = None,
    method: str = "central",
) -> float:
    """Approximate the derivative of a scalar function along a vector.

    Differentiates t -> f(x + t v) at t = 0 with a single difference
    quotient, so it costs two function values in any dimension. The vector
    `v` is not normalized: the result approximates the dot product of the
    gradient with `v`.

    Parameters
    ----------
    f : callable
        Function that takes an ndarray of shape (n,) and returns a real
        scalar.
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
        float64, or if `f` does not return a real scalar.
    """
    _check_method(method)
    h = _check_step(h, _default_step(method))
    x = _check_point(x)
    v = _check_point(v, name="v")
    if v.size != x.size:
        raise ValueError("v must have the same length as x")
    func = _scalar_function(f)

    if method == "central":
        start, end, length = x - h * v, x + h * v, 2 * h
    elif method == "forward":
        start, end, length = x.copy(), x + h * v, h
    else:
        start, end, length = x - h * v, x.copy(), h

    if np.any(v != 0) and np.array_equal(start, end):
        raise ValueError("Step h is too small to change x")
    return (func(end) - func(start)) / length


def gradient(
    f: Callable[[np.ndarray], float],
    x: npt.ArrayLike,
    h: float | None = None,
    method: str = "central",
) -> np.ndarray:
    """Approximate the gradient of a scalar function on R^n.

    Computes every partial derivative with the chosen difference scheme.
    The one-sided methods call `f` n + 1 times, and the central method
    calls it 2n times.

    Parameters
    ----------
    f : callable
        Function that takes an ndarray of shape (n,) and returns a real
        scalar.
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
        float64, or if `f` does not return a real scalar.
    """
    _check_method(method)
    h = _check_step(h, _default_step(method))
    x = _check_point(x)
    func = _scalar_function(f)
    base = None if method == "central" else func(x.copy())
    return np.array(
        [_difference(func, x, i, h, method, base) for i in range(x.size)]
    )


def laplacian(
    f: Callable[[np.ndarray], float],
    x: npt.ArrayLike,
    h: float | None = None,
) -> float:
    """Approximate the Laplacian of a scalar function on R^n.

    Sums the central second difference
    (f(x + h e_i) - 2 f(x) + f(x - h e_i)) / h^2 over every coordinate i,
    with truncation error O(h^2). Calls `f` 2n + 1 times.

    Parameters
    ----------
    f : callable
        Function that takes an ndarray of shape (n,) and returns a real
        scalar.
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
        does not return a real scalar.
    """
    h = _check_step(h, _SECOND_STEP)
    x = _check_point(x)
    func = _scalar_function(f)
    base = func(x.copy())
    total = 0.0
    for i in range(x.size):
        total += (func(_step(x, i, h)) - base) + (func(_step(x, i, -h)) - base)
    return total / h**2


def hessian(
    f: Callable[[np.ndarray], float],
    x: npt.ArrayLike,
    h: float | None = None,
) -> np.ndarray:
    """Approximate the Hessian of a scalar function on R^n.

    Diagonal entries use the central second difference. Off-diagonal
    entries use the four-point formula
    (f(x + h e_i + h e_j) - f(x + h e_i - h e_j) - f(x - h e_i + h e_j)
    + f(x - h e_i - h e_j)) / (4 h^2). Both have truncation error O(h^2).
    Calls `f` 2n^2 + 1 times.

    Parameters
    ----------
    f : callable
        Function that takes an ndarray of shape (n,) and returns a real
        scalar.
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
        does not return a real scalar.
    """
    h = _check_step(h, _SECOND_STEP)
    x = _check_point(x)
    func = _scalar_function(f)
    n = x.size
    H = np.empty((n, n))
    base = func(x.copy())

    for i in range(n):
        upper = _step(x, i, h)
        lower = _step(x, i, -h)
        H[i, i] = (
            (func(upper.copy()) - base) + (func(lower.copy()) - base)
        ) / h**2
        for j in range(i + 1, n):
            mixed = (
                func(_step(upper, j, h))
                - func(_step(upper, j, -h))
                - func(_step(lower, j, h))
                + func(_step(lower, j, -h))
            )
            H[i, j] = H[j, i] = mixed / (4 * h**2)
    return H


def jacobian(
    F: Callable[[np.ndarray], npt.ArrayLike],
    x: npt.ArrayLike,
    h: float | None = None,
    method: str = "central",
) -> np.ndarray:
    """Approximate the Jacobian of a vector-valued function on R^n.

    Column j holds the difference quotient of F along coordinate j.

    Parameters
    ----------
    F : callable
        Function that takes an ndarray of shape (n,) and returns a real
        vector of shape (m,), with m >= 1.
    x : array_like of shape (n,)
        Point at which to differentiate, with n >= 1 and finite entries.
    h : float, optional
        Absolute step size, positive and finite. Defaults to eps**(1/2) for
        "forward" and "backward", and eps**(1/3) for "central".
    method : {"forward", "backward", "central"}, default="central"
        Difference scheme.

    Returns
    -------
    ndarray of shape (m, n)
        The approximate Jacobian, whose entry [i, j] is the partial
        derivative of F_i with respect to x[j].

    Raises
    ------
    ValueError
        If `method` is invalid, if `h` is not a positive, finite number, if
        `x` has a complex dtype, is not 1-D, is empty, or contains NaN or
        infinite entries, if `h` is too small to change an entry of `x` in
        float64, or if `F` does not return a non-empty real vector.
    """
    _check_method(method)
    h = _check_step(h, _default_step(method))
    x = _check_point(x)
    return _jacobian(_vector_function(F), x, h, method)


def divergence(
    F: Callable[[np.ndarray], npt.ArrayLike],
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
        Function that takes an ndarray of shape (n,) and returns a real
        vector of shape (n,).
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
        float64, or if `F` does not return a real vector of length n.
    """
    _check_method(method)
    h = _check_step(h, _default_step(method))
    x = _check_point(x)
    func = _vector_function(F, size=x.size)
    base = None if method == "central" else func(x.copy())
    return float(
        sum(_difference(func, x, i, h, method, base)[i] for i in range(x.size))
    )


def curl(
    F: Callable[[np.ndarray], npt.ArrayLike],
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
        Function that takes an ndarray of shape (3,) and returns a real
        vector of shape (3,).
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
        entry of `x` in float64, or if `F` does not return a real vector of
        length 3.
    """
    _check_method(method)
    h = _check_step(h, _default_step(method))
    x = _check_point(x)
    if x.size != 3:
        raise ValueError("The curl is defined only in 3 dimensions")
    J = _jacobian(_vector_function(F, size=3), x, h, method)
    return np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])


def _jacobian(
    func: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    h: float,
    method: str,
) -> np.ndarray:
    """Return the finite difference Jacobian of an already checked function.

    Parameters
    ----------
    func : callable
        Function returned by `_vector_function`.
    x : ndarray of shape (n,)
        Checked point.
    h : float
        Checked step size.
    method : str
        Checked difference scheme.

    Returns
    -------
    ndarray of shape (m, n)
        Column j is the difference quotient along coordinate j.
    """
    base = None if method == "central" else func(x.copy())
    columns = [_difference(func, x, j, h, method, base) for j in range(x.size)]
    return np.column_stack(columns)


def _difference(func, x, i, h, method, base=None):
    """Return the difference quotient of func along coordinate i.

    Divides by the step that was actually taken in float64, for example
    (x[i] + h) - x[i], which can differ from h by rounding. This removes
    the rounding error of the step from the quotient.

    Parameters
    ----------
    func : callable
        Function returned by `_scalar_function` or `_vector_function`.
    x : ndarray of shape (n,)
        Checked point. Not modified.
    i : int
        Coordinate to step along.
    h : float
        Checked step size.
    method : str
        Checked difference scheme.
    base : float or ndarray, optional
        The value func(x), used by "forward" and "backward". Computed here
        if it is not given.

    Returns
    -------
    float or ndarray
        The difference quotient, with the same shape as the output of
        `func`.
    """
    if method == "central":
        upper = _step(x, i, h)
        lower = _step(x, i, -h)
        dx = upper[i] - lower[i]
        return (func(upper) - func(lower)) / dx

    if base is None:
        base = func(x.copy())
    moved = _step(x, i, h if method == "forward" else -h)
    dx = moved[i] - x[i]
    return (func(moved) - base) / dx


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


def _scalar_function(f: Callable) -> Callable[[np.ndarray], float]:
    """Wrap f so that every call checks for a real scalar result.

    Parameters
    ----------
    f : callable
        User function.

    Returns
    -------
    callable
        Function that calls `f` and returns its value as a float.

    Raises
    ------
    ValueError
        When called, if `f` returns a complex value or a non-scalar.
    """

    def evaluate(point: np.ndarray) -> float:
        value = np.asarray(f(point))
        if np.iscomplexobj(value):
            raise ValueError("Complex function values not allowed")
        if value.ndim != 0:
            raise ValueError("f must return a real scalar")
        return float(value)

    return evaluate


def _vector_function(
    F: Callable, size: int | None = None
) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap F so that every call checks for a real vector result.

    Parameters
    ----------
    F : callable
        User function.
    size : int, optional
        Required length of the result. Any positive length is accepted if
        it is not given.

    Returns
    -------
    callable
        Function that calls `F` and returns its value as a new float64
        array of shape (m,).

    Raises
    ------
    ValueError
        When called, if `F` returns a complex value, an array that is not
        1-D, an empty array, or a vector of the wrong length.
    """

    def evaluate(point: np.ndarray) -> np.ndarray:
        value = np.asarray(F(point))
        if np.iscomplexobj(value):
            raise ValueError("Complex function values not allowed")
        if value.ndim != 1 or value.size == 0:
            raise ValueError("F must return a non-empty vector")
        if size is not None and value.size != size:
            raise ValueError(f"F must return a vector of length {size}")
        return value.astype(np.float64)

    return evaluate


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


def _check_scalar_point(x: float) -> float:
    """Return x as a float, after checking that it is a real, finite scalar.

    Parameters
    ----------
    x : float
        Point to check.

    Returns
    -------
    float
        The point.

    Raises
    ------
    ValueError
        If `x` has a complex dtype, is not a scalar, or is NaN or infinite.
    """
    if np.iscomplexobj(x):
        raise ValueError("Complex input not allowed")
    x = np.array(x, dtype=np.float64)
    if x.ndim != 0:
        raise ValueError("x is not a scalar")
    if not np.isfinite(x):
        raise ValueError("x must be finite")
    return float(x)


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
