"""Root finding algorithms, currently only for operators R."""

import operator
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from .calc.differentiation import derivative


def newton(
    f: Callable[[np.ndarray], np.ndarray],
    x0: npt.ArrayLike,
    fprime: Callable[[np.ndarray], np.ndarray] | None = None,
    tolerance: float = 1e-12,
    maxiter: int = 50,
) -> tuple[float | np.ndarray, np.ndarray]:
    """Find a root of a function of one variable with Newton's method.

    Repeats the step x <- x - f(x) / f'(x), which moves to the root of the
    tangent line at x. Near a simple root the error is roughly squared at
    every step. Several starting points can be given at once; each one is
    iterated until its own step is small.

    Parameters
    ----------
    f : callable
        Vectorized function. Each call passes a 1-D ndarray of points, and
        must return one real value per point.
    x0 : float or array_like
        Starting point or points, real and finite.
    fprime : callable, optional
        Derivative of `f`, with the same signature. If it is not given, the
        derivative is approximated with the central difference from
        `numerics.differentiation.derivative`.
    tolerance : float, default=1e-12
        Absolute threshold on the size of a step. A point has converged
        once its step is at most `tolerance`, or once f is exactly zero
        there.
    maxiter : int, default=50
        Maximum number of steps. A run that converges in exactly `maxiter`
        steps succeeds.

    Returns
    -------
    root : float or ndarray
        The approximate root reached from each starting point: a float if
        `x0` is a scalar, and otherwise an array with the shape of `x0`.
    history : ndarray
        Every iterate, with shape (k + 1,) followed by the shape of `x0`,
        where k is the number of steps taken. The first entry is `x0`.

    Raises
    ------
    ValueError
        If `tolerance` is not a positive, finite number, if `maxiter` is
        less than 1, if `x0` has a complex dtype or contains NaN or
        infinite entries, or if `f` or `fprime` does not return one real
        value per point.
    ZeroDivisionError
        If the derivative is zero at an iterate that is not a root.
    RuntimeError
        If some starting point has not converged within `maxiter` steps, or
        if an iterate is NaN or infinite.
    TypeError
        If `maxiter` is not an integer.
    """
    tolerance = _check_tolerance(tolerance)
    maxiter = _check_count(maxiter, name="maxiter")
    x = _check_points(x0)

    flat = x.ravel().copy()
    active = np.ones(flat.size, dtype=bool)
    history = [flat.copy()]

    for _ in range(maxiter):
        points = flat[active]
        values = _evaluate(f, points)
        if fprime is None:
            slopes = derivative(f, points)
        else:
            slopes = _evaluate(fprime, points, name="fprime")

        # A point where f is exactly zero is a root, whatever its slope
        at_root = values == 0
        stalled = (slopes == 0) & ~at_root
        if np.any(stalled):
            raise ZeroDivisionError(
                f"Derivative is zero at x = {points[np.argmax(stalled)]}"
            )

        update = np.zeros_like(points)
        update[~at_root] = values[~at_root] / slopes[~at_root]
        flat[active] = points - update
        if not np.all(np.isfinite(flat)):
            raise RuntimeError("Newton's method reached a non-finite iterate")
        history.append(flat.copy())

        active[active] = np.abs(update) > tolerance
        if not active.any():
            iterates = np.array(history).reshape(-1, *x.shape)
            root = float(flat[0]) if x.ndim == 0 else flat.reshape(x.shape)
            return root, iterates

    raise RuntimeError(
        f"Newton's method has not converged after {maxiter} iterations."
    )


def _evaluate(f: Callable, points: np.ndarray, name: str = "f") -> np.ndarray:
    """Call f once on every point, and check the result.

    Parameters
    ----------
    f : callable
        User function.
    points : ndarray of shape (m,)
        Points to evaluate at. `f` receives a copy, so it cannot modify
        them.
    name : str, default="f"
        Name used in error messages.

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
    values = np.asarray(f(points.copy()))
    if np.iscomplexobj(values):
        raise ValueError("Complex function values not allowed")
    if values.shape != points.shape:
        raise ValueError(
            f"{name} must return one real value per input point: it "
            "receives a 1-D array and must return an array of the same shape"
        )
    return values.astype(np.float64)


def _check_points(x: npt.ArrayLike) -> np.ndarray:
    """Return a float64 copy of the starting points, of any shape.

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
        raise ValueError("x0 must be finite")
    return x


def _check_tolerance(tolerance: float) -> float:
    """Return the tolerance as a float, after checking that it is valid.

    Parameters
    ----------
    tolerance : float
        Tolerance to check.

    Returns
    -------
    float
        The tolerance.

    Raises
    ------
    ValueError
        If `tolerance` is not a positive, finite, real scalar.
    """
    if np.ndim(tolerance) != 0 or np.iscomplexobj(tolerance):
        raise ValueError("tolerance must be a positive, finite number")
    tolerance = float(tolerance)
    if not (np.isfinite(tolerance) and tolerance > 0):
        raise ValueError("tolerance must be a positive, finite number")
    return tolerance


def _check_count(n: int, name: str) -> int:
    """Return n as an int, after checking that it is a positive integer.

    Parameters
    ----------
    n : int
        Count to check.
    name : str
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
