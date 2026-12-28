"""Fixed-step solvers for ordinary differential equations."""

import operator
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from numba import njit
from numba.extending import is_jitted

from numerics.linalg.linear_systems import lu_factor_kernel, lu_solve_kernel

ODE_METHODS = [
    "forward_euler",
    "heun",
    "rk4",
    "backward_euler",
    "crank_nicolson",
]

# Codes that the compiled kernels use in place of the method names
_EXPLICIT_CODES = {"forward_euler": 0, "heun": 1, "rk4": 2}
_THETAS = {"backward_euler": 1.0, "crank_nicolson": 0.5}

# Relative step for the central difference Jacobian inside Newton's method
_FD_STEP = float(np.finfo(np.float64).eps) ** (1 / 3)


def solve_ode(
    f: Callable[..., npt.ArrayLike],
    t_span: npt.ArrayLike,
    y0: npt.ArrayLike,
    n: int,
    method: str = "rk4",
    args: tuple = (),
    tolerance: float = 1e-10,
    maxiter: int = 50,
    jacobian: npt.ArrayLike | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve an initial value problem y' = f(t, y) with a fixed step size.

    Takes n steps of size h = (t1 - t0) / n with one of five methods:

    - "forward_euler": y + h f(t, y). Explicit, order 1.
    - "heun": the average of the slopes at the start and at the forward
      Euler prediction. Explicit, order 2.
    - "rk4": the classic four-stage Runge-Kutta method. Explicit, order 4.
    - "backward_euler": solves z = y + h f(t + h, z). Implicit, order 1.
    - "crank_nicolson": solves z = y + h/2 (f(t, y) + f(t + h, z)), the
      trapezoid rule. Implicit, order 2.

    For y' = -lambda y with lambda > 0, the explicit methods are stable
    only when h lambda is below about 2 (forward Euler and Heun) or 2.79
    (rk4). The implicit methods are stable for every h. They solve for z
    with Newton's method, using a central difference Jacobian.

    The time loop is written for Numba. If `f` is compiled with
    `numba.njit`, the loop runs compiled. Otherwise the same loop runs as
    plain Python.

    Parameters
    ----------
    f : callable
        Right-hand side, called as f(t, y, *args) with a float `t` and an
        ndarray `y` of shape (d,). It must return the slope as a real array
        of shape (d,), and must not modify `y`.
    t_span : array_like of shape (2,)
        Start and end times (t0, t1), real and finite. If t1 < t0, the
        solution is stepped backward in time.
    y0 : float or array_like of shape (d,)
        State at time t0, real and finite. A scalar is treated as a system
        of one equation, so `f` then receives and returns arrays of shape
        (1,).
    n : int
        Number of steps, at least 1.
    method : str, default="rk4"
        One of the five methods above.
    args : tuple, default=()
        Extra arguments passed to `f`. For a compiled `f`, each must be a
        type Numba supports, such as a float or an ndarray.
    tolerance : float, default=1e-10
        Used by the implicit methods only. Newton's method stops once the
        largest entry of the residual is at most tolerance * (1 + max|z|).
    maxiter : int, default=50
        Used by the implicit methods only. Maximum number of Newton updates
        per step.
    jacobian : array_like of shape (d, d), optional
        Used by the implicit methods only. A constant matrix used as the
        Jacobian of `f` in every Newton update, in place of finite
        differences. It is exact when `f` is linear in `y` with this
        matrix. An approximate matrix changes how many updates are
        needed, not the answer. The matrix I - h * theta * jacobian is
        factored once per run with this repo's LU factorization, so each
        update costs order d^2.

    Returns
    -------
    t : ndarray of shape (n + 1,)
        The times, from t0 to t1.
    y : ndarray of shape (n + 1,) or (n + 1, d)
        The approximate solution at each time. Row k is the state at t[k],
        and the first row is `y0`. An unstable run returns the very large
        or non-finite values it produced.

    Raises
    ------
    ValueError
        If `method` is invalid, if `t_span` is not two real, finite
        numbers, if `y0` has a complex dtype, has more than one dimension,
        is empty, or contains NaN or infinite entries, if `n` or `maxiter`
        is less than 1, if `args` is not a tuple, if `tolerance` is not a
        positive, finite number, if `f` does not return a real array
        with the shape of the state, or if jacobian does not have shape (d, d)
        or is not real and finite

    RuntimeError
        If Newton's method has not converged within `maxiter` updates at
        some step.
    numpy.linalg.LinAlgError
        If the matrix in a Newton update is singular.
    TypeError
        If `n` or `maxiter` is not an integer.
    """
    if method not in ODE_METHODS:
        raise ValueError(f"{method} is not a valid ODE method")
    t0, t1 = _check_span(t_span)
    state, scalar = _check_state(y0, "y0")
    n = _check_count(n)
    args = _check_args(args)
    tolerance = _check_tolerance(tolerance)
    maxiter = _check_count(maxiter, name="maxiter")
    _check_output(f, t0, state, args, "f")
    fixed_jacobian, use_fixed = _check_jacobian(jacobian, state.size)

    t = np.linspace(t0, t1, n + 1)
    h = (t1 - t0) / n
    compiled = is_jitted(f)
    function = f if compiled else _as_array_function(f)

    if method in _EXPLICIT_CODES:
        kernel = _explicit_kernel if compiled else _explicit_kernel.py_func
        y = kernel(function, t, h, state, args, _EXPLICIT_CODES[method])
    else:
        kernel = _implicit_kernel if compiled else _implicit_kernel.py_func
        y, failed_step = kernel(
            function,
            t,
            h,
            state,
            args,
            _THETAS[method],
            tolerance,
            maxiter,
            fixed_jacobian,
            use_fixed,
        )
        if failed_step > 0:
            raise RuntimeError(
                f"Newton's method has not converged after {maxiter} "
                f"iterations at step {failed_step}."
            )
    return t, (y[:, 0].copy() if scalar else y)


def velocity_verlet(
    a: Callable[..., npt.ArrayLike],
    t_span: npt.ArrayLike,
    x0: npt.ArrayLike,
    v0: npt.ArrayLike,
    n: int,
    args: tuple = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve a second-order problem x'' = a(t, x) with velocity Verlet.

    Each step of size h = (t1 - t0) / n is a half step in velocity, a full
    step in position, and another half step in velocity with the new
    acceleration. The method is explicit, of order 2, and time-reversible.
    For x'' = -omega^2 x it is stable when h omega is below 2, and its
    energy error stays bounded instead of drifting.

    The time loop is written for Numba. If `a` is compiled with
    `numba.njit`, the loop runs compiled. Otherwise the same loop runs as
    plain Python.

    Parameters
    ----------
    a : callable
        Acceleration, called as a(t, x, *args) with a float `t` and an
        ndarray `x` of shape (d,). It must return a real array of shape
        (d,), must not depend on the velocity, and must not modify `x`.
    t_span : array_like of shape (2,)
        Start and end times (t0, t1), real and finite. If t1 < t0, the
        solution is stepped backward in time.
    x0, v0 : float or array_like of shape (d,)
        Position and velocity at time t0, real, finite, and of the same
        shape. Scalars are treated as a system of one equation.
    n : int
        Number of steps, at least 1.
    args : tuple, default=()
        Extra arguments passed to `a`. For a compiled `a`, each must be a
        type Numba supports.

    Returns
    -------
    t : ndarray of shape (n + 1,)
        The times, from t0 to t1.
    x : ndarray of shape (n + 1,) or (n + 1, d)
        The approximate position at each time.
    v : ndarray of shape (n + 1,) or (n + 1, d)
        The approximate velocity at each time.

    Raises
    ------
    ValueError
        If `t_span` is not two real, finite numbers, if `x0` or `v0` has a
        complex dtype, has more than one dimension, is empty, or contains
        NaN or infinite entries, if `x0` and `v0` differ in shape, if `n`
        is less than 1, if `args` is not a tuple, or if `a` does not return
        a real array with the shape of the position.
    TypeError
        If `n` is not an integer.
    """
    t0, t1 = _check_span(t_span)
    position, scalar = _check_state(x0, "x0")
    velocity, scalar_velocity = _check_state(v0, "v0")
    if position.shape != velocity.shape or scalar != scalar_velocity:
        raise ValueError("x0 and v0 must have the same shape")
    n = _check_count(n)
    args = _check_args(args)
    _check_output(a, t0, position, args, "a")

    t = np.linspace(t0, t1, n + 1)
    h = (t1 - t0) / n
    if is_jitted(a):
        x, v = _verlet_kernel(a, t, h, position, velocity, args)
    else:
        x, v = _verlet_kernel.py_func(
            _as_array_function(a), t, h, position, velocity, args
        )
    if scalar:
        return t, x[:, 0].copy(), v[:, 0].copy()
    return t, x, v


def amplification(method: str, z: npt.ArrayLike) -> np.ndarray:
    """Return the per-step factor of a method for y' = -lambda y.

    One step of size h multiplies the solution by this factor, where
    z = h * lambda. The method is stable where the factor is at most 1 in
    absolute value.

    Parameters
    ----------
    method : str
        One of the methods in `ODE_METHODS`.
    z : array_like
        Step size times decay rate, of any shape.

    Returns
    -------
    ndarray
        The factor for each entry of `z`.

    Raises
    ------
    ValueError
        If `method` is invalid.
    """
    if method not in ODE_METHODS:
        raise ValueError(f"{method} is not a valid ODE method")
    z = np.asarray(z, dtype=np.float64)
    if method == "forward_euler":
        return 1 - z
    if method == "heun":
        return 1 - z + z**2 / 2
    if method == "rk4":
        return 1 - z + z**2 / 2 - z**3 / 6 + z**4 / 24
    if method == "backward_euler":
        return 1 / (1 + z)
    return (1 - z / 2) / (1 + z / 2)


@njit
def _explicit_kernel(f, t, h, y0, args, code):
    """Run every step of an explicit method.

    Parameters
    ----------
    f : callable
        Right-hand side, already checked.
    t : ndarray of shape (n + 1,)
        The times.
    h : float
        Step size.
    y0 : ndarray of shape (d,)
        Initial state.
    args : tuple
        Extra arguments for `f`.
    code : int
        0 for forward Euler, 1 for Heun, and 2 for rk4.

    Returns
    -------
    ndarray of shape (n + 1, d)
        The solution at every time.
    """
    n = t.size - 1
    y = np.empty((n + 1, y0.size))
    y[0] = y0
    for k in range(n):
        yk = y[k].copy()
        k1 = f(t[k], yk, *args)
        if code == 0:
            y[k + 1] = yk + h * k1
        elif code == 1:
            k2 = f(t[k + 1], yk + h * k1, *args)
            y[k + 1] = yk + 0.5 * h * (k1 + k2)
        else:
            half = t[k] + 0.5 * h
            k2 = f(half, yk + 0.5 * h * k1, *args)
            k3 = f(half, yk + 0.5 * h * k2, *args)
            k4 = f(t[k + 1], yk + h * k3, *args)
            y[k + 1] = yk + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y


@njit
def _implicit_kernel(
    f, t, h, y0, args, theta, tolerance, maxiter, fixed_jacobian, use_fixed
):
    """Run every step of an implicit theta method, with Newton's method.

    Each step solves
    z = y + h * ((1 - theta) * f(t, y) + theta * f(t + h, z)) for z.
    Newton's method starts from the forward Euler prediction. Its
    Jacobian is either a central difference with steps scaled by the size
    of z, or a constant matrix supplied by the caller.

    Parameters
    ----------
    f : callable
        Right-hand side, already checked.
    t : ndarray of shape (n + 1,)
        The times.
    h : float
        Step size.
    y0 : ndarray of shape (d,)
        Initial state.
    args : tuple
        Extra arguments for `f`.
    theta : float
        1 for backward Euler, and 0.5 for Crank-Nicolson.
    tolerance : float
        Newton's method stops once the largest entry of the residual is at
        most tolerance * (1 + max|z|).
    maxiter : int
        Maximum number of Newton updates per step.
    fixed_jacobian : ndarray of shape (d, d)
        Constant Jacobian of `f`. All zeros when `use_fixed` is False.
    use_fixed : bool
        True to use `fixed_jacobian`, and False to use finite differences.

    Returns
    -------
    y : ndarray of shape (n + 1, d)
        The solution at every time. Rows after a failed step are not set.
    failed_step : int
        0 if every step converged, and otherwise the number of the first
        step, counted from 1, where Newton's method did not converge.
    """
    n = t.size - 1
    d = y0.size
    y = np.empty((n + 1, d))
    y[0] = y0
    identity = np.eye(d)
    # With a constant Jacobian the Newton matrix never changes, so it is
    # factored once. Without one, this factors the identity and is unused.
    factors, pivots = lu_factor_kernel(identity - h * theta * fixed_jacobian)
    for k in range(n):
        yk = y[k].copy()
        fk = f(t[k], yk, *args)
        known = yk + h * (1.0 - theta) * fk
        z = yk + h * fk

        converged = False
        for iteration in range(maxiter + 1):
            residual = z - known - h * theta * f(t[k + 1], z, *args)
            scale = 1.0 + np.max(np.abs(z))
            if np.max(np.abs(residual)) <= tolerance * scale:
                converged = True
                break
            if iteration == maxiter:
                break

            if use_fixed:
                z = z - lu_solve_kernel(factors, pivots, residual)
            else:
                jacobian = np.empty((d, d))
                for j in range(d):
                    step = _FD_STEP * max(1.0, abs(z[j]))
                    upper = z.copy()
                    upper[j] += step
                    lower = z.copy()
                    lower[j] -= step
                    jacobian[:, j] = (
                        f(t[k + 1], upper, *args) - f(t[k + 1], lower, *args)
                    ) / (upper[j] - lower[j])
                matrix = identity - h * theta * jacobian
                z = z - np.linalg.solve(matrix, residual)

        if not converged:
            return y, k + 1
        y[k + 1] = z
    return y, 0


@njit
def _verlet_kernel(a, t, h, x0, v0, args):
    """Run every step of velocity Verlet.

    Parameters
    ----------
    a : callable
        Acceleration, already checked.
    t : ndarray of shape (n + 1,)
        The times.
    h : float
        Step size.
    x0, v0 : ndarray of shape (d,)
        Initial position and velocity.
    args : tuple
        Extra arguments for `a`.

    Returns
    -------
    x : ndarray of shape (n + 1, d)
        The position at every time.
    v : ndarray of shape (n + 1, d)
        The velocity at every time.
    """
    n = t.size - 1
    x = np.empty((n + 1, x0.size))
    v = np.empty((n + 1, x0.size))
    x[0] = x0
    v[0] = v0
    acceleration = a(t[0], x0, *args)
    for k in range(n):
        v_half = v[k] + 0.5 * h * acceleration
        x_new = x[k] + h * v_half
        acceleration = a(t[k + 1], x_new, *args)
        x[k + 1] = x_new
        v[k + 1] = v_half + 0.5 * h * acceleration
    return x, v


def _as_array_function(f: Callable) -> Callable:
    """Wrap a plain Python function so that it always returns a float array.

    Parameters
    ----------
    f : callable
        User function that is not compiled with Numba.

    Returns
    -------
    callable
        Function with the same arguments that returns a float64 ndarray.
    """

    def wrapped(t, y, *args):
        return np.asarray(f(t, y, *args), dtype=np.float64)

    return wrapped


def _check_output(
    f: Callable, t: float, state: np.ndarray, args: tuple, name: str
) -> None:
    """Call the user function once, and check the shape of its result.

    Parameters
    ----------
    f : callable
        User function.
    t : float
        Start time.
    state : ndarray of shape (d,)
        Initial state. `f` receives a copy.
    args : tuple
        Extra arguments for `f`.
    name : str
        Name used in error messages.

    Raises
    ------
    ValueError
        If `f` returns complex values, or an array whose shape differs from
        that of the state.
    """
    value = np.asarray(f(t, state.copy(), *args))
    if np.iscomplexobj(value):
        raise ValueError("Complex function values not allowed")
    if value.shape != state.shape:
        raise ValueError(
            f"{name} must return a real array with the same shape as the "
            f"state, {state.shape}"
        )


def _check_span(t_span: npt.ArrayLike) -> tuple[float, float]:
    """Return the start and end times as floats, after checking them.

    Parameters
    ----------
    t_span : array_like
        Start and end times to check.

    Returns
    -------
    tuple of float
        The times (t0, t1).

    Raises
    ------
    ValueError
        If `t_span` has a complex dtype, does not have shape (2,), or
        contains NaN or infinite entries.
    """
    if np.iscomplexobj(t_span):
        raise ValueError("Complex input not allowed")
    t_span = np.array(t_span, dtype=np.float64)
    if t_span.shape != (2,):
        raise ValueError("t_span must hold two times, (t0, t1)")
    if not np.all(np.isfinite(t_span)):
        raise ValueError("t_span must be finite")
    return float(t_span[0]), float(t_span[1])


def _check_state(y0: npt.ArrayLike, name: str) -> tuple[np.ndarray, bool]:
    """Return the initial state as a float64 vector, after checking it.

    Parameters
    ----------
    y0 : float or array_like
        Initial state to check.
    name : str
        Name used in error messages.

    Returns
    -------
    state : ndarray of shape (d,)
        A new array, so that the caller's input is never modified. A scalar
        becomes an array of shape (1,).
    scalar : bool
        True if `y0` was a scalar.

    Raises
    ------
    ValueError
        If `y0` has a complex dtype, has more than one dimension, is empty,
        or contains NaN or infinite entries.
    """
    if np.iscomplexobj(y0):
        raise ValueError("Complex input not allowed")
    state = np.array(y0, dtype=np.float64)
    if state.ndim > 1:
        raise ValueError(f"{name} must be a scalar or a vector")
    if state.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(state)):
        raise ValueError(f"{name} must be finite")
    scalar = state.ndim == 0
    return np.ascontiguousarray(state.reshape(-1)), scalar


def _check_args(args: tuple) -> tuple:
    """Return args, after checking that it is a tuple.

    Parameters
    ----------
    args : tuple
        Extra arguments to check.

    Returns
    -------
    tuple
        The arguments.

    Raises
    ------
    ValueError
        If `args` is not a tuple.
    """
    if not isinstance(args, tuple):
        raise ValueError("args must be a tuple")
    return args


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


def _check_jacobian(
    jacobian: npt.ArrayLike | None, d: int
) -> tuple[np.ndarray, bool]:
    """Return the constant Jacobian as a float64 matrix, after checking it.

    Parameters
    ----------
    jacobian : array_like or None
        Constant Jacobian to check.
    d : int
        Number of equations.

    Returns
    -------
    matrix : ndarray of shape (d, d)
        A new array. All zeros if `jacobian` is None.
    use_fixed : bool
        True if `jacobian` was given.

    Raises
    ------
    ValueError
        If `jacobian` has a complex dtype, does not have shape (d, d), or
        contains NaN or infinite entries.
    """
    if jacobian is None:
        return np.zeros((d, d)), False
    if np.iscomplexobj(jacobian):
        raise ValueError("Complex input not allowed")
    matrix = np.array(jacobian, dtype=np.float64, order="C")
    if matrix.shape != (d, d):
        raise ValueError(f"jacobian must have shape ({d}, {d})")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("jacobian must be finite")
    return matrix, True
