import math

import numpy as np
import pytest
from numba import njit
from scipy import integrate

from numerics.calc.ode import (
    ODE_METHODS,
    amplification,
    solve_ode,
    velocity_verlet,
)
from numerics.calc.quadrature import riemann_sum, simpson, trapezoid

ORDERS = {
    "forward_euler": 1,
    "heun": 2,
    "rk4": 4,
    "backward_euler": 1,
    "crank_nicolson": 2,
}
EXPLICIT = ["forward_euler", "heun", "rk4"]
IMPLICIT = ["backward_euler", "crank_nicolson"]

# Newton tolerance used in these tests, so that the implicit methods are
# limited by their own order and not by the solve
NEWTON_TOL = 1e-13

# For y' = -lambda y, one step multiplies y by this function of z = h lambda
AMPLIFICATION = {
    "forward_euler": lambda z: 1 - z,
    "heun": lambda z: 1 - z + z**2 / 2,
    "rk4": lambda z: 1 - z + z**2 / 2 - z**3 / 6 + z**4 / 24,
    "backward_euler": lambda z: 1 / (1 + z),
    "crank_nicolson": lambda z: (1 - z / 2) / (1 + z / 2),
}

# For the harmonic oscillator, one step multiplies the energy by this
ENERGY_FACTOR = {
    "forward_euler": lambda h: 1 + h**2,
    "heun": lambda h: 1 + h**4 / 4,
    "rk4": lambda h: 1 - h**6 / 72 + h**8 / 576,
    "backward_euler": lambda h: 1 / (1 + h**2),
    "crank_nicolson": lambda h: 1.0,
}


def growth(t, y):
    return y


def decay(t, y, rate):
    return -rate * y


def oscillator(t, y):
    return np.array([y[1], -y[0]])


def logistic(t, y):
    return y * (1 - y)


def pendulum(t, y):
    return np.array([y[1], -np.sin(y[0])])


def spring(t, x):
    return -x


@njit
def compiled_decay(t, y, rates):
    return -rates * y


@njit
def compiled_spring(t, x, stiffness):
    return -stiffness * x


def solve(f, t_span, y0, n, method, **kwargs):
    """Call solve_ode with the tight Newton tolerance."""
    return solve_ode(
        f, t_span, y0, n, method=method, tolerance=NEWTON_TOL, **kwargs
    )


# Every test that takes method as an argument runs once per method
@pytest.fixture(params=ODE_METHODS)
def method(request):
    return request.param


# ---------- Known answers, worked out by hand ----------


# For y' = y with h = 0.5, each step multiplies y by a factor that can be
# worked out by hand for each method
@pytest.mark.parametrize(
    "name, factor",
    [
        ("forward_euler", 1.5),
        ("heun", 1.625),
        ("rk4", 1.6484375),
        ("backward_euler", 2.0),
        ("crank_nicolson", 5 / 3),
    ],
    ids=ODE_METHODS,
)
def test_known_values(name, factor):
    t, y = solve(growth, (0, 1), 1.0, 2, name)
    assert t == pytest.approx(np.array([0.0, 0.5, 1.0]))
    assert y == pytest.approx(np.array([1.0, factor, factor**2]), rel=1e-9)


# One velocity Verlet step for x'' = -x from x = 1, v = 0 with h = 0.5:
# v_half = -0.25, x = 0.875, v = -0.25 - 0.25 * 0.875 = -0.46875
def test_verlet_known_values():
    _, x, v = velocity_verlet(spring, (0, 0.5), 1.0, 0.0, 1)
    assert x == pytest.approx(np.array([1.0, 0.875]))
    assert v == pytest.approx(np.array([0.0, -0.46875]))


# A constant slope gives a straight line, which every method follows
def test_exact_for_constant_slope(method):
    t, y = solve(lambda t, y: 3.0 + 0 * y, (0, 2), -1.0, 5, method)
    assert y == pytest.approx(-1.0 + 3.0 * t, rel=1e-9)


# Velocity Verlet is exact for a constant acceleration
def test_verlet_exact_for_constant_acceleration():
    t, x, v = velocity_verlet(
        lambda t, x: np.full_like(x, -9.8), (0, 2), 2.0, 3.0, 7
    )
    assert x == pytest.approx(2.0 + 3.0 * t - 4.9 * t**2, rel=1e-12)
    assert v == pytest.approx(3.0 - 9.8 * t, rel=1e-12)


# ---------- Convergence and stability, from theory ----------


def test_linear_amplification(method):
    rate, h, n = 3.0, 0.1, 10
    _, y = solve(decay, (0, n * h), 2.0, n, method, args=(rate,))
    expected = 2.0 * AMPLIFICATION[method](h * rate) ** n
    assert y[-1] == pytest.approx(expected, rel=1e-9)


# Doubling n must divide the error by 2^order
def test_convergence_order(method):
    coarse = abs(solve(growth, (0, 1), 1.0, 50, method)[1][-1] - math.e)
    fine = abs(solve(growth, (0, 1), 1.0, 100, method)[1][-1] - math.e)
    assert coarse / fine == pytest.approx(2.0 ** ORDERS[method], rel=0.05)


def test_verlet_convergence_order():
    def error(n):
        _, x, _ = velocity_verlet(spring, (0, 1), 1.0, 0.0, n)
        return abs(x[-1] - math.cos(1.0))

    assert error(50) / error(100) == pytest.approx(4.0, rel=0.05)


# The logistic equation is nonlinear, so the implicit methods need more
# than one Newton update per step. Its exact solution is known.
def test_logistic_matches_exact(method):
    tolerance = {1: 5e-3, 2: 1e-5, 4: 1e-9}[ORDERS[method]]
    _, y = solve(logistic, (0, 5), 0.1, 2000, method)
    exact = 1 / (1 + 9 * math.exp(-5.0))
    assert y[-1] == pytest.approx(exact, rel=tolerance)


def test_oscillator_matches_exact(method):
    tolerance = {1: 2e-3, 2: 1e-6, 4: 1e-9}[ORDERS[method]]
    _, y = solve(oscillator, (0, 1), [1.0, 0.0], 1000, method)
    exact = np.array([math.cos(1.0), -math.sin(1.0)])
    assert y[-1] == pytest.approx(exact, abs=tolerance)


# For the harmonic oscillator, each step multiplies the energy by a known
# factor: above 1 for forward Euler and Heun, below 1 for rk4 and backward
# Euler, and exactly 1 for Crank-Nicolson
def test_oscillator_energy(method):
    n, h = 50, 0.1
    _, y = solve(oscillator, (0, n * h), [1.0, 0.0], n, method)
    energy = 0.5 * np.sum(y**2, axis=1)
    expected = ENERGY_FACTOR[method](h) ** n
    assert energy[-1] / energy[0] == pytest.approx(expected, rel=1e-9)


# Velocity Verlet conserves v^2 + (1 - h^2 / 4) x^2 exactly for x'' = -x
def test_verlet_conserves_modified_energy():
    n, h = 1000, 0.5
    _, x, v = velocity_verlet(spring, (0, n * h), 1.0, 0.0, n)
    modified = v**2 + (1 - h**2 / 4) * x**2
    assert modified == pytest.approx(modified[0], rel=1e-10)


# The implicit methods stay stable where the explicit ones do not: here
# h lambda = 5
@pytest.mark.parametrize("name", IMPLICIT)
def test_implicit_methods_are_stable_on_stiff_problem(name):
    _, y = solve(decay, (0, 1), 1.0, 20, name, args=(100.0,))
    assert abs(y[-1]) < 1.0


# ---------- Properties that must always hold ----------


# When the slope depends only on t, each method reduces to a quadrature
# rule from numerics.integration
def test_reduces_to_quadrature_rule(method):
    expected = {
        "forward_euler": riemann_sum(np.sin, 0, 2, 7, "left"),
        "backward_euler": riemann_sum(np.sin, 0, 2, 7, "right"),
        "heun": trapezoid(np.sin, 0, 2, 7),
        "crank_nicolson": trapezoid(np.sin, 0, 2, 7),
        "rk4": simpson(np.sin, 0, 2, 14),
    }[method]
    _, y = solve(lambda t, y: np.sin(t) + 0 * y, (0, 2), 0.0, 7, method)
    assert y[-1] == pytest.approx(expected, rel=1e-10)


# Stepping backward in time with y' = y is the same as h lambda = 0.1
def test_backward_in_time(method):
    n = 10
    t, y = solve(growth, (1, 0), math.e, n, method)
    assert t[0] == 1.0 and t[-1] == 0.0
    expected = math.e * AMPLIFICATION[method](0.1) ** n
    assert y[-1] == pytest.approx(expected, rel=1e-9)


# Velocity Verlet is time-reversible: stepping back returns to the start
def test_verlet_is_time_reversible():
    _, x, v = velocity_verlet(spring, (0, 5), 1.0, 0.0, 100)
    _, x_back, v_back = velocity_verlet(spring, (5, 0), x[-1], v[-1], 100)
    assert x_back[-1] == pytest.approx(1.0, abs=1e-10)
    assert v_back[-1] == pytest.approx(0.0, abs=1e-10)


def test_output_shapes(method):
    t, y = solve(growth, (0, 1), 1.0, 4, method)
    assert t.shape == (5,)
    assert y.shape == (5,)

    t, y = solve(oscillator, (0, 1), [1.0, 0.0], 4, method)
    assert t.shape == (5,)
    assert y.shape == (5, 2)
    assert np.array_equal(y[0], [1.0, 0.0])


def test_verlet_output_shapes():
    t, x, v = velocity_verlet(spring, (0, 1), 1.0, 0.0, 4)
    assert t.shape == x.shape == v.shape == (5,)

    t, x, v = velocity_verlet(spring, (0, 1), [1.0, 2.0], [0.0, 0.0], 4)
    assert x.shape == v.shape == (5, 2)
    assert np.array_equal(x[0], [1.0, 2.0])


def test_zero_length_interval(method):
    _, y = solve(growth, (1, 1), 2.0, 3, method)
    assert y == pytest.approx(np.full(4, 2.0))


def test_default_method_is_rk4():
    _, default = solve_ode(growth, (0, 1), 1.0, 4)
    _, rk4 = solve_ode(growth, (0, 1), 1.0, 4, method="rk4")
    assert np.array_equal(default, rk4)


def test_input_not_modified(method):
    y0 = np.array([1.0, 0.0])
    y0_original = y0.copy()
    solve(oscillator, (0, 1), y0, 4, method)
    assert np.array_equal(y0, y0_original)


# The compiled kernel and the plain Python loop are the same source, so
# they must agree
def test_compiled_matches_python(method):
    rates = np.array([1.0, 3.0])
    _, compiled = solve(
        compiled_decay, (0, 1), [1.0, 2.0], 20, method, args=(rates,)
    )
    _, python = solve(
        compiled_decay.py_func, (0, 1), [1.0, 2.0], 20, method, args=(rates,)
    )
    assert compiled == pytest.approx(python, rel=1e-10)


def test_verlet_compiled_matches_python():
    stiffness = np.array([1.0, 4.0])
    compiled = velocity_verlet(
        compiled_spring, (0, 2), [1.0, 0.5], [0.0, 1.0], 40, args=(stiffness,)
    )
    python = velocity_verlet(
        compiled_spring.py_func,
        (0, 2),
        [1.0, 0.5],
        [0.0, 1.0],
        40,
        args=(stiffness,),
    )
    assert compiled[1] == pytest.approx(python[1], rel=1e-12)
    assert compiled[2] == pytest.approx(python[2], rel=1e-12)


# ---------- Agreement with a trusted library ----------


def test_rk4_matches_scipy():
    _, y = solve_ode(pendulum, (0, 5), [1.0, 0.0], 2000, method="rk4")
    reference = integrate.solve_ivp(
        pendulum, (0, 5), [1.0, 0.0], rtol=1e-11, atol=1e-12
    )
    assert y[-1] == pytest.approx(reference.y[:, -1], abs=1e-7)


def test_verlet_matches_scipy():
    _, x, v = velocity_verlet(lambda t, x: -np.sin(x), (0, 5), 1.0, 0.0, 2000)
    reference = integrate.solve_ivp(
        pendulum, (0, 5), [1.0, 0.0], rtol=1e-11, atol=1e-12
    )
    assert x[-1] == pytest.approx(reference.y[0, -1], abs=1e-4)
    assert v[-1] == pytest.approx(reference.y[1, -1], abs=1e-4)


# ---------- A constant Jacobian for Newton's method ----------


# For a linear problem, the supplied matrix and the finite difference
# Jacobian must give the same solution
@pytest.mark.parametrize("name", IMPLICIT)
def test_fixed_jacobian_matches_finite_differences(name):
    matrix = np.array([[-2.0, 1.0], [1.0, -3.0]])

    def linear(t, y):
        return matrix @ y

    _, finite = solve(linear, (0, 1), [1.0, 2.0], 10, name)
    _, fixed = solve(linear, (0, 1), [1.0, 2.0], 10, name, jacobian=matrix)
    assert fixed == pytest.approx(finite, rel=1e-9)


@pytest.mark.parametrize("name", IMPLICIT)
def test_fixed_jacobian_compiled_matches_python(name):
    rates = np.array([1.0, 3.0])
    jacobian = -np.diag(rates)
    _, compiled = solve(
        compiled_decay,
        (0, 1),
        [1.0, 2.0],
        20,
        name,
        args=(rates,),
        jacobian=jacobian,
    )
    _, python = solve(
        compiled_decay.py_func,
        (0, 1),
        [1.0, 2.0],
        20,
        name,
        args=(rates,),
        jacobian=jacobian,
    )
    assert compiled == pytest.approx(python, rel=1e-10)


# An inexact Jacobian (here zero) changes the number of Newton updates,
# not the answer
@pytest.mark.parametrize("name", IMPLICIT)
def test_approximate_jacobian_still_converges(name):
    tolerance = {1: 5e-3, 2: 1e-5}[ORDERS[name]]
    _, y = solve(logistic, (0, 5), 0.1, 2000, name, jacobian=[[0.0]])
    exact = 1 / (1 + 9 * math.exp(-5.0))
    assert y[-1] == pytest.approx(exact, rel=tolerance)


@pytest.mark.parametrize(
    "jacobian, message",
    [
        ([[1.0, 2.0]], "must have shape"),
        ([[np.nan]], "finite"),
        ([[1j]], "Complex"),
    ],
    ids=["shape", "nan", "complex"],
)
def test_invalid_jacobian_raises(jacobian, message):
    with pytest.raises(ValueError, match=message):
        solve_ode(
            growth, (0, 1), 1.0, 4, method="backward_euler", jacobian=jacobian
        )


# ----- amplification -----


# One step on y' = -3 y with h = 0.1 must multiply y by the factor at z = 0.3
def test_amplification_matches_one_step(method):
    _, y = solve(decay, (0, 0.1), 1.0, 1, method, args=(3.0,))
    assert y[-1] == pytest.approx(float(amplification(method, 0.3)), rel=1e-9)


def test_amplification_invalid_method_raises():
    with pytest.raises(ValueError, match="not a valid"):
        amplification("leapfrog", 0.3)


# ---------- Bad input and failures ----------


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: solve_ode(growth, (0, 1), 1.0, 4, method="x"), "not a valid"),
        (lambda: solve_ode(growth, (0, 1), 1.0, 0), "positive"),
        (lambda: solve_ode(growth, (0, 1, 2), 1.0, 4), "two times"),
        (lambda: solve_ode(growth, 1.0, 1.0, 4), "two times"),
        (lambda: solve_ode(growth, (0, np.inf), 1.0, 4), "finite"),
        (lambda: solve_ode(growth, (0, 1j), 1.0, 4), "Complex"),
        (
            lambda: solve_ode(growth, (0, 1), [[1.0, 2.0]], 4),
            "scalar or a vector",
        ),
        (lambda: solve_ode(growth, (0, 1), [], 4), "empty"),
        (lambda: solve_ode(growth, (0, 1), np.nan, 4), "finite"),
        (lambda: solve_ode(growth, (0, 1), 1j, 4), "Complex"),
        (
            lambda: solve_ode(lambda t, y: y[:1], (0, 1), [1.0, 2.0], 4),
            "f must return",
        ),
        (lambda: solve_ode(lambda t, y: 3.0, (0, 1), 1.0, 4), "f must return"),
        (lambda: solve_ode(lambda t, y: 1j * y, (0, 1), 1.0, 4), "Complex"),
        (lambda: solve_ode(decay, (0, 1), 1.0, 4, args=[1.0]), "tuple"),
        (lambda: solve_ode(growth, (0, 1), 1.0, 4, tolerance=0), "positive"),
        (lambda: solve_ode(growth, (0, 1), 1.0, 4, maxiter=0), "positive"),
        (
            lambda: velocity_verlet(spring, (0, 1), [1.0, 2.0], [0.0], 4),
            "same shape",
        ),
        (lambda: velocity_verlet(spring, (0, 1), 1.0, [0.0], 4), "same shape"),
        (
            lambda: velocity_verlet(lambda t, x: 1.0, (0, 1), 1.0, 0.0, 4),
            "a must return",
        ),
        (lambda: velocity_verlet(spring, (0, 1), 1.0, 0.0, 0), "positive"),
    ],
    ids=[
        "method",
        "n-zero",
        "t-span-three",
        "t-span-scalar",
        "t-span-infinite",
        "t-span-complex",
        "y0-2d",
        "y0-empty",
        "y0-nan",
        "y0-complex",
        "f-wrong-length",
        "f-returns-scalar",
        "f-returns-complex",
        "args-list",
        "tolerance-zero",
        "maxiter-zero",
        "verlet-lengths",
        "verlet-scalar-and-vector",
        "verlet-a-returns-scalar",
        "verlet-n-zero",
    ],
)
def test_invalid_input_raises(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_non_integer_count_raises():
    with pytest.raises(TypeError):
        solve_ode(growth, (0, 1), 1.0, 2.5)


# One Newton update is not enough for a strongly nonlinear step this large
def test_newton_failure_raises():
    with pytest.raises(RuntimeError, match="not converged"):
        solve_ode(
            lambda t, y: -(y**3),
            (0, 10),
            5.0,
            1,
            method="backward_euler",
            maxiter=1,
        )


# ---------- Known limitations ----------


# The true solution of y' = -100 y decays to nearly zero by t = 1
@pytest.mark.parametrize("name", EXPLICIT)
@pytest.mark.xfail(
    strict=True,
    reason="Explicit methods are unstable when h * lambda is too large: "
    "here h = 0.05 and lambda = 100, so each step makes y grow.",
)
def test_explicit_methods_on_stiff_problem(name):
    _, y = solve(decay, (0, 1), 1.0, 20, name, args=(100.0,))
    assert abs(y[-1]) < 1.0
