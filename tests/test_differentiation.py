import numpy as np
import pytest
from scipy.optimize import approx_fprime

from numerics.calc.differentiation import (
    FD_METHODS,
    curl,
    derivative,
    directional_derivative,
    divergence,
    gradient,
    hessian,
    jacobian,
    laplacian,
    partial_derivative,
    second_derivative,
)

# Tolerances from theory, for functions and derivatives of size about 1.
# With the default steps, the best possible error is about eps**(1/2) = 1e-8
# for one-sided differences, eps**(2/3) = 4e-11 for central differences,
# and eps**(1/2) = 1e-8 for second differences. Each tolerance leaves a
# margin of about 100 for constants.
FIRST_TOL = {"forward": 1e-6, "backward": 1e-6, "central": 1e-8}
SECOND_TOL = 1e-5

POINT = [0.5, -1.2, 0.8]


# These functions accept one point of shape (3,) or a batch of shape (m, 3)
def scalar_field(x):
    x = np.asarray(x)
    return x[..., 0] ** 2 * x[..., 1] + x[..., 1] * np.sin(x[..., 2])


def scalar_field_gradient(x):
    x = np.asarray(x)
    return np.stack(
        [
            2 * x[..., 0] * x[..., 1],
            x[..., 0] ** 2 + np.sin(x[..., 2]),
            x[..., 1] * np.cos(x[..., 2]),
        ],
        axis=-1,
    )


def scalar_field_hessian(x):
    return np.array(
        [
            [2 * x[1], 2 * x[0], 0.0],
            [2 * x[0], 0.0, np.cos(x[2])],
            [0.0, np.cos(x[2]), -x[1] * np.sin(x[2])],
        ]
    )


def vector_field(x):
    x = np.asarray(x)
    return np.stack(
        [
            x[..., 0] ** 2 * x[..., 1],
            x[..., 1] * x[..., 2],
            np.sin(x[..., 0]) + x[..., 1] * x[..., 2] ** 2,
        ],
        axis=-1,
    )


def vector_field_jacobian(x):
    return np.array(
        [
            [2 * x[0] * x[1], x[0] ** 2, 0.0],
            [0.0, x[2], x[1]],
            [np.cos(x[0]), x[2] ** 2, 2 * x[1] * x[2]],
        ]
    )


# Every test that takes method as an argument runs once per scheme
@pytest.fixture(params=FD_METHODS)
def method(request):
    return request.param


# ---------- Known answers, worked out by hand ----------


# For f(x) = x^2 at x = 3 with h = 0.5, every value is exact in float64.
# The one-sided schemes are off by exactly h * f''(x) / 2 = 0.5.
@pytest.mark.parametrize(
    "scheme, expected",
    [("forward", 6.5), ("backward", 5.5), ("central", 6.0)],
    ids=["forward", "backward", "central"],
)
def test_derivative_known_values(scheme, expected):
    result = derivative(lambda x: x**2, 3.0, h=0.5, method=scheme)
    assert result == pytest.approx(expected)


# The central second difference is exact for polynomials of degree <= 3
@pytest.mark.parametrize(
    "f, x, expected",
    [(lambda x: x**2, 3.0, 2.0), (lambda x: x**3, 1.0, 6.0)],
    ids=["quadratic", "cubic"],
)
def test_second_derivative_known_values(f, x, expected):
    assert second_derivative(f, x, h=0.5) == pytest.approx(expected)


def test_hessian_known_value():
    result = hessian(lambda x: x[..., 0] * x[..., 1], [1.0, 2.0], h=0.5)
    assert result == pytest.approx(np.array([[0.0, 1.0], [1.0, 0.0]]))


# ---------- Agreement with exact derivatives ----------


def test_derivative_matches_exact(method):
    result = derivative(np.sin, 0.7, method=method)
    assert result == pytest.approx(np.cos(0.7), rel=FIRST_TOL[method])


def test_second_derivative_matches_exact():
    result = second_derivative(np.sin, 0.7)
    assert result == pytest.approx(-np.sin(0.7), rel=SECOND_TOL)


def test_derivative_at_many_points(method):
    x = np.array([[0.1, 0.7], [1.3, 2.0]])
    result = derivative(np.sin, x, method=method)
    assert result.shape == (2, 2)
    assert result == pytest.approx(np.cos(x), rel=FIRST_TOL[method])


def test_second_derivative_at_many_points():
    x = np.array([[0.1, 0.7], [1.3, 2.0]])
    result = second_derivative(np.sin, x)
    assert result.shape == (2, 2)
    assert result == pytest.approx(-np.sin(x), rel=SECOND_TOL)


def test_partial_derivative_matches_exact(method):
    tol = FIRST_TOL[method]
    expected = scalar_field_gradient(POINT)
    for i in range(3):
        result = partial_derivative(scalar_field, POINT, i, method=method)
        assert result == pytest.approx(expected[i], rel=tol, abs=tol)


def test_gradient_matches_exact(method):
    tol = FIRST_TOL[method]
    result = gradient(scalar_field, POINT, method=method)
    assert result.shape == (3,)
    assert result == pytest.approx(
        scalar_field_gradient(POINT), rel=tol, abs=tol
    )


def test_directional_derivative_matches_exact(method):
    tol = FIRST_TOL[method]
    v = np.array([1.0, -2.0, 0.5])
    result = directional_derivative(scalar_field, POINT, v, method=method)
    expected = np.dot(scalar_field_gradient(POINT), v)
    assert result == pytest.approx(expected, rel=tol, abs=tol)


def test_jacobian_matches_exact(method):
    tol = FIRST_TOL[method]
    result = jacobian(vector_field, POINT, method=method)
    assert result.shape == (3, 3)
    assert result == pytest.approx(
        vector_field_jacobian(POINT), rel=tol, abs=tol
    )


def test_jacobian_not_square():
    def field(x):
        return np.stack([x[..., 0] * x[..., 1], x[..., 2]], axis=-1)

    result = jacobian(field, POINT)
    expected = np.array([[POINT[1], POINT[0], 0.0], [0.0, 0.0, 1.0]])
    assert result.shape == (2, 3)
    assert result == pytest.approx(expected, rel=1e-8, abs=1e-8)


def test_divergence_matches_exact(method):
    tol = FIRST_TOL[method]
    result = divergence(vector_field, POINT, method=method)
    expected = np.trace(vector_field_jacobian(POINT))
    assert result == pytest.approx(expected, rel=tol, abs=tol)


def test_curl_matches_exact(method):
    tol = FIRST_TOL[method]
    x0, x1, x2 = POINT
    expected = np.array([x2**2 - x1, -np.cos(x0), -(x0**2)])
    result = curl(vector_field, POINT, method=method)
    assert result.shape == (3,)
    assert result == pytest.approx(expected, rel=tol, abs=tol)


def test_laplacian_matches_exact():
    expected = np.trace(scalar_field_hessian(POINT))
    assert laplacian(scalar_field, POINT) == pytest.approx(
        expected, rel=SECOND_TOL
    )


def test_hessian_matches_exact():
    result = hessian(scalar_field, POINT)
    assert result.shape == (3, 3)
    assert result == pytest.approx(
        scalar_field_hessian(POINT), rel=SECOND_TOL, abs=SECOND_TOL
    )


# ---------- Properties that must always hold ----------


# Halving h must halve the error of a first-order scheme and quarter the
# error of a second-order scheme. At these step sizes, rounding error is
# negligible.
@pytest.mark.parametrize(
    "scheme, factor",
    [("forward", 2.0), ("backward", 2.0), ("central", 4.0)],
    ids=["forward", "backward", "central"],
)
def test_convergence_order(scheme, factor):
    exact = np.cos(0.7)
    coarse = abs(derivative(np.sin, 0.7, h=1e-2, method=scheme) - exact)
    fine = abs(derivative(np.sin, 0.7, h=5e-3, method=scheme) - exact)
    assert coarse / fine == pytest.approx(factor, rel=0.05)


# Every scheme is exact for a linear function, up to rounding
def test_gradient_of_linear_function(method):
    tol = FIRST_TOL[method]
    rng = np.random.default_rng(0)
    a, x = rng.standard_normal(5), rng.standard_normal(5)
    result = gradient(lambda points: points @ a, x, method=method)
    assert result == pytest.approx(a, rel=tol, abs=tol)


def test_partial_derivative_is_gradient_entry(method):
    grad = gradient(scalar_field, POINT, method=method)
    for i in range(3):
        partial = partial_derivative(scalar_field, POINT, i, method=method)
        assert partial == pytest.approx(grad[i], rel=1e-12, abs=1e-12)


def test_directional_derivative_along_axis(method):
    tol = FIRST_TOL[method]
    for i in range(3):
        axis = np.zeros(3)
        axis[i] = 1.0
        along = directional_derivative(
            scalar_field, POINT, axis, method=method
        )
        partial = partial_derivative(scalar_field, POINT, i, method=method)
        assert along == pytest.approx(partial, rel=tol, abs=tol)


def test_directional_derivative_zero_direction(method):
    result = directional_derivative(
        scalar_field, POINT, np.zeros(3), method=method
    )
    assert result == 0.0


def test_curl_of_gradient_is_zero():
    result = curl(scalar_field_gradient, POINT)
    assert result == pytest.approx(np.zeros(3), abs=1e-8)


def test_hessian_is_symmetric():
    result = hessian(scalar_field, POINT)
    assert np.array_equal(result, result.T)


def test_laplacian_is_trace_of_hessian():
    assert laplacian(scalar_field, POINT) == pytest.approx(
        np.trace(hessian(scalar_field, POINT)), rel=SECOND_TOL
    )


def test_default_method_is_central():
    assert derivative(np.sin, 0.7) == derivative(np.sin, 0.7, method="central")


def test_scalar_input_gives_float():
    assert isinstance(derivative(np.sin, 0.7), float)
    assert isinstance(second_derivative(np.sin, 0.7), float)


def test_list_and_array_agree():
    from_list = gradient(scalar_field, POINT)
    from_array = gradient(scalar_field, np.array(POINT))
    assert np.array_equal(from_list, from_array)


def test_input_not_modified():
    x, v = np.array(POINT), np.array([1.0, -2.0, 0.5])
    x_original, v_original = x.copy(), v.copy()
    derivative(np.sin, x)
    second_derivative(np.sin, x)
    partial_derivative(scalar_field, x, 0)
    directional_derivative(scalar_field, x, v)
    gradient(scalar_field, x)
    laplacian(scalar_field, x)
    hessian(scalar_field, x)
    jacobian(vector_field, x)
    divergence(vector_field, x)
    curl(vector_field, x)
    assert np.array_equal(x, x_original)
    assert np.array_equal(v, v_original)


# Each of these must call f once, on a batch with one point per row
def test_function_is_called_with_one_batch():
    shapes = []

    def recording(x):
        shapes.append(x.shape)
        return scalar_field(x)

    gradient(recording, POINT, method="central")
    gradient(recording, POINT, method="forward")
    laplacian(recording, POINT)
    partial_derivative(recording, POINT, 0)
    assert shapes == [(6, 3), (4, 3), (7, 3), (2, 3)]


# ---------- Agreement with a trusted library ----------


# SciPy's approx_fprime uses forward differences with the same step, so the
# two results share their truncation error and differ only by rounding.
def test_gradient_matches_scipy():
    h = 1e-7
    result = gradient(scalar_field, POINT, h=h, method="forward")
    expected = approx_fprime(np.array(POINT), scalar_field, h)
    assert result == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_jacobian_matches_scipy():
    h = 1e-7
    result = jacobian(vector_field, POINT, h=h, method="forward")
    expected = approx_fprime(np.array(POINT), vector_field, h)
    assert result == pytest.approx(expected, rel=1e-6, abs=1e-6)


# ---------- Bad input ----------


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: derivative(np.sin, 0.7, method="sideways"), "not a valid"),
        (lambda: gradient(scalar_field, POINT, method="x"), "not a valid"),
        (lambda: derivative(np.sin, 0.7, h=0.0), "positive"),
        (lambda: derivative(np.sin, 0.7, h=-1e-3), "positive"),
        (lambda: derivative(np.sin, 0.7, h=np.inf), "positive"),
        (lambda: second_derivative(np.sin, 0.7, h=-1.0), "positive"),
        (lambda: laplacian(scalar_field, POINT, h=0.0), "positive"),
        (lambda: hessian(scalar_field, POINT, h=np.nan), "positive"),
        (lambda: derivative(np.sin, 1j), "Complex"),
        (lambda: derivative(np.sin, np.inf), "finite"),
        (lambda: derivative(np.sin, [0.7, np.nan]), "finite"),
        (lambda: derivative(np.sin, 1e20, h=1e-8), "too small"),
        (lambda: second_derivative(np.sin, 1e20, h=1e-8), "too small"),
        (lambda: gradient(scalar_field, [1e20, 1.0, 2.0]), "too small"),
        (lambda: derivative(lambda x: x[:1], [0.7, 0.8]), "f must return"),
        (lambda: gradient(scalar_field, [[1.0, 2.0, 3.0]]), "not a vector"),
        (lambda: gradient(scalar_field, []), "empty"),
        (lambda: gradient(scalar_field, [np.nan, 1.0, 2.0]), "finite"),
        (lambda: gradient(scalar_field, [1j, 1.0, 2.0]), "Complex"),
        (lambda: gradient(vector_field, POINT), "f must return"),
        (lambda: gradient(lambda x: 1j * x[..., 0], POINT), "Complex"),
        (
            lambda: directional_derivative(scalar_field, POINT, [1.0, 0.0]),
            "same length",
        ),
        (lambda: jacobian(scalar_field, POINT), "F must return"),
        (lambda: divergence(lambda x: x[..., :2], POINT), "length 3"),
        (lambda: curl(lambda x: x, [1.0, 2.0]), "3 dimensions"),
    ],
    ids=[
        "method-derivative",
        "method-gradient",
        "h-zero",
        "h-negative",
        "h-infinite",
        "h-second-derivative",
        "h-laplacian",
        "h-hessian-nan",
        "x-complex-scalar",
        "x-infinite-scalar",
        "x-nan-in-array",
        "h-too-small-derivative",
        "h-too-small-second-derivative",
        "h-too-small-gradient",
        "f-wrong-length",
        "x-2d",
        "x-empty",
        "x-nan",
        "x-complex",
        "f-returns-vectors",
        "f-returns-complex",
        "v-length",
        "F-returns-scalars",
        "F-wrong-length",
        "curl-2d",
    ],
)
def test_invalid_input_raises(call, message):
    with pytest.raises(ValueError, match=message):
        call()


# A function written for one point must be rejected, not misread. The
# second case has a square batch (two points in two dimensions), where the
# shapes would otherwise match by accident.
@pytest.mark.parametrize(
    "call",
    [
        lambda: gradient(lambda x: np.sum(x**2), POINT),
        lambda: partial_derivative(lambda x: x[0] ** 2 + x[1], [1.0, 2.0], 0),
    ],
    ids=["returns-scalar", "square-batch"],
)
def test_single_point_function_raises(call):
    with pytest.raises(ValueError, match="f must return"):
        call()


@pytest.mark.parametrize("i", [-1, 3], ids=["negative", "too-large"])
def test_partial_derivative_index_out_of_range(i):
    with pytest.raises(IndexError, match="out of range"):
        partial_derivative(scalar_field, POINT, i)


# ---------- Known limitations ----------


@pytest.mark.xfail(
    strict=True,
    reason="The default step is absolute, so it is too small when |x| is "
    "large: at x = 1e10 it spans only 3 float64 spacings.",
)
def test_default_step_at_large_x():
    assert derivative(lambda x: x**2, 1e10) == pytest.approx(2e10)
