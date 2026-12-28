import numpy as np
import pytest
from scipy.sparse import csgraph, csr_array
from scipy.spatial import cKDTree

from numerics.graphs import (
    graph_laplacian,
    harmonic_solution,
    knn_graph,
    label_flow,
    label_flow_system,
    label_propagation,
    two_moons,
)
from numerics.integration import solve_ode


def path_weights(n):
    """Return the weight matrix of the path graph on n nodes."""
    W = np.zeros((n, n))
    index = np.arange(n - 1)
    W[index, index + 1] = 1.0
    W[index + 1, index] = 1.0
    return W


# A connected graph that needs no randomness: 40 evenly spaced points on a
# line, each joined to its nearest neighbors
@pytest.fixture
def line_problem():
    points = np.column_stack([np.linspace(0, 1, 40), np.zeros(40)])
    W = knn_graph(points, 4)
    labeled = np.array([0, 39])
    values = np.array([-1.0, 1.0])
    return W, labeled, values


# ---------- Known answers, worked out by hand ----------


# With one neighbor each, the points 0, 1, 2.5, 10 on a line form a path:
# 0 and 1 choose each other, 2.5 chooses 1, and 10 chooses 2.5
def test_knn_graph_known_value():
    points = np.array([[0.0], [1.0], [2.5], [10.0]])
    assert np.array_equal(knn_graph(points, 1).toarray(), path_weights(4))


def test_laplacian_known_value():
    expected = np.array(
        [[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]]
    )
    assert np.array_equal(graph_laplacian(path_weights(3)).toarray(), expected)


# On a path with its two ends labeled, the harmonic solution is the
# straight line between the labels
def test_harmonic_solution_on_path():
    u = harmonic_solution(path_weights(5), [0, 4], [0.0, 1.0])
    assert u == pytest.approx(np.array([0.0, 0.25, 0.5, 0.75, 1.0]))


# On a path of 4 nodes with node 0 labeled 1: after one step node 1 is the
# average of 1 and 0, and after two steps node 2 is the average of 0.5 and 0
def test_label_propagation_known_values():
    W = path_weights(4)
    one = label_propagation(W, [0], [1.0], 1)
    two = label_propagation(W, [0], [1.0], 2)
    assert one == pytest.approx(np.array([1.0, 0.5, 0.0, 0.0]))
    assert two == pytest.approx(np.array([1.0, 0.5, 0.25, 0.0]))


# Without noise, each class lies exactly on its circle
def test_two_moons_without_noise():
    points, classes = two_moons(50, noise=0.0, rng=0)
    upper, lower = points[classes == 0], points[classes == 1]
    assert np.sum(upper**2, axis=1) == pytest.approx(1.0)
    assert np.sum((lower - [1.0, 0.5]) ** 2, axis=1) == pytest.approx(1.0)
    assert np.all(upper[:, 1] >= 0)
    assert np.all(lower[:, 1] <= 0.5)


# ---------- Properties that must always hold ----------


def test_two_moons_shapes_and_seed():
    points, classes = two_moons(51, rng=0)
    again, _ = two_moons(51, rng=0)
    assert points.shape == (51, 2)
    assert np.array_equal(classes, [0] * 25 + [1] * 26)
    assert np.array_equal(points, again)


def test_knn_graph_properties():
    points, _ = two_moons(80, rng=0)
    W = knn_graph(points, 6).toarray()
    assert np.array_equal(W, W.T)
    assert np.all(np.diag(W) == 0)
    assert set(np.unique(W)) == {0.0, 1.0}
    assert np.all(W.sum(axis=1) >= 6)


def test_laplacian_properties():
    points, _ = two_moons(80, rng=0)
    L = graph_laplacian(knn_graph(points, 6)).toarray()
    assert np.array_equal(L, L.T)
    assert L.sum(axis=1) == pytest.approx(0.0, abs=1e-12)
    assert np.linalg.eigvalsh(L).min() >= -1e-10


# Every unlabeled value is the average of its neighbors, and no value lies
# outside the range of the labels
def test_harmonic_solution_properties(line_problem):
    W, labeled, values = line_problem
    u = harmonic_solution(W, labeled, values)
    residual = graph_laplacian(W) @ u
    unlabeled = np.setdiff1d(np.arange(40), labeled)
    assert residual[unlabeled] == pytest.approx(0.0, abs=1e-10)
    assert np.array_equal(u[labeled], values)
    assert u.min() >= -1.0 and u.max() <= 1.0


def test_label_propagation_converges_to_harmonic_solution():
    W = path_weights(5)
    result = label_propagation(W, [0, 4], [0.0, 1.0], 200)
    assert result == pytest.approx(
        harmonic_solution(W, [0, 4], [0.0, 1.0]), abs=1e-10
    )


# Label propagation is forward Euler with step size 1 on the label flow
def test_label_propagation_is_forward_euler(line_problem):
    W, labeled, values = line_problem
    unlabeled, args, _ = label_flow_system(W, labeled, values)
    _, u = solve_ode(
        label_flow,
        (0, 20),
        np.zeros(unlabeled.size),
        20,
        method="forward_euler",
        args=args,
    )
    propagated = label_propagation(W, labeled, values, 20)
    assert propagated[unlabeled] == pytest.approx(u[-1], abs=1e-12)


# The label flow is linear: its slope is the Jacobian times the state,
# plus the source scaled by the inverse degrees
def test_label_flow_matches_jacobian(line_problem):
    W, labeled, values = line_problem
    unlabeled, args, jacobian = label_flow_system(W, labeled, values)
    inverse_degrees, source = args[3], args[4]
    state = np.linspace(-1, 1, unlabeled.size)
    expected = jacobian @ state + inverse_degrees * source
    assert label_flow(0.0, state, *args) == pytest.approx(expected, abs=1e-12)


# A few very large backward Euler steps land on the steady state, which is
# the harmonic solution
def test_backward_euler_reaches_harmonic_solution(line_problem):
    W, labeled, values = line_problem
    unlabeled, args, jacobian = label_flow_system(W, labeled, values)
    _, u = solve_ode(
        label_flow,
        (0, 2e4),
        np.zeros(unlabeled.size),
        20,
        method="backward_euler",
        args=args,
        jacobian=jacobian,
    )
    expected = harmonic_solution(W, labeled, values)[unlabeled]
    assert u[-1] == pytest.approx(expected, abs=1e-8)


def test_input_not_modified(line_problem):
    W, labeled, values = line_problem
    dense = W.toarray()
    labeled_original, values_original = labeled.copy(), values.copy()
    harmonic_solution(W, labeled, values)
    label_propagation(W, labeled, values, 3)
    label_flow_system(W, labeled, values)
    assert np.array_equal(W.toarray(), dense)
    assert np.array_equal(labeled, labeled_original)
    assert np.array_equal(values, values_original)


def test_dense_and_sparse_input_agree():
    dense = path_weights(5)
    from_dense = harmonic_solution(dense, [0, 4], [0.0, 1.0])
    from_sparse = harmonic_solution(csr_array(dense), [0, 4], [0.0, 1.0])
    assert np.array_equal(from_dense, from_sparse)


# ---------- Agreement with a trusted library ----------


def test_knn_graph_matches_scipy_tree():
    points, _ = two_moons(80, rng=0)
    k = 6
    W = knn_graph(points, k).toarray()
    _, neighbors = cKDTree(points).query(points, k + 1)
    for i in range(80):
        assert np.all(W[i, neighbors[i, 1:]] == 1.0)


def test_laplacian_matches_scipy():
    points, _ = two_moons(80, rng=0)
    W = knn_graph(points, 6)
    expected = csgraph.laplacian(W.toarray())
    assert np.array_equal(graph_laplacian(W).toarray(), expected)


# ---------- Bad input ----------


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: two_moons(1), "at least 2"),
        (lambda: two_moons(10, noise=-1.0), "non-negative"),
        (lambda: knn_graph([1.0, 2.0, 3.0], 1), "2-D"),
        (lambda: knn_graph([[1.0]], 1), "at least 2 points"),
        (lambda: knn_graph([[1.0], [np.nan]], 1), "finite"),
        (lambda: knn_graph([[1.0], [2.0]], 2), "k must satisfy"),
        (lambda: knn_graph([[1.0], [2.0]], 0), "k must satisfy"),
        (lambda: graph_laplacian(np.ones((2, 3))), "square"),
        (lambda: graph_laplacian([[0.0, 1.0], [2.0, 0.0]]), "symmetric"),
        (lambda: graph_laplacian([[0.0, -1.0], [-1.0, 0.0]]), "negative"),
        (
            lambda: harmonic_solution(path_weights(4), [0, 7], [1.0, 2.0]),
            "in the range",
        ),
        (
            lambda: harmonic_solution(path_weights(4), [0, 0], [1.0, 2.0]),
            "distinct",
        ),
        (
            lambda: harmonic_solution(path_weights(4), [0.5], [1.0]),
            "integer indices",
        ),
        (
            lambda: harmonic_solution(path_weights(4), [], []),
            "integer indices",
        ),
        (
            lambda: harmonic_solution(path_weights(2), [0, 1], [1.0, 2.0]),
            "must be unlabeled",
        ),
        (
            lambda: harmonic_solution(path_weights(4), [0, 1], [1.0]),
            "same shape",
        ),
        (
            lambda: harmonic_solution(path_weights(4), [0], [np.nan]),
            "finite",
        ),
        (
            lambda: harmonic_solution(np.zeros((3, 3)), [0], [1.0]),
            "connected component",
        ),
        (
            lambda: label_propagation(path_weights(4), [0], [1.0], 0),
            "positive",
        ),
    ],
    ids=[
        "moons-n",
        "moons-noise",
        "knn-1d",
        "knn-one-point",
        "knn-nan",
        "knn-k-too-large",
        "knn-k-zero",
        "laplacian-not-square",
        "laplacian-not-symmetric",
        "laplacian-negative",
        "labeled-out-of-range",
        "labeled-repeated",
        "labeled-not-integer",
        "labeled-empty",
        "all-labeled",
        "values-length",
        "values-nan",
        "component-without-label",
        "steps-zero",
    ],
)
def test_invalid_input_raises(call, message):
    with pytest.raises(ValueError, match=message):
        call()
