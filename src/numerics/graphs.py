import operator

import numpy as np
import numpy.typing as npt
from numba import njit
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

__all__ = [
    "graph_laplacian",
    "harmonic_solution",
    "knn_graph",
    "label_flow",
    "label_flow_system",
    "label_propagation",
    "two_moons",
]


def two_moons(
    n: int, noise: float = 0.1, rng: np.random.Generator | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Generate points on two interleaved half circles.

    Class 0 lies on the upper half of the unit circle centered at (0, 0),
    and class 1 on the lower half of the unit circle centered at (1, 0.5).
    Angles are uniform, and independent normal noise is added to every
    coordinate.

    Parameters
    ----------
    n : int
        Total number of points, at least 2. The first n // 2 points are
        class 0, and the rest are class 1.
    noise : float, default=0.1
        Standard deviation of the noise, non-negative and finite.
    rng : numpy.random.Generator, optional
        Random generator or seed.

    Returns
    -------
    points : ndarray of shape (n, 2)
        The points.
    classes : ndarray of shape (n,)
        The class of each point, 0 or 1.

    Raises
    ------
    ValueError
        If `n` is less than 2, or if `noise` is negative or not finite.
    TypeError
        If `n` is not an integer.
    """
    n = operator.index(n)
    if n < 2:
        raise ValueError("n must be at least 2")
    if not (np.isfinite(noise) and noise >= 0):
        raise ValueError("noise must be non-negative and finite")
    rng = np.random.default_rng(rng)

    first = n // 2
    angles = rng.uniform(0, np.pi, size=n)
    points = np.empty((n, 2))
    points[:first, 0] = np.cos(angles[:first])
    points[:first, 1] = np.sin(angles[:first])
    points[first:, 0] = 1 - np.cos(angles[first:])
    points[first:, 1] = 0.5 - np.sin(angles[first:])
    points += noise * rng.standard_normal(size=(n, 2))

    classes = np.zeros(n, dtype=np.int64)
    classes[first:] = 1
    return points, classes


def knn_graph(points: npt.ArrayLike, k: int) -> csr_array:
    """Build a symmetric k-nearest-neighbor graph with unit weights.

    Nodes i and j are joined if j is among the k nearest points to i, or i
    is among the k nearest points to j, in Euclidean distance.

    Parameters
    ----------
    points : array_like of shape (n, d)
        The points, one per row, with n >= 2 and finite entries.
    k : int
        Number of neighbors, with 1 <= k < n.

    Returns
    -------
    scipy.sparse.csr_array of shape (n, n)
        The weight matrix: symmetric, with entries 0 or 1 and a zero
        diagonal. Every node has degree at least k.

    Raises
    ------
    ValueError
        If `points` has a complex dtype, is not 2-D, has fewer than 2 rows,
        or contains NaN or infinite entries, or if `k` is not in the range
        1 <= k < n.
    TypeError
        If `k` is not an integer.
    """
    if np.iscomplexobj(points):
        raise ValueError("Complex input not allowed")
    points = np.array(points, dtype=np.float64)
    if points.ndim != 2:
        raise ValueError("points must be a 2-D array with one point per row")
    n = points.shape[0]
    if n < 2:
        raise ValueError("points must hold at least 2 points")
    if not np.all(np.isfinite(points)):
        raise ValueError("points must be finite")
    k = operator.index(k)
    if not 1 <= k < n:
        raise ValueError(f"k must satisfy 1 <= k < {n}")

    # Squared distances between every pair of points
    squares = np.sum(points**2, axis=1)
    distances = squares[:, np.newaxis] + squares[np.newaxis, :]
    distances -= 2 * points @ points.T
    np.fill_diagonal(distances, np.inf)

    neighbors = np.argpartition(distances, k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    directed = csr_array(
        (np.ones(n * k), (rows, neighbors.ravel())), shape=(n, n)
    )
    return csr_array(directed.maximum(directed.T))


def graph_laplacian(W: npt.ArrayLike) -> csr_array:
    """Return the Laplacian L = D - W of a weighted graph.

    D is the diagonal matrix of degrees, the row sums of W.

    Parameters
    ----------
    W : array_like or sparse array of shape (n, n)
        Weight matrix: symmetric, with finite, non-negative entries.

    Returns
    -------
    scipy.sparse.csr_array of shape (n, n)
        The Laplacian. It is symmetric, its rows sum to zero, and its
        eigenvalues are non-negative.

    Raises
    ------
    ValueError
        If `W` is not a square 2-D matrix, is not symmetric, or contains
        negative, NaN, or infinite entries.
    """
    W = _check_weights(W)
    n = W.shape[0]
    index = np.arange(n)
    degrees = csr_array((_degrees(W), (index, index)), shape=(n, n))
    return csr_array(degrees - W)


def harmonic_solution(
    W: npt.ArrayLike, labeled: npt.ArrayLike, values: npt.ArrayLike
) -> np.ndarray:
    """Extend values on labeled nodes to the whole graph harmonically.

    Solves L_UU u_U = W_UL y for the unlabeled nodes, so that every
    unlabeled value is the weighted average of its neighbors. This is
    Laplace learning, and it is the steady state of label propagation. The
    sparse system is solved directly with SciPy's `spsolve`.

    Parameters
    ----------
    W : array_like or sparse array of shape (n, n)
        Weight matrix: symmetric, with finite, non-negative entries.
    labeled : array_like of shape (m,)
        Indices of the labeled nodes, distinct, with 1 <= m < n.
    values : array_like of shape (m,)
        Value at each labeled node, real and finite.

    Returns
    -------
    ndarray of shape (n,)
        The value at every node. Labeled nodes keep their values.

    Raises
    ------
    ValueError
        If `W` is not a valid weight matrix, if `labeled` is not a 1-D
        array of distinct integer indices in range, if every node is
        labeled or none is, if `values` does not match `labeled` or is not
        real and finite, or if some connected component of the graph has no
        labeled node.
    """
    W, labeled, values, unlabeled = _check_problem(W, labeled, values)
    L = graph_laplacian(W)
    rows = L[unlabeled]
    source = -(rows[:, labeled] @ values)

    u = np.empty(W.shape[0])
    u[labeled] = values
    u[unlabeled] = spsolve(rows[:, unlabeled].tocsc(), source)
    return u


def label_propagation(
    W: npt.ArrayLike,
    labeled: npt.ArrayLike,
    values: npt.ArrayLike,
    steps: int,
) -> np.ndarray:
    """Run the label propagation iteration of Zhu, Ghahramani, and Lafferty.

    Starts from zero on the unlabeled nodes. Each step replaces every
    unlabeled value with the weighted average of its neighbors, and leaves
    the labeled values fixed. The iteration converges to the harmonic
    solution. It is forward Euler with step size 1 on `label_flow`.

    Parameters
    ----------
    W : array_like or sparse array of shape (n, n)
        Weight matrix: symmetric, with finite, non-negative entries.
    labeled : array_like of shape (m,)
        Indices of the labeled nodes, distinct, with 1 <= m < n.
    values : array_like of shape (m,)
        Value at each labeled node, real and finite.
    steps : int
        Number of steps, at least 1.

    Returns
    -------
    ndarray of shape (n,)
        The value at every node after the last step.

    Raises
    ------
    ValueError
        If the inputs fail the checks of `harmonic_solution`, or if `steps`
        is less than 1.
    TypeError
        If `steps` is not an integer.
    """
    W, labeled, values, _ = _check_problem(W, labeled, values)
    steps = operator.index(steps)
    if steps < 1:
        raise ValueError("steps must be a positive integer")

    n = W.shape[0]
    start = np.zeros(n)
    start[labeled] = values
    fixed = np.zeros(n, dtype=np.bool_)
    fixed[labeled] = True
    return _propagate_kernel(
        np.ascontiguousarray(W.data),
        np.ascontiguousarray(W.indices),
        np.ascontiguousarray(W.indptr),
        1.0 / _degrees(W),
        start,
        fixed,
        steps,
    )


def label_flow_system(
    W: npt.ArrayLike, labeled: npt.ArrayLike, values: npt.ArrayLike
) -> tuple[np.ndarray, tuple, np.ndarray]:
    """Build the label propagation ODE on the unlabeled nodes.

    The ODE is u' = -D^{-1} (L_UU u - b), where D holds the degrees of the
    unlabeled nodes in the whole graph and b = W_UL y carries the labels
    in. Its steady state is the harmonic solution.

    Parameters
    ----------
    W : array_like or sparse array of shape (n, n)
        Weight matrix: symmetric, with finite, non-negative entries.
    labeled : array_like of shape (m,)
        Indices of the labeled nodes, distinct, with 1 <= m < n.
    values : array_like of shape (m,)
        Value at each labeled node, real and finite.

    Returns
    -------
    unlabeled : ndarray of shape (n - m,)
        Indices of the unlabeled nodes, in increasing order. Entry i of the
        ODE state is the value at node unlabeled[i].
    args : tuple
        The extra arguments for `label_flow`: the data, indices, and index
        pointers of L_UU in CSR form, the inverse degrees, and b.
    jacobian : ndarray of shape (n - m, n - m)
        The constant Jacobian of the ODE, -D^{-1} L_UU, as a dense array.

    Raises
    ------
    ValueError
        If the inputs fail the checks of `harmonic_solution`.
    """
    W, labeled, values, unlabeled = _check_problem(W, labeled, values)
    rows = graph_laplacian(W)[unlabeled]
    block = csr_array(rows[:, unlabeled])
    block.sort_indices()
    source = -(rows[:, labeled] @ values)
    inverse_degrees = 1.0 / _degrees(W)[unlabeled]

    args = (
        np.ascontiguousarray(block.data),
        np.ascontiguousarray(block.indices),
        np.ascontiguousarray(block.indptr),
        inverse_degrees,
        np.ascontiguousarray(source, dtype=np.float64),
    )
    jacobian = -inverse_degrees[:, np.newaxis] * block.toarray()
    return unlabeled, args, jacobian


@njit
def label_flow(t, u, data, indices, indptr, inverse_degrees, source):
    """Return the slope of the label propagation ODE, -D^{-1} (L_UU u - b).

    Compiled with Numba, for use as the right-hand side in `solve_ode`.

    Parameters
    ----------
    t : float
        Time. Not used, because the ODE does not depend on it.
    u : ndarray of shape (d,)
        Values at the unlabeled nodes.
    data, indices, indptr : ndarray
        The matrix L_UU in CSR form.
    inverse_degrees : ndarray of shape (d,)
        One over the degree of each unlabeled node.
    source : ndarray of shape (d,)
        The vector b = W_UL y.

    Returns
    -------
    ndarray of shape (d,)
        The slope at every unlabeled node.
    """
    d = u.size
    out = np.empty(d)
    for i in range(d):
        total = 0.0
        for p in range(indptr[i], indptr[i + 1]):
            total += data[p] * u[indices[p]]
        out[i] = -inverse_degrees[i] * (total - source[i])
    return out


@njit
def _propagate_kernel(
    data, indices, indptr, inverse_degrees, start, fixed, steps
):
    """Run every step of label propagation.

    Parameters
    ----------
    data, indices, indptr : ndarray
        The weight matrix in CSR form.
    inverse_degrees : ndarray of shape (n,)
        One over the degree of each node.
    start : ndarray of shape (n,)
        Initial values, with the labels already in place.
    fixed : ndarray of shape (n,), dtype bool
        True at the labeled nodes, whose values never change.
    steps : int
        Number of steps.

    Returns
    -------
    ndarray of shape (n,)
        The values after the last step.
    """
    n = start.size
    current = start.copy()
    for _ in range(steps):
        new = np.empty(n)
        for i in range(n):
            if fixed[i]:
                new[i] = current[i]
            else:
                total = 0.0
                for p in range(indptr[i], indptr[i + 1]):
                    total += data[p] * current[indices[p]]
                new[i] = total * inverse_degrees[i]
        current = new
    return current


def _degrees(W: csr_array) -> np.ndarray:
    """Return the degree of every node, the row sums of the weight matrix.

    Parameters
    ----------
    W : scipy.sparse.csr_array of shape (n, n)
        Checked weight matrix.

    Returns
    -------
    ndarray of shape (n,)
        The degrees.
    """
    return np.asarray(W.sum(axis=1), dtype=np.float64).ravel()


def _check_weights(W: npt.ArrayLike) -> csr_array:
    """Return the weight matrix as a float64 csr_array, after checking it.

    Parameters
    ----------
    W : array_like or sparse array
        Weight matrix to check.

    Returns
    -------
    scipy.sparse.csr_array of shape (n, n)
        A new array.

    Raises
    ------
    ValueError
        If `W` is not a square 2-D matrix, is not symmetric, or contains
        negative, NaN, or infinite entries.
    """
    W = csr_array(W, dtype=np.float64)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError("W must be a square matrix")
    if not np.all(np.isfinite(W.data)):
        raise ValueError("W must be finite")
    if W.nnz > 0 and W.data.min() < 0:
        raise ValueError("W must not have negative weights")
    if W.nnz > 0 and abs(W - W.T).max() > 1e-12 * W.data.max():
        raise ValueError("W must be symmetric")
    return W


def _check_problem(
    W: npt.ArrayLike, labeled: npt.ArrayLike, values: npt.ArrayLike
) -> tuple[csr_array, np.ndarray, np.ndarray, np.ndarray]:
    """Check a weight matrix together with labeled nodes and their values.

    Parameters
    ----------
    W : array_like or sparse array
        Weight matrix to check.
    labeled : array_like
        Indices of the labeled nodes to check.
    values : array_like
        Values at the labeled nodes to check.

    Returns
    -------
    W : scipy.sparse.csr_array of shape (n, n)
        The checked weight matrix.
    labeled : ndarray of shape (m,)
        The labeled indices as integers.
    values : ndarray of shape (m,)
        The values as float64.
    unlabeled : ndarray of shape (n - m,)
        The remaining indices, in increasing order.

    Raises
    ------
    ValueError
        If `W` is not a valid weight matrix, if `labeled` is not a 1-D
        array of distinct integer indices in range, if every node is
        labeled or none is, if `values` does not match `labeled` or is not
        real and finite, or if some connected component of the graph has no
        labeled node.
    """
    W = _check_weights(W)
    n = W.shape[0]

    labeled = np.asarray(labeled)
    if labeled.ndim != 1 or not np.issubdtype(labeled.dtype, np.integer):
        raise ValueError("labeled must be a 1-D array of integer indices")
    if labeled.size == 0:
        raise ValueError("At least one node must be labeled")
    if labeled.min() < 0 or labeled.max() >= n:
        raise ValueError(f"labeled indices must be in the range 0 to {n - 1}")
    if np.unique(labeled).size != labeled.size:
        raise ValueError("labeled indices must be distinct")
    if labeled.size == n:
        raise ValueError("At least one node must be unlabeled")

    if np.iscomplexobj(values):
        raise ValueError("Complex input not allowed")
    values = np.array(values, dtype=np.float64)
    if values.shape != labeled.shape:
        raise ValueError("values must have the same shape as labeled")
    if not np.all(np.isfinite(values)):
        raise ValueError("values must be finite")

    count, component = connected_components(W, directed=False)
    if np.unique(component[labeled]).size < count:
        raise ValueError(
            "Every connected component must contain a labeled node"
        )

    unlabeled = np.setdiff1d(np.arange(n), labeled)
    return W, labeled.astype(np.int64), values, unlabeled
