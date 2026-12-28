"""Helpers used only by the ODE solver experiment."""

import numpy as np
from numba import njit

from numerics.calc.ode import amplification


@njit
def path_heat(t, u):
    """Return -L u, where L is the Laplacian of the path graph."""
    n = u.size
    out = np.empty(n)
    out[0] = u[1] - u[0]
    out[n - 1] = u[n - 2] - u[n - 1]
    for i in range(1, n - 1):
        out[i] = u[i - 1] - 2.0 * u[i] + u[i + 1]
    return out


def path_laplacian(n: int) -> np.ndarray:
    """Return the Laplacian of the path graph on n nodes, as a dense array."""
    adjacency = np.zeros((n, n))
    index = np.arange(n - 1)
    adjacency[index, index + 1] = 1.0
    adjacency[index + 1, index] = 1.0
    return np.diag(adjacency.sum(axis=1)) - adjacency


def path_eigen(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the eigenvalues and orthonormal eigenvectors of the path graph.

    These are known in closed form: lambda_k = 2 - 2 cos(pi k / n), with
    eigenvector entries cos(pi k (i + 1/2) / n).
    """
    k = np.arange(n)
    eigenvalues = 2 - 2 * np.cos(np.pi * k / n)
    i = np.arange(n)[:, np.newaxis]
    vectors = np.sqrt(2 / n) * np.cos(np.pi * k[np.newaxis, :] * (i + 0.5) / n)
    vectors[:, 0] = np.sqrt(1 / n)
    return eigenvalues, vectors


def initial_state(n: int) -> np.ndarray:
    """Return the starting state: all the heat at one end of the path.

    This excites every eigenmode.
    """
    u0 = np.zeros(n)
    u0[0] = 1.0
    return u0


def measured_factors(results: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return the measured per-step factor of every eigenmode.

    The problem is linear, so one step multiplies the coefficient of each
    eigenmode by a known function of h * lambda. The factor is the
    coefficient after one step over the coefficient before it.

    Returns
    -------
    z : ndarray of shape (n_step_sizes * n_nodes,)
        Step size times eigenvalue, for every step size and mode.
    factors : ndarray of shape (n_methods, n_step_sizes * n_nodes)
        The measured factors, in the same order.
    """
    n_nodes = int(results["n_nodes"])
    eigenvalues, vectors = path_eigen(n_nodes)
    c0 = vectors.T @ initial_state(n_nodes)
    states = results["factor_states"]

    z = np.concatenate([h * eigenvalues for h in results["factor_step_sizes"]])
    factors = np.array(
        [
            np.concatenate(
                [(vectors.T @ state) / c0 for state in method_states]
            )
            for method_states in states
        ]
    )
    return z, factors


def end_errors(results: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return the measured and predicted errors at the end time.

    Returns
    -------
    errors : ndarray of shape (n_methods, n_step_counts)
        Largest entry of the difference from the exact solution.
    predicted : ndarray of shape (n_methods, n_step_counts)
        The same for the solution predicted from the per-step factors.
    """
    methods = [str(method) for method in results["methods"]]
    n_nodes = int(results["n_nodes"])
    end_time = float(results["end_time"])
    step_counts = results["step_counts"]
    eigenvalues, vectors = path_eigen(n_nodes)
    c0 = vectors.T @ initial_state(n_nodes)
    exact = vectors @ (c0 * np.exp(-eigenvalues * end_time))

    errors = np.empty((len(methods), len(step_counts)))
    predicted = np.empty_like(errors)
    for i, method in enumerate(methods):
        for k, n in enumerate(step_counts):
            h = end_time / n
            errors[i, k] = np.max(
                np.abs(results["final_states"][i, k] - exact)
            )
            model = vectors @ (
                c0 * amplification(method, h * eigenvalues) ** int(n)
            )
            predicted[i, k] = np.max(np.abs(model - exact))
    return errors, predicted
