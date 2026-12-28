"""Helpers used only by the finite difference experiment."""

import numpy as np

eps = np.finfo(np.float64).eps

# Model: the relative truncation error is coeff * h**order
orders = {"forward": 1, "central": 2}
trunc_coeffs = {"forward": 1 / 2, "central": 1 / 6}
denominators = {"forward": 1, "central": 2}


def sum_exp(x: np.ndarray) -> np.ndarray:
    """Return the test function f(x) = sum of exp(x[i]), for each row."""
    return np.sum(np.exp(x), axis=-1)


def sum_squares(x: np.ndarray) -> np.ndarray:
    """Return f(x) = sum of x[i]**2 for each row, for the known-answer check."""
    return np.sum(x**2, axis=-1)


def pooled(relative_errors: np.ndarray) -> np.ndarray:
    """Return the root mean square over points, for every step size.

    Parameters
    ----------
    relative_errors : ndarray of shape (n_points, n_steps)
        Relative error at each point and step size.

    Returns
    -------
    ndarray of shape (n_steps,)
        The pooled relative error.
    """
    return np.sqrt(np.mean(relative_errors**2, axis=0))


def rounding_level(points: np.ndarray) -> float:
    """Return rho, where the model's relative rounding error is rho / h.

    Assumes a rounding error of eps * |f(x)| in every gradient component's
    difference of function values.

    Parameters
    ----------
    points : ndarray of shape (n_points, n)
        The sample points, one per row.
    """
    n = points.shape[1]
    gradient_norms = np.linalg.norm(np.exp(points), axis=1)
    squared = n * (eps * sum_exp(points) / gradient_norms) ** 2
    return float(np.sqrt(np.mean(squared)))


def model_errors(rho: float, method: str, steps: np.ndarray) -> np.ndarray:
    """Return the model's relative error at every step size."""
    rho = rho / denominators[method]
    truncation = trunc_coeffs[method] * steps ** orders[method]
    return np.sqrt(truncation**2 + (rho / steps) ** 2)


def model_best(rho: float, method: str) -> tuple[float, float]:
    rho = rho / denominators[method]
    """Return the step size that minimizes the model, and its error."""
    p, c = orders[method], trunc_coeffs[method]
    best_step = (rho**2 / (p * c**2)) ** (1 / (2 * p + 2))
    best_error = c * best_step**p * np.sqrt(1 + p)
    return best_step, best_error


def summarize(results: dict) -> dict:
    """Pool the saved errors and find the best step size for every case.

    Parameters
    ----------
    results : dict
        The arrays saved by run.py.

    Returns
    -------
    dict
        "pooled", of shape (n_methods, n_sizes, n_steps): pooled relative
        errors. "rho", of shape (n_sizes,): the model's rounding levels.
        "best_steps", "best_errors", "model_steps", and "model_floors", each
        of shape (n_methods, n_sizes): the measured and model minima.
    """
    methods = [str(method) for method in results["methods"]]
    sizes = results["sizes"]
    steps = results["steps"]
    shape = (len(methods), len(sizes))

    summary = {
        "pooled": np.empty((*shape, len(steps))),
        "rho": np.empty(len(sizes)),
        "best_steps": np.empty(shape),
        "best_errors": np.empty(shape),
        "model_steps": np.empty(shape),
        "model_floors": np.empty(shape),
    }
    for j, n in enumerate(sizes):
        summary["rho"][j] = rounding_level(results[f"points_{n}"])
        for i, method in enumerate(methods):
            errors = pooled(results[f"relative_errors_{n}"][i])
            best = int(np.argmin(errors))
            summary["pooled"][i, j] = errors
            summary["best_steps"][i, j] = steps[best]
            summary["best_errors"][i, j] = errors[best]
            (
                summary["model_steps"][i, j],
                summary["model_floors"][i, j],
            ) = model_best(summary["rho"][j], method)
    return summary
