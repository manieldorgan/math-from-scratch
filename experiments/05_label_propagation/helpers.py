"""Helpers used only by the label propagation experiment."""

import numpy as np

from numerics.calc.ode import amplification

# Evaluations of the right-hand side per step, for the explicit methods
stages = {"forward_euler": 1, "heun": 2, "rk4": 4}


def sample_labels(
    rng: np.random.Generator, classes: np.ndarray, per_class: int
) -> np.ndarray:
    """Return the indices of per_class random nodes from each class."""
    chosen = [
        rng.choice(np.flatnonzero(classes == c), size=per_class, replace=False)
        for c in (0, 1)
    ]
    return np.concatenate(chosen)


def predicted_rate(method: str, h: float, mu: np.ndarray) -> float:
    """Return the predicted error factor per step.

    The slowest-decaying mode sets the rate: the largest per-step factor,
    in absolute value, over the eigenvalues mu of D^{-1} L_UU.
    """
    return float(np.max(np.abs(amplification(method, h * mu))))


def predicted_steps(
    rate: float, tolerance: float, initial_error: float
) -> float:
    """Return the predicted number of steps to reach the tolerance.

    Infinite if the rate is 1 or more, which means the run is unstable.
    """
    if rate >= 1:
        return np.inf
    return float(np.ceil(np.log(tolerance / initial_error) / np.log(rate)))
