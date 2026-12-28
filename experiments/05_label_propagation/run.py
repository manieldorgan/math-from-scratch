"""Run the label propagation experiment and save its raw results."""

import time
from pathlib import Path

import numpy as np
from helpers import predicted_rate, predicted_steps, sample_labels

from numerics.calc.ode import ODE_METHODS, solve_ode
from numerics.graphs import (
    harmonic_solution,
    knn_graph,
    label_flow,
    label_flow_system,
    label_propagation,
    two_moons,
)

RESULTS = Path(__file__).parent / "results"

# Experiment variables
seed = 0
n_points = 400
noise = 0.1
n_neighbors = 10

# Convergence study: labels per class, the target for the largest error
# against the harmonic solution, and the step sizes tried
labels_per_class = 5
tolerance = 1e-6
step_sizes = [0.25, 0.5, 1.0, 2.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0]
max_steps = 20000  # runs that need more are reported as not reached
unstable_steps = 50  # steps taken when a run is predicted to be unstable
newton_tolerance = 1e-12

# Accuracy study: labels per class, and random label sets per count
label_counts = [1, 2, 5, 10, 20, 50]
n_trials = 20


def main() -> None:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    points, classes = two_moons(n_points, noise, rng)
    W = knn_graph(points, n_neighbors)
    signs = 2.0 * classes - 1.0  # class 0 is -1, and class 1 is +1

    # ---------- Convergence study: setup ----------

    labeled = sample_labels(rng, classes, labels_per_class)
    values = signs[labeled]
    unlabeled, args, jacobian = label_flow_system(W, labeled, values)
    start = np.zeros(unlabeled.size)
    steady = harmonic_solution(W, labeled, values)[unlabeled]
    initial_error = np.max(np.abs(steady))

    # Eigenvalues of D^{-1} L_UU, from the symmetric matrix with the same
    # eigenvalues, D^{-1/2} L_UU D^{-1/2}. They set how long each run
    # needs to be.
    inverse_degrees = args[3]
    scale = np.sqrt(inverse_degrees)
    symmetric = scale[:, np.newaxis] * (
        -jacobian / inverse_degrees[:, np.newaxis]
    )
    symmetric = symmetric * scale[np.newaxis, :]
    mu = np.linalg.eigvalsh(symmetric)

    # ---------- Checks with known answers ----------

    # Label propagation must equal forward Euler with step size 1, and the
    # harmonic solution must be a steady state of the flow
    check_propagated = label_propagation(W, labeled, values, 50)[unlabeled]
    _, euler = solve_ode(
        label_flow, (0.0, 50.0), start, 50, method="forward_euler", args=args
    )
    check_slope = label_flow(0.0, steady, *args)

    # ---------- Convergence study: runs ----------

    # For each run, record the first step that meets the tolerance, and the
    # error at two steps in the second half of the run, from which the
    # error factor per step is measured. Saving every error history would
    # take several megabytes.
    shape = (len(ODE_METHODS), len(step_sizes))
    measured_steps = np.full(shape, np.inf)
    rate_steps = np.zeros((*shape, 2), dtype=np.int64)
    rate_errors = np.full((*shape, 2), np.nan)
    for i, method in enumerate(ODE_METHODS):
        for j, h in enumerate(step_sizes):
            rate = predicted_rate(method, h, mu)
            if rate < 1:
                needed = predicted_steps(rate, tolerance, initial_error)
                n = int(min(max_steps, 1.5 * needed + 20))
            else:
                n = unstable_steps

            _, u = solve_ode(
                label_flow,
                (0.0, n * h),
                start,
                n,
                method=method,
                args=args,
                tolerance=newton_tolerance,
                jacobian=jacobian,
            )
            errors = np.max(np.abs(u - steady), axis=1)
            reached = np.flatnonzero(errors <= tolerance)
            last = n
            if reached.size > 0:
                measured_steps[i, j] = reached[0]
                last = int(reached[0])
            first = last // 2
            rate_steps[i, j] = (first, last)
            rate_errors[i, j] = (errors[first], errors[last])
        print(f"Finished {method}")

    # ---------- Accuracy study ----------

    accuracies = np.empty((len(label_counts), n_trials))
    for i, per_class in enumerate(label_counts):
        for trial in range(n_trials):
            chosen = sample_labels(rng, classes, per_class)
            u = harmonic_solution(W, chosen, signs[chosen])
            rest = np.setdiff1d(np.arange(n_points), chosen)
            predicted = (u[rest] > 0).astype(np.int64)
            accuracies[i, trial] = np.mean(predicted == classes[rest])

    print(f"Sweep took {time.perf_counter() - t0:.3f} s")
    RESULTS.mkdir(exist_ok=True)
    np.savez(
        RESULTS / "results.npz",
        seed=seed,
        n_points=n_points,
        noise=noise,
        n_neighbors=n_neighbors,
        labels_per_class=labels_per_class,
        tolerance=tolerance,
        max_steps=max_steps,
        newton_tolerance=newton_tolerance,
        n_trials=n_trials,
        methods=np.array(ODE_METHODS),
        step_sizes=np.array(step_sizes),
        points=points,
        classes=classes,
        convergence_labeled=labeled,
        n_unlabeled=unlabeled.size,
        n_edges=W.nnz // 2,
        eigenvalues=mu,
        initial_error=initial_error,
        check_propagated=check_propagated,
        check_euler=euler[-1],
        check_slope=check_slope,
        measured_steps=measured_steps,
        rate_steps=rate_steps,
        rate_errors=rate_errors,
        label_counts=np.array(label_counts),
        accuracies=accuracies,
    )
    print(f"Saved {RESULTS / 'results.npz'}")


if __name__ == "__main__":
    main()
