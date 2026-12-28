from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from numerics.graphs import (
    harmonic_solution,
    knn_graph,
    label_flow,
    label_flow_system,
    label_propagation,
    two_moons,
)
from numerics.integration import ODE_METHODS, solve_ode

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

display_names = {
    "forward_euler": "Forward Euler",
    "heun": "Heun",
    "rk4": "Runge-Kutta 4",
    "backward_euler": "Backward Euler",
    "crank_nicolson": "Crank-Nicolson",
}
# Evaluations of the right-hand side per step, for the explicit methods
stages = {"forward_euler": 1, "heun": 2, "rk4": 4}
colors = {method: f"C{i}" for i, method in enumerate(ODE_METHODS)}


def amplification(method: str, z: np.ndarray) -> np.ndarray:
    """Return the factor by which one step multiplies a mode with z = h mu."""
    if method == "forward_euler":
        return 1 - z
    if method == "heun":
        return 1 - z + z**2 / 2
    if method == "rk4":
        return 1 - z + z**2 / 2 - z**3 / 6 + z**4 / 24
    if method == "backward_euler":
        return 1 / (1 + z)
    return (1 - z / 2) / (1 + z / 2)


def sample_labels(
    rng: np.random.Generator, classes: np.ndarray, per_class: int
) -> np.ndarray:
    """Return the indices of per_class random nodes from each class."""
    chosen = [
        rng.choice(np.flatnonzero(classes == c), size=per_class, replace=False)
        for c in (0, 1)
    ]
    return np.concatenate(chosen)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)

    points, classes = two_moons(n_points, noise, rng)
    W = knn_graph(points, n_neighbors)
    signs = 2.0 * classes - 1.0  # class 0 is -1, and class 1 is +1

    # ---------- Convergence study: setup ----------

    labeled = sample_labels(rng, classes, labels_per_class)
    values = signs[labeled]
    unlabeled, args, jacobian = label_flow_system(W, labeled, values)
    d = unlabeled.size
    start = np.zeros(d)
    steady = harmonic_solution(W, labeled, values)[unlabeled]
    initial_error = np.max(np.abs(steady))

    # Eigenvalues of D^{-1} L_UU, from the symmetric matrix with the same
    # eigenvalues, D^{-1/2} L_UU D^{-1/2}
    inverse_degrees = args[3]
    scale = np.sqrt(inverse_degrees)
    symmetric = scale[:, np.newaxis] * (
        -jacobian / inverse_degrees[:, np.newaxis]
    )
    symmetric = symmetric * scale[np.newaxis, :]
    mu = np.linalg.eigvalsh(symmetric)

    print(f"Nodes: {n_points}, unlabeled: {d}, edges: {W.nnz // 2}")
    print(f"Smallest eigenvalue of D^-1 L_UU: {mu[0]:.6e}")
    print(f"Largest eigenvalue of D^-1 L_UU: {mu[-1]:.6f}")

    # ---------- Checks with known answers ----------

    # Label propagation must equal forward Euler with step size 1
    propagated = label_propagation(W, labeled, values, 50)[unlabeled]
    _, euler = solve_ode(
        label_flow, (0.0, 50.0), start, 50, method="forward_euler", args=args
    )
    print(
        "\nLabel propagation against forward Euler with h = 1, after 50 "
        f"steps (should be about 0): {np.max(np.abs(propagated - euler[-1])):.2e}"
    )
    # The harmonic solution must be a steady state of the flow
    print(
        "Largest slope at the harmonic solution (should be about 0): "
        f"{np.max(np.abs(label_flow(0.0, steady, *args))):.2e}\n"
    )

    # ---------- Convergence study: measurements ----------

    shape = (len(ODE_METHODS), len(step_sizes))
    predicted_rates = np.empty(shape)
    measured_rates = np.full(shape, np.nan)
    predicted_steps = np.full(shape, np.inf)
    measured_steps = np.full(shape, np.inf)

    for i, method in enumerate(ODE_METHODS):
        print(f"----- {display_names[method]} -----")
        print(
            f"{'h':>7} {'rate':>10} {'predicted':>10} {'steps':>8} "
            f"{'predicted':>10}"
        )
        for j, h in enumerate(step_sizes):
            # The slowest-decaying mode sets the rate
            rate = np.max(np.abs(amplification(method, h * mu)))
            predicted_rates[i, j] = rate
            if rate < 1:
                predicted_steps[i, j] = np.ceil(
                    np.log(tolerance / initial_error) / np.log(rate)
                )
                n = int(min(max_steps, 1.5 * predicted_steps[i, j] + 20))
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
            # Average factor per step over the second half of the run
            first = last // 2
            if rate < 1 and last - first >= 2 and errors[first] > 0:
                measured_rates[i, j] = (errors[last] / errors[first]) ** (
                    1 / (last - first)
                )

            if np.isfinite(measured_steps[i, j]):
                steps_text = f"{int(measured_steps[i, j]):>8}"
            elif rate < 1:
                steps_text = f"{'> ' + str(max_steps):>8}"
            else:
                steps_text = f"{'unstable':>8}"
            if np.isfinite(predicted_steps[i, j]):
                predicted_text = f"{int(predicted_steps[i, j]):>10}"
            else:
                predicted_text = f"{'unstable':>10}"
            print(
                f"{h:>7g} {measured_rates[i, j]:>10.6f} {rate:>10.6f} "
                f"{steps_text} {predicted_text}"
            )
        print()

    # Step sizes that theory says are best
    print(
        "Predicted best step size, forward Euler, 2 / (mu_min + mu_max): "
        f"{2 / (mu[0] + mu[-1]):.4f}"
    )
    print(
        "Predicted best step size, Crank-Nicolson, 2 / sqrt(mu_min mu_max): "
        f"{2 / np.sqrt(mu[0] * mu[-1]):.2f}"
    )

    print(
        "\n----- Fewest steps to the tolerance, over the step sizes tried -----"
    )
    for i, method in enumerate(ODE_METHODS):
        if not np.any(np.isfinite(measured_steps[i])):
            print(f"{display_names[method]:<15} not reached")
            continue
        j = int(np.argmin(measured_steps[i]))
        line = (
            f"{display_names[method]:<15} {int(measured_steps[i, j]):>6} steps "
            f"at h = {step_sizes[j]:g}"
        )
        if method in stages:
            evaluations = int(measured_steps[i, j]) * stages[method]
            line += f", {evaluations} evaluations of the right-hand side"
        print(line)

    # ---------- Accuracy study ----------

    accuracies = np.empty((len(label_counts), n_trials))
    for i, per_class in enumerate(label_counts):
        for trial in range(n_trials):
            chosen = sample_labels(rng, classes, per_class)
            u = harmonic_solution(W, chosen, signs[chosen])
            rest = np.setdiff1d(np.arange(n_points), chosen)
            predicted = (u[rest] > 0).astype(np.int64)
            accuracies[i, trial] = np.mean(predicted == classes[rest])
    accuracy_mean = accuracies.mean(axis=1)
    accuracy_error = accuracies.std(axis=1, ddof=1) / np.sqrt(n_trials)

    print(
        f"\n----- Accuracy of the harmonic solution, {n_trials} trials -----"
    )
    print(
        f"{'labels per class':>16} {'mean':>8} {'std. error':>11} {'min':>8}"
    )
    for i, per_class in enumerate(label_counts):
        print(
            f"{per_class:>16} {accuracy_mean[i]:>8.4f} "
            f"{accuracy_error[i]:>11.4f} {accuracies[i].min():>8.4f}"
        )

    # ---------- Save results ----------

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
        eigenvalues=mu,
        predicted_rates=predicted_rates,
        measured_rates=measured_rates,
        predicted_steps=predicted_steps,
        measured_steps=measured_steps,
        label_counts=np.array(label_counts),
        accuracies=accuracies,
        points=points,
        classes=classes,
        convergence_labeled=labeled,
    )

    # ---------- Plotting ----------

    # Figure 1: steps to the tolerance against step size. Unstable runs and
    # runs that did not reach the tolerance are not drawn.
    h_array = np.array(step_sizes)
    fig1, ax1 = plt.subplots(figsize=(8, 4), layout="constrained")
    for i, method in enumerate(ODE_METHODS):
        measured = np.where(
            np.isfinite(measured_steps[i]), measured_steps[i], np.nan
        )
        predicted = np.where(
            np.isfinite(predicted_steps[i]), predicted_steps[i], np.nan
        )
        ax1.loglog(
            h_array,
            measured,
            marker="o",
            linestyle="none",
            color=colors[method],
            label=f"{display_names[method]}, measured",
        )
        ax1.loglog(
            h_array,
            predicted,
            linestyle="--",
            color=colors[method],
            label=f"{display_names[method]}, predicted",
        )
    ax1.axhline(max_steps, color="grey", linestyle=":", label="Step limit")
    ax1.set_xlabel("Step size h")
    ax1.set_ylabel(f"Steps to reach an error of {tolerance:g}")
    ax1.grid(True, which="major", alpha=0.5)
    handles, labels = ax1.get_legend_handles_labels()
    fig1.legend(handles, labels, loc="outside right center")
    fig1.suptitle(
        "Label propagation as time stepping: steps to the steady state"
    )
    fig1.savefig(RESULTS / "steps_plot.png", dpi=200)

    # Figure 2: accuracy against the number of labels
    fig2, ax2 = plt.subplots(figsize=(6, 4), layout="constrained")
    ax2.errorbar(
        label_counts, accuracy_mean, yerr=accuracy_error, marker="o", capsize=3
    )
    ax2.set_xscale("log")
    ax2.set_xticks(label_counts)
    ax2.set_xticklabels([str(count) for count in label_counts])
    ax2.set_xlabel("Labels per class")
    ax2.set_ylabel("Accuracy on unlabeled nodes")
    ax2.grid(True, which="major", alpha=0.5)
    fig2.suptitle("Accuracy of the harmonic solution on two moons")
    fig2.savefig(RESULTS / "accuracy_plot.png", dpi=200)

    plt.show()


if __name__ == "__main__":
    main()
