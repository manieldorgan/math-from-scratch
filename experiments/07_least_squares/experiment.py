from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from numerics.linalg.least_squares import lstsq, polynomial_fit
from numerics.linalg.matrices import randconditioned

RESULTS = Path(__file__).parent / "results"

# Experiment variables
seed = 0

# Part 1: random matrices with a chosen condition number
shape = (100, 20)
conditions = 10.0 ** np.arange(0, 16)  # 1, 10, ..., 1e15
n_samples = 10

# Part 2: polynomial fits of increasing degree, which has no randomness
n_points = 100
degrees = np.arange(1, 21)

# Slopes are fitted where the median error is above the rounding level and
# below saturation
fit_low = 1e-13
fit_high = 1e-2

# Condition number at which each error is compared with its predicted scale
reference_condition = 1e4

methods = ["normal", "qr", "numpy"]
display_names = {
    "normal": "Normal equations",
    "qr": "QR (Gram-Schmidt)",
    "numpy": "NumPy (Householder QR)",
}
colors = {method: f"C{i}" for i, method in enumerate(methods)}
eps = np.finfo(np.float64).eps


def relative_error(
    method: str, A: np.ndarray, b: np.ndarray, exact: np.ndarray
) -> float:
    """Return the relative error of one method, or NaN if it fails."""
    try:
        if method == "numpy":
            Q, R = np.linalg.qr(A)
            x = np.linalg.solve(R, Q.T @ b)
        else:
            x = lstsq(A, b, method)
    except np.linalg.LinAlgError:
        return np.nan
    return np.linalg.norm(x - exact) / np.linalg.norm(exact)


def median_of_successes(values: np.ndarray) -> float:
    """Return the median of the values that are not NaN, or NaN if none."""
    kept = values[~np.isnan(values)]
    return np.median(kept) if kept.size > 0 else np.nan


def fitted_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Return the slope of log10(y) against log10(x) inside the fit window."""
    mask = (y > fit_low) & (y < fit_high)
    if mask.sum() < 2:
        return float("nan")
    return np.polyfit(np.log10(x[mask]), np.log10(y[mask]), 1)[0]


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)

    # ---------- Check with a known answer ----------

    # The best line through (0, 0), (1, 1), (2, 1) has intercept 1/6 and
    # slope 1/2, from solving the 2 x 2 normal equations by hand
    print("Best line through (0, 0), (1, 1), (2, 1), should be [1/6, 1/2]:")
    for method in ("normal", "qr"):
        line = polynomial_fit([0.0, 1.0, 2.0], [0.0, 1.0, 1.0], 1, method)
        print(f"  {display_names[method]:<18} {line}")

    # ---------- Part 1: random matrices ----------

    # Every problem has b = A x exactly, so its residual is zero
    errors = np.empty((len(methods), len(conditions), n_samples))
    for j, condition in enumerate(conditions):
        for s in range(n_samples):
            A, _ = randconditioned(shape, condition, rng)
            exact = rng.standard_normal(shape[1])
            b = A @ exact
            for i, method in enumerate(methods):
                errors[i, j, s] = relative_error(method, A, b, exact)
    median_error = np.array(
        [
            [median_of_successes(errors[i, j]) for j in range(len(conditions))]
            for i in range(len(methods))
        ]
    )
    failures = np.isnan(errors).sum(axis=2)

    print(f"\n----- Part 1: median relative error, {n_samples} matrices -----")
    print(
        f"{'condition':>10} "
        + " ".join(f"{display_names[method]:>22}" for method in methods)
        + f" {'normal failures':>16}"
    )
    for j, condition in enumerate(conditions):
        print(
            f"{condition:>10.0e} "
            + " ".join(
                f"{median_error[i, j]:>22.3e}" for i in range(len(methods))
            )
            + f" {failures[0, j]:>16}"
        )
    print(f"Failures of the other methods: {failures[1:].sum()}")

    print("\n----- Fitted slope against the condition number -----")
    predicted_slopes = {"normal": 2, "qr": 1, "numpy": 1}
    for i, method in enumerate(methods):
        print(
            f"{display_names[method]:<22} "
            f"{fitted_slope(conditions, median_error[i]):.3f} measured, "
            f"{predicted_slopes[method]} predicted"
        )

    k = int(np.argmin(np.abs(conditions - reference_condition)))
    print(
        f"\n----- Error over its predicted scale, at condition {conditions[k]:.0e} -----"
    )
    print(
        "Normal equations, error / (condition^2 * eps): "
        f"{median_error[0, k] / (conditions[k] ** 2 * eps):.3f}"
    )
    print(
        "QR, error / (condition * eps): "
        f"{median_error[1, k] / (conditions[k] * eps):.3f}"
    )

    # ---------- Part 2: polynomial fits ----------

    # Fit data that comes from a polynomial with every coefficient equal
    # to 1, so the exact answer is known at every degree
    t = np.linspace(0, 1, n_points)
    fit_conditions = np.empty(len(degrees))
    fit_errors = np.empty((len(methods), len(degrees)))
    for j, degree in enumerate(degrees):
        vandermonde = np.vander(t, degree + 1, increasing=True)
        exact = np.ones(degree + 1)
        y = vandermonde @ exact
        fit_conditions[j] = np.linalg.cond(vandermonde)
        for i, method in enumerate(methods):
            fit_errors[i, j] = relative_error(method, vandermonde, y, exact)

    print(
        f"\n----- Part 2: polynomial fits on {n_points} points in [0, 1] -----"
    )
    print(
        f"{'degree':>6} {'condition':>10} "
        + " ".join(f"{display_names[method]:>22}" for method in methods)
    )
    for j, degree in enumerate(degrees):
        cells = []
        for i in range(len(methods)):
            if np.isnan(fit_errors[i, j]):
                cells.append(f"{'failed':>22}")
            else:
                cells.append(f"{fit_errors[i, j]:>22.3e}")
        print(f"{degree:>6} {fit_conditions[j]:>10.2e} " + " ".join(cells))

    # ---------- Save results ----------

    np.savez(
        RESULTS / "results.npz",
        seed=seed,
        shape=np.array(shape),
        n_samples=n_samples,
        n_points=n_points,
        fit_low=fit_low,
        fit_high=fit_high,
        methods=np.array(methods),
        conditions=conditions,
        errors=errors,
        degrees=degrees,
        fit_conditions=fit_conditions,
        fit_errors=fit_errors,
    )

    # ---------- Plotting ----------

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")

    # Left: random matrices
    for i, method in enumerate(methods):
        axes[0].loglog(
            conditions,
            median_error[i],
            marker="o",
            markersize=4,
            color=colors[method],
            label=display_names[method],
        )
    axes[0].loglog(
        conditions,
        np.minimum(conditions**2 * eps, 1.0),
        color="black",
        linestyle="--",
        linewidth=1,
        label="Condition squared times eps",
    )
    axes[0].loglog(
        conditions,
        np.minimum(conditions * eps, 1.0),
        color="black",
        linestyle=":",
        linewidth=1,
        label="Condition times eps",
    )
    axes[0].set_xlabel("Condition number of A")
    axes[0].set_ylabel("Relative error of the solution")
    axes[0].set_title("Random matrices (median)")

    # Right: polynomial fits
    for i, method in enumerate(methods):
        axes[1].semilogy(
            degrees,
            fit_errors[i],
            marker="o",
            markersize=4,
            color=colors[method],
        )
    axes[1].semilogy(
        degrees,
        np.minimum(fit_conditions**2 * eps, 1.0),
        color="black",
        linestyle="--",
        linewidth=1,
    )
    axes[1].semilogy(
        degrees,
        np.minimum(fit_conditions * eps, 1.0),
        color="black",
        linestyle=":",
        linewidth=1,
    )
    axes[1].set_xlabel("Degree of the polynomial")
    axes[1].set_xticks(degrees[1::2])
    axes[1].set_title("Polynomial fits")

    for ax in axes:
        ax.grid(True, which="major", alpha=0.5)
    # Both panels use the same colors and line styles, so one legend serves both
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center")
    fig.suptitle("Least squares: error of the solution against conditioning")
    fig.savefig(RESULTS / "error_plot.png", dpi=200)

    plt.show()


if __name__ == "__main__":
    main()
