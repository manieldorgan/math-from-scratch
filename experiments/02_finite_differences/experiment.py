from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from numerics.differentiation import derivative, gradient, second_derivative

RESULTS = Path(__file__).parent / "results"

# Experiment variables
seed = 0
sizes = [2**k for k in range(11)]  # n = 1, 2, 4, ..., 1024
steps = np.logspace(-10, -1, 55)  # six step sizes per factor of 10
methods = ["forward", "central"]

# Each size uses enough random points to pool at least min_components
# gradient components, and at least min_points points.
min_points = 5
min_components = 320

# Sizes shown in the step-size figure, and the size and step-size windows
# used to measure the truncation slopes
plot_sizes = [1, 32, 1024]
slope_size = 32
trunc_windows = {"forward": (1e-5, 1e-2), "central": (1e-3, 1e-1)}

# Number of points used for the second-derivative aside
aside_points = 320

# Display name for each method, used for plot labels
display_names = {"forward": "Forward", "central": "Central"}

# Model: the relative truncation error is coeff * h**order
orders = {"forward": 1, "central": 2}
trunc_coeffs = {"forward": 1 / 2, "central": 1 / 6}

eps = np.finfo(np.float64).eps


def sum_exp(x: np.ndarray) -> float:
    """Return the test function f(x) = sum of exp(x[i])."""
    return np.sum(np.exp(x))


def sum_squares(x: np.ndarray) -> float:
    """Return f(x) = sum of x[i]**2, used for the known-answer check."""
    return np.sum(x**2)


def n_points(n: int) -> int:
    """Return the number of random points used for dimension n."""
    return max(min_points, -(-min_components // n))


def pooled_errors(points: list[np.ndarray], method: str) -> np.ndarray:
    """Return the pooled relative gradient error at every step size.

    The relative error at one point is the 2-norm of the error divided by
    the 2-norm of the exact gradient. Pooling takes the root mean square
    over the points.
    """
    squared = np.zeros(len(steps))
    for x in points:
        exact = np.exp(x)
        exact_norm = np.linalg.norm(exact)
        for k, h in enumerate(steps):
            error = gradient(sum_exp, x, h=h, method=method) - exact
            squared[k] += (np.linalg.norm(error) / exact_norm) ** 2
    return np.sqrt(squared / len(points))


def rounding_level(points: list[np.ndarray]) -> float:
    """Return rho, where the model's relative rounding error is rho / h.

    Assumes a rounding error of eps * |f(x)| in every gradient component's
    difference of function values.
    """
    squared = [
        len(x) * (eps * sum_exp(x) / np.linalg.norm(np.exp(x))) ** 2
        for x in points
    ]
    return float(np.sqrt(np.mean(squared)))


def model_errors(rho: float, method: str) -> np.ndarray:
    """Return the model's relative error at every step size."""
    truncation = trunc_coeffs[method] * steps ** orders[method]
    return np.sqrt(truncation**2 + (rho / steps) ** 2)


def model_best(rho: float, method: str) -> tuple[float, float]:
    """Return the step size that minimizes the model, and its error."""
    p, c = orders[method], trunc_coeffs[method]
    best_step = (rho**2 / (p * c**2)) ** (1 / (2 * p + 2))
    best_error = c * best_step**p * np.sqrt(1 + p)
    return best_step, best_error


def fit_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Return the least-squares slope of log10(y) against log10(x)."""
    return np.polyfit(np.log10(x), np.log10(y), 1)[0]


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)

    # ---------- Check with a known answer ----------

    # At integer points with h = 1, every value is exact in float64. The
    # central difference is exact for a quadratic, and the forward
    # difference is off by exactly h * f''/2 = 1 in every component.
    x = np.arange(1.0, 9.0)
    central_error = gradient(sum_squares, x, h=1.0, method="central") - 2 * x
    forward_error = gradient(sum_squares, x, h=1.0, method="forward") - 2 * x
    print(
        "Central error on a quadratic (should be 0): "
        f"{np.max(np.abs(central_error))}"
    )
    print(
        "Forward error on a quadratic (should be 1): "
        f"min {forward_error.min()}, max {forward_error.max()}\n"
    )

    # ---------- Measurements ----------

    errors = {method: {} for method in methods}
    rho = {}
    for n in sizes:
        points = [rng.uniform(0, 1, size=n) for _ in range(n_points(n))]
        rho[n] = rounding_level(points)
        for method in methods:
            errors[method][n] = pooled_errors(points, method)
        print(f"Finished n = {n} ({len(points)} points)")

    best_steps, best_errors, model_steps, model_floors = {}, {}, {}, {}
    for method in methods:
        best_steps[method] = np.array(
            [steps[np.argmin(errors[method][n])] for n in sizes]
        )
        best_errors[method] = np.array(
            [errors[method][n].min() for n in sizes]
        )
        model = [model_best(rho[n], method) for n in sizes]
        model_steps[method] = np.array([m[0] for m in model])
        model_floors[method] = np.array([m[1] for m in model])

    # ---------- Important Numbers for Evaluation ----------

    for method in methods:
        p = orders[method]
        print(f"\n----- {display_names[method]} difference -----")
        print(
            f"{'n':>5} {'points':>6} {'best h':>10} {'model h':>10} "
            f"{'best error':>11} {'model error':>11} {'ratio':>6}"
        )
        for k, n in enumerate(sizes):
            ratio = best_errors[method][k] / model_floors[method][k]
            print(
                f"{n:>5} {n_points(n):>6} {best_steps[method][k]:>10.2e} "
                f"{model_steps[method][k]:>10.2e} "
                f"{best_errors[method][k]:>11.2e} "
                f"{model_floors[method][k]:>11.2e} {ratio:>6.2f}"
            )

        print(
            "Slope of best h against n: "
            f"{fit_slope(sizes, best_steps[method]):.3f} measured, "
            f"{1 / (p + 1):.3f} predicted"
        )
        print(
            "Slope of best error against n: "
            f"{fit_slope(sizes, best_errors[method]):.3f} measured, "
            f"{p / (p + 1):.3f} predicted"
        )

        low, high = trunc_windows[method]
        window = (steps >= low) & (steps <= high)
        trunc_slope = fit_slope(
            steps[window], errors[method][slope_size][window]
        )
        print(
            f"Slope of error against h for n = {slope_size}, "
            f"h in [{low:g}, {high:g}]: {trunc_slope:.3f} measured, "
            f"{p} predicted"
        )

    # ---------- Plotting ----------

    # Figure 1: error against step size for a few dimensions
    fig1, axes1 = plt.subplots(
        1, 2, figsize=(11, 4), sharey=True, layout="constrained"
    )
    for ax, method in zip(axes1, methods):
        for n in plot_sizes:
            (line,) = ax.loglog(steps, errors[method][n], label=f"n = {n}")
            ax.loglog(
                steps,
                model_errors(rho[n], method),
                color=line.get_color(),
                linestyle="--",
                linewidth=1,
            )
        ax.plot([], [], color="black", linestyle="--", label="Model")
        ax.set_xlabel("Step size h")
        ax.set_title(f"{display_names[method]} difference")
        ax.grid(True, which="major", alpha=0.5)
    axes1[0].set_ylabel("Relative error of the gradient")

    # Both panels have the same entries, so one legend serves both
    handles, labels = axes1[0].get_legend_handles_labels()
    fig1.legend(handles, labels, loc="outside right center")
    fig1.suptitle("Gradient error against step size")
    fig1.savefig(RESULTS / "step_plot.png", dpi=200)

    # Figure 2: best step size and smallest error against dimension
    fig2, axes2 = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    panels = [
        (best_steps, model_steps, "Best step size h"),
        (best_errors, model_floors, "Smallest relative error"),
    ]
    for ax, (measured, model, ylabel) in zip(axes2, panels):
        for method in methods:
            (line,) = ax.loglog(
                sizes,
                measured[method],
                marker="o",
                linestyle="none",
                label=f"{display_names[method]}, measured",
            )
            ax.loglog(
                sizes,
                model[method],
                color=line.get_color(),
                linestyle="--",
                label=f"{display_names[method]}, model",
            )
        ax.set_xlabel("Dimension n")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="major", alpha=0.5)

    handles, labels = axes2[0].get_legend_handles_labels()
    fig2.legend(handles, labels, loc="outside right center")
    fig2.suptitle(
        "Best step size and smallest gradient error against dimension"
    )
    fig2.savefig(RESULTS / "dimension_plot.png", dpi=200)

    # ---------- Aside: second derivatives ----------

    # Same sweep in one variable, for the first and second derivative of
    # exp, both with central differences
    first_squared = np.zeros(len(steps))
    second_squared = np.zeros(len(steps))
    for x in rng.uniform(0, 1, size=aside_points):
        exact = np.exp(x)
        for k, h in enumerate(steps):
            first = derivative(np.exp, x, h=h, method="central")
            second = second_derivative(np.exp, x, h=h)
            first_squared[k] += ((first - exact) / exact) ** 2
            second_squared[k] += ((second - exact) / exact) ** 2
    first_errors = np.sqrt(first_squared / aside_points)
    second_errors = np.sqrt(second_squared / aside_points)

    # Rough model: truncation h**2 / 12, rounding 4 * eps / h**2
    second_model_step = (48 * eps) ** (1 / 4)
    second_model_error = second_model_step**2 / 6

    print("\n----- Aside: second derivative in one variable -----")
    print(
        "First derivative (central): smallest error "
        f"{first_errors.min():.2e} at h = {steps[np.argmin(first_errors)]:.2e}"
    )
    print(
        "Second derivative: smallest error "
        f"{second_errors.min():.2e} at h = "
        f"{steps[np.argmin(second_errors)]:.2e}"
    )
    print(
        "Second derivative, rough model: smallest error "
        f"{second_model_error:.2e} at h = {second_model_step:.2e}"
    )

    plt.show()


if __name__ == "__main__":
    main()
