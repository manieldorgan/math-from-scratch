from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numba import njit

from numerics.integration import ODE_METHODS, solve_ode, velocity_verlet
from numerics.roots import newton

RESULTS = Path(__file__).parent / "results"

# Experiment variables. The experiment is deterministic, so it has no seed.
n_nodes = 50  # nodes in the path graph
end_time = 100.0  # time at which errors are measured
step_counts = [2**k for k in range(4, 13)]  # 16, 32, ..., 4096 steps
newton_tolerance = 1e-13

# Step sizes for measuring the per-step factor of every eigenmode
factor_step_sizes = [0.5, 5.0, 50.0]

# Values of h * lambda_max scanned to find each method's stability limit,
# and the slack allowed for rounding when testing |factor| <= 1
limit_scan = np.arange(1500, 3501) / 1000
stability_slack = 1e-9

# Orders are fitted where the run is stable and the error is above the
# floor, which keeps rounding error out of the fit
fit_min_steps = 256
fit_floor = 1e-12

# Aside: velocity Verlet on the wave equation
verlet_steps = 2000
verlet_step_sizes = [0.25, 0.5, 1.0, 1.001]

display_names = {
    "forward_euler": "Forward Euler",
    "heun": "Heun",
    "rk4": "Runge-Kutta 4",
    "backward_euler": "Backward Euler",
    "crank_nicolson": "Crank-Nicolson",
}
orders = {
    "forward_euler": 1,
    "heun": 2,
    "rk4": 4,
    "backward_euler": 1,
    "crank_nicolson": 2,
}
colors = {method: f"C{i}" for i, method in enumerate(ODE_METHODS)}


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


def amplification(method: str, z: np.ndarray) -> np.ndarray:
    """Return the factor by which one step multiplies a mode with z = h lambda."""
    if method == "forward_euler":
        return 1 - z
    if method == "heun":
        return 1 - z + z**2 / 2
    if method == "rk4":
        return 1 - z + z**2 / 2 - z**3 / 6 + z**4 / 24
    if method == "backward_euler":
        return 1 / (1 + z)
    return (1 - z / 2) / (1 + z / 2)


def fitted_order(counts: np.ndarray, errors: np.ndarray) -> float:
    """Return the fitted order p, where the error shrinks like n**(-p)."""
    mask = (counts >= fit_min_steps) & (errors > fit_floor)
    if mask.sum() < 2:
        return float("nan")
    slope = np.polyfit(np.log10(counts[mask]), np.log10(errors[mask]), 1)[0]
    return -slope


def main() -> None:
    RESULTS.mkdir(exist_ok=True)

    eigenvalues, vectors = path_eigen(n_nodes)
    lambda_max = eigenvalues[-1]
    laplacian = path_laplacian(n_nodes)

    # Heat starts at one end of the path, which excites every eigenmode
    u0 = np.zeros(n_nodes)
    u0[0] = 1.0
    c0 = vectors.T @ u0

    # ---------- Checks with known answers ----------

    residual = np.max(np.abs(laplacian @ vectors - vectors * eigenvalues))
    stencil_gap = np.max(np.abs(path_heat(0.0, u0) + laplacian @ u0))
    print(f"Eigenpair residual (should be about 0): {residual:.2e}")
    print(f"Stencil against matrix (should be 0): {stencil_gap:.2e}")
    print(f"Largest eigenvalue: {lambda_max:.6f}")
    print(f"Smallest nonzero eigenvalue: {eigenvalues[1]:.6e}\n")

    # ---------- Per-step factors of every eigenmode ----------

    # The problem is linear, so one step multiplies the coefficient of
    # each eigenmode by a known function of h * lambda
    measured_factors = {method: [] for method in ODE_METHODS}
    factor_z = []
    print("----- Per-step factors, measured against predicted -----")
    for h in factor_step_sizes:
        factor_z.append(h * eigenvalues)
    factor_z = np.concatenate(factor_z)
    for method in ODE_METHODS:
        for h in factor_step_sizes:
            _, u = solve_ode(
                path_heat,
                (0.0, h),
                u0,
                1,
                method=method,
                tolerance=newton_tolerance,
            )
            measured_factors[method].append((vectors.T @ u[1]) / c0)
        measured_factors[method] = np.concatenate(measured_factors[method])
        predicted = amplification(method, factor_z)
        gap = np.max(
            np.abs(measured_factors[method] - predicted)
            / np.maximum(1.0, np.abs(predicted))
        )
        print(f"{display_names[method]:<15} largest relative gap: {gap:.2e}")

    # ---------- Stability limits ----------

    # Predicted limits: the value of z where |factor| reaches 1. For rk4
    # this is a root of the factor minus 1, found with the repo's Newton
    # method.
    rk4_limit, _ = newton(lambda z: amplification("rk4", z) - 1.0, 2.8)
    predicted_limits = {
        "forward_euler": 2.0,
        "heun": 2.0,
        "rk4": rk4_limit,
        "backward_euler": np.inf,
        "crank_nicolson": np.inf,
    }

    print("\n----- Stability limit in h * lambda_max -----")
    print(f"{'method':<15} {'measured':>10} {'predicted':>10}")
    for method in ODE_METHODS:
        measured_limit = np.inf
        for z in limit_scan:
            _, u = solve_ode(
                path_heat,
                (0.0, z / lambda_max),
                u0,
                1,
                method=method,
                tolerance=newton_tolerance,
            )
            factor = (vectors[:, -1] @ u[1]) / c0[-1]
            if abs(factor) > 1 + stability_slack:
                measured_limit = z - 0.001
                break
        print(
            f"{display_names[method]:<15} {measured_limit:>10.3f} "
            f"{predicted_limits[method]:>10.4f}"
        )
    print(
        f"The scan covers {limit_scan[0]} to {limit_scan[-1]} in steps of "
        "0.001; inf means no unstable value was found."
    )

    # ---------- Error at the end time ----------

    exact = vectors @ (c0 * np.exp(-eigenvalues * end_time))
    counts = np.array(step_counts)
    errors = {method: [] for method in ODE_METHODS}
    predicted_errors = {method: [] for method in ODE_METHODS}
    for method in ODE_METHODS:
        for n in step_counts:
            h = end_time / n
            _, u = solve_ode(
                path_heat,
                (0.0, end_time),
                u0,
                n,
                method=method,
                tolerance=newton_tolerance,
            )
            errors[method].append(np.max(np.abs(u[-1] - exact)))
            model = vectors @ (
                c0 * amplification(method, h * eigenvalues) ** n
            )
            predicted_errors[method].append(np.max(np.abs(model - exact)))
        errors[method] = np.array(errors[method])
        predicted_errors[method] = np.array(predicted_errors[method])

    header = f"{'steps':>6} {'h*lmax':>8} " + " ".join(
        f"{display_names[method]:>15}" for method in ODE_METHODS
    )
    print(f"\n----- Error at t = {end_time:g} (largest entry) -----")
    print(header)
    for k, n in enumerate(step_counts):
        print(
            f"{n:>6} {end_time / n * lambda_max:>8.3f} "
            + " ".join(f"{errors[method][k]:>15.3e}" for method in ODE_METHODS)
        )

    print("\n----- Measured error divided by predicted error -----")
    print(header)
    for k, n in enumerate(step_counts):
        print(
            f"{n:>6} {end_time / n * lambda_max:>8.3f} "
            + " ".join(
                f"{errors[method][k] / predicted_errors[method][k]:>15.6f}"
                for method in ODE_METHODS
            )
        )

    print("\n----- Fitted order -----")
    for method in ODE_METHODS:
        print(
            f"{display_names[method]:<15} "
            f"{fitted_order(counts, errors[method]):>7.3f} measured, "
            f"{orders[method]} predicted"
        )

    # ---------- Aside: the wave equation with velocity Verlet ----------

    # u'' = -L u has the same right-hand side as the heat equation. Start
    # with one end displaced and everything at rest.
    verlet_limit = 2 / np.sqrt(lambda_max)
    print("\n----- Aside: velocity Verlet on the wave equation -----")
    print(
        f"Predicted stability limit, 2 / sqrt(lambda_max): {verlet_limit:.5f}"
    )
    print(
        f"{'h':>6} {'energy drift':>13} {'bound':>10} {'modified drift':>15} "
        f"{'final/initial':>14}"
    )
    for h in verlet_step_sizes:
        _, x, v = velocity_verlet(
            path_heat,
            (0.0, verlet_steps * h),
            u0,
            np.zeros(n_nodes),
            verlet_steps,
        )
        # Coordinates in the eigenbasis, one column per mode
        x_modes = x @ vectors
        v_modes = v @ vectors
        kinetic = 0.5 * v_modes**2
        potential = 0.5 * eigenvalues * x_modes**2
        energy = np.sum(kinetic + potential, axis=1)
        modified = np.sum(
            kinetic + (1 - h**2 * eigenvalues / 4) * potential, axis=1
        )
        drift = np.max(np.abs(energy - energy[0])) / energy[0]
        modified_drift = np.max(np.abs(modified - modified[0])) / abs(
            modified[0]
        )
        z = h**2 * lambda_max / 4
        bound = z / (1 - z) if z < 1 else np.inf
        print(
            f"{h:>6} {drift:>13.3e} {bound:>10.3e} {modified_drift:>15.3e} "
            f"{energy[-1] / energy[0]:>14.3e}"
        )

    # ---------- Plotting ----------

    # Figure 1: error at the end time against the number of steps
    fig1, ax1 = plt.subplots(figsize=(8, 4), layout="constrained")
    for method in ODE_METHODS:
        ax1.loglog(
            counts,
            errors[method],
            marker="o",
            linestyle="none",
            color=colors[method],
            label=f"{display_names[method]}, measured",
        )
        ax1.loglog(
            counts,
            predicted_errors[method],
            linestyle="--",
            color=colors[method],
            label=f"{display_names[method]}, predicted",
        )
    ax1.set_ylim(1e-15, 1e3)
    ax1.set_xlabel("Number of steps n")
    ax1.set_ylabel(f"Largest error at t = {end_time:g}")
    ax1.grid(True, which="major", alpha=0.5)
    handles, labels = ax1.get_legend_handles_labels()
    fig1.legend(handles, labels, loc="outside right center")
    fig1.suptitle("Heat equation on a path graph: error against steps")
    fig1.savefig(RESULTS / "error_plot.png", dpi=200)

    # Figure 2: size of the per-step factor against h * lambda
    fig2, ax2 = plt.subplots(figsize=(8, 4), layout="constrained")
    z_curve = np.logspace(-3, 2.5, 400)
    nonzero = factor_z > 0
    for method in ODE_METHODS:
        ax2.loglog(
            factor_z[nonzero],
            np.abs(measured_factors[method][nonzero]),
            marker="o",
            markersize=3,
            linestyle="none",
            color=colors[method],
            label=f"{display_names[method]}, measured",
        )
        ax2.loglog(
            z_curve,
            np.abs(amplification(method, z_curve)),
            color=colors[method],
            linewidth=1,
            label=f"{display_names[method]}, predicted",
        )
    ax2.axhline(1.0, color="grey", linestyle=":", label="Stability limit")
    ax2.set_ylim(1e-3, 1e3)
    ax2.set_xlabel("Step size times eigenvalue, h * lambda")
    ax2.set_ylabel("Size of the per-step factor")
    ax2.grid(True, which="major", alpha=0.5)
    handles, labels = ax2.get_legend_handles_labels()
    fig2.legend(handles, labels, loc="outside right center")
    fig2.suptitle("Per-step factor of each eigenmode")
    fig2.savefig(RESULTS / "factor_plot.png", dpi=200)

    plt.show()


if __name__ == "__main__":
    main()
