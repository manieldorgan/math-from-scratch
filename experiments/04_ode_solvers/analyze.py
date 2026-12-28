"""Compute the statistics of the ODE solver experiment from its saved results."""

from pathlib import Path

import numpy as np
from helpers import (
    end_errors,
    initial_state,
    measured_factors,
    path_eigen,
    path_heat,
    path_laplacian,
)

from numerics.calc.ode import amplification
from numerics.roots import newton
from numerics.tools.plot import method_label
from numerics.tools.reporting import Report, load_results
from numerics.tools.stats import fitted_slope

RESULTS = Path(__file__).parent / "results"

# Slack allowed for rounding when testing |factor| <= 1
stability_slack = 1e-9

# Orders are fitted where the run is stable and the error is above the
# floor, which keeps rounding error out of the fit
fit_min_steps = 256
fit_floor = 1e-12

orders = {
    "forward_euler": 1,
    "heun": 2,
    "rk4": 4,
    "backward_euler": 1,
    "crank_nicolson": 2,
}


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    methods = [str(method) for method in results["methods"]]
    n_nodes = int(results["n_nodes"])
    end_time = float(results["end_time"])
    step_counts = results["step_counts"]
    eigenvalues, vectors = path_eigen(n_nodes)
    lambda_max = eigenvalues[-1]

    with Report(RESULTS / "analysis.txt") as report:
        # ---------- Checks with known answers ----------

        laplacian = path_laplacian(n_nodes)
        u0 = initial_state(n_nodes)
        residual = np.max(np.abs(laplacian @ vectors - vectors * eigenvalues))
        stencil_gap = np.max(np.abs(path_heat(0.0, u0) + laplacian @ u0))
        report(f"Eigenpair residual (should be about 0): {residual:.2e}")
        report(f"Stencil against matrix (should be 0): {stencil_gap:.2e}")
        report(f"Largest eigenvalue: {lambda_max:.6f}")
        report(f"Smallest nonzero eigenvalue: {eigenvalues[1]:.6e}")

        # ---------- Per-step factors of every eigenmode ----------

        z, factors = measured_factors(results)
        report("\n----- Per-step factors, measured against predicted -----")
        for i, method in enumerate(methods):
            predicted = amplification(method, z)
            gap = np.max(
                np.abs(factors[i] - predicted)
                / np.maximum(1.0, np.abs(predicted))
            )
            report(
                f"{method_label(method):<15} largest relative gap: {gap:.2e}"
            )

        # ---------- Stability limits ----------

        # Predicted limits: the value of z where |factor| reaches 1. For
        # rk4 this is a root of the factor minus 1, found with the repo's
        # Newton method.
        rk4_limit, _ = newton(lambda z: amplification("rk4", z) - 1.0, 2.8)
        predicted_limits = {
            "forward_euler": 2.0,
            "heun": 2.0,
            "rk4": rk4_limit,
            "backward_euler": np.inf,
            "crank_nicolson": np.inf,
        }
        scan = results["limit_scan"]
        scan_step = scan[1] - scan[0]

        report("\n----- Stability limit in h * lambda_max -----")
        report(f"{'method':<15} {'measured':>10} {'predicted':>10}")
        for i, method in enumerate(methods):
            unstable = np.abs(results["scan_factors"][i]) > 1 + stability_slack
            measured_limit = np.inf
            if unstable.any():
                measured_limit = scan[np.argmax(unstable)] - scan_step
            report(
                f"{method_label(method):<15} {measured_limit:>10.3f} "
                f"{predicted_limits[method]:>10.4f}"
            )
        report(
            f"The scan covers {scan[0]} to {scan[-1]} in steps of "
            f"{scan_step:g}; inf means no unstable value was found."
        )

        # ---------- Error at the end time ----------

        errors, predicted_errors = end_errors(results)
        header = f"{'steps':>6} {'h*lmax':>8} " + " ".join(
            f"{method_label(method):>15}" for method in methods
        )
        report(f"\n----- Error at t = {end_time:g} (largest entry) -----")
        report(header)
        for k, n in enumerate(step_counts):
            report(
                f"{n:>6} {end_time / n * lambda_max:>8.3f} "
                + " ".join(
                    f"{errors[i, k]:>15.3e}" for i in range(len(methods))
                )
            )

        report("\n----- Measured error divided by predicted error -----")
        report(header)
        for k, n in enumerate(step_counts):
            report(
                f"{n:>6} {end_time / n * lambda_max:>8.3f} "
                + " ".join(
                    f"{errors[i, k] / predicted_errors[i, k]:>15.6f}"
                    for i in range(len(methods))
                )
            )

        report("\n----- Fitted order -----")
        for i, method in enumerate(methods):
            mask = (step_counts >= fit_min_steps) & (errors[i] > fit_floor)
            order = -fitted_slope(step_counts, errors[i], mask)
            report(
                f"{method_label(method):<15} {order:>7.3f} measured, "
                f"{orders[method]} predicted"
            )

        # ---------- Aside: the wave equation with velocity Verlet ----------

        verlet_limit = 2 / np.sqrt(lambda_max)
        report("\n----- Aside: velocity Verlet on the wave equation -----")
        report(
            f"Predicted stability limit, 2 / sqrt(lambda_max): {verlet_limit:.5f}"
        )
        report(
            f"{'h':>6} {'energy drift':>13} {'bound':>10} "
            f"{'modified drift':>15} {'final/initial':>14}"
        )
        for k, h in enumerate(results["verlet_step_sizes"]):
            energy = results["verlet_energy"][k]
            modified = results["verlet_modified"][k]
            drift = np.max(np.abs(energy - energy[0])) / energy[0]
            modified_drift = np.max(np.abs(modified - modified[0])) / abs(
                modified[0]
            )
            z = h**2 * lambda_max / 4
            bound = z / (1 - z) if z < 1 else np.inf
            report(
                f"{h:>6} {drift:>13.3e} {bound:>10.3e} {modified_drift:>15.3e} "
                f"{energy[-1] / energy[0]:>14.3e}"
            )


if __name__ == "__main__":
    main()
