"""Run the ODE solver experiment and save its raw results."""

import time
from pathlib import Path

import numpy as np
from helpers import initial_state, path_eigen, path_heat

from numerics.calc.ode import ODE_METHODS, solve_ode, velocity_verlet

RESULTS = Path(__file__).parent / "results"

# Experiment variables. The experiment is deterministic, so it has no seed.
n_nodes = 50  # nodes in the path graph
end_time = 100.0  # time at which errors are measured
step_counts = [2**k for k in range(4, 13)]  # 16, 32, ..., 4096 steps
newton_tolerance = 1e-13

# Step sizes for measuring the per-step factor of every eigenmode
factor_step_sizes = [0.5, 5.0, 50.0]

# Values of h * lambda_max scanned to find each method's stability limit
limit_scan = np.arange(1500, 3501) / 1000

# Aside: velocity Verlet on the wave equation
verlet_steps = 2000
verlet_step_sizes = [0.25, 0.5, 1.0, 1.001]


def one_step(method: str, u0: np.ndarray, h: float) -> np.ndarray:
    """Return the state after one step of size h."""
    _, u = solve_ode(
        path_heat, (0.0, h), u0, 1, method=method, tolerance=newton_tolerance
    )
    return u[1]


def main() -> None:
    t0 = time.perf_counter()
    u0 = initial_state(n_nodes)
    eigenvalues, vectors = path_eigen(n_nodes)
    lambda_max = eigenvalues[-1]
    n_methods = len(ODE_METHODS)

    # ---------- One step at several step sizes, for the factors ----------

    factor_states = np.empty((n_methods, len(factor_step_sizes), n_nodes))
    for i, method in enumerate(ODE_METHODS):
        for k, h in enumerate(factor_step_sizes):
            factor_states[i, k] = one_step(method, u0, h)

    # ---------- Stability scan ----------

    # The factor of the fastest mode after one step, for each scanned value
    # of h * lambda_max
    fastest = vectors[:, -1]
    scan_factors = np.empty((n_methods, len(limit_scan)))
    for i, method in enumerate(ODE_METHODS):
        for k, z in enumerate(limit_scan):
            state = one_step(method, u0, z / lambda_max)
            scan_factors[i, k] = (fastest @ state) / (fastest @ u0)

    # ---------- State at the end time ----------

    final_states = np.empty((n_methods, len(step_counts), n_nodes))
    for i, method in enumerate(ODE_METHODS):
        for k, n in enumerate(step_counts):
            _, u = solve_ode(
                path_heat,
                (0.0, end_time),
                u0,
                n,
                method=method,
                tolerance=newton_tolerance,
            )
            final_states[i, k] = u[-1]

    # ---------- Aside: the wave equation with velocity Verlet ----------

    # u'' = -L u has the same right-hand side as the heat equation. Start
    # with one end displaced and everything at rest. The energy and the
    # modified energy of Lemma 3 are recorded at every step; saving the
    # full histories would take several megabytes.
    verlet_energy = np.empty((len(verlet_step_sizes), verlet_steps + 1))
    verlet_modified = np.empty_like(verlet_energy)
    for k, h in enumerate(verlet_step_sizes):
        _, x, v = velocity_verlet(
            path_heat,
            (0.0, verlet_steps * h),
            u0,
            np.zeros(n_nodes),
            verlet_steps,
        )
        # Coordinates in the eigenbasis, one column per mode
        kinetic = 0.5 * (v @ vectors) ** 2
        potential = 0.5 * eigenvalues * (x @ vectors) ** 2
        verlet_energy[k] = np.sum(kinetic + potential, axis=1)
        verlet_modified[k] = np.sum(
            kinetic + (1 - h**2 * eigenvalues / 4) * potential, axis=1
        )

    print(f"Sweep took {time.perf_counter() - t0:.3f} s")
    RESULTS.mkdir(exist_ok=True)
    np.savez(
        RESULTS / "results.npz",
        methods=np.array(ODE_METHODS),
        n_nodes=n_nodes,
        end_time=end_time,
        step_counts=np.array(step_counts),
        newton_tolerance=newton_tolerance,
        factor_step_sizes=np.array(factor_step_sizes),
        factor_states=factor_states,
        limit_scan=limit_scan,
        scan_factors=scan_factors,
        final_states=final_states,
        verlet_step_sizes=np.array(verlet_step_sizes),
        verlet_energy=verlet_energy,
        verlet_modified=verlet_modified,
    )
    print(f"Saved {RESULTS / 'results.npz'}")


if __name__ == "__main__":
    main()
