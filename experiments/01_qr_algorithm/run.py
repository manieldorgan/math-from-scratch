"""Run the QR algorithm experiment and save its raw results."""

import time
from pathlib import Path

import numpy as np

from numerics.linalg.eigenstuff import QR_VERSIONS, qr_eigvals
from numerics.linalg.matrices import randiagonalizable

RESULTS = Path(__file__).parent / "results"

# Experiment variables
seed = 0
tolerance = 1e-8
maxiter = 10000
n_samples = 51
size = 4


def main() -> None:
    rng = np.random.default_rng(seed)
    matrices = np.array(
        [randiagonalizable((size, size), rng)[0] for _ in range(n_samples)]
    )

    # Reference eigenvalues from NumPy, and the condition number of its
    # eigenvector matrix, which sets the tolerance for agreement
    numpy_eigs = np.empty((n_samples, size))
    eigvec_cond = np.empty(n_samples)
    for i, matrix in enumerate(matrices):
        expected, V = np.linalg.eig(matrix)
        numpy_eigs[i] = np.real(expected)
        eigvec_cond[i] = np.linalg.cond(V)

    # Run every version on every matrix. A run that doesn't converge keeps
    # NaN eigenvalues and an infinite step count.
    n_versions = len(QR_VERSIONS)
    eigs = np.full((n_samples, n_versions, size), np.nan)
    steps = np.full((n_samples, n_versions), np.inf)
    histories = {}
    t0 = time.perf_counter()
    for i, matrix in enumerate(matrices):
        for j, version in enumerate(QR_VERSIONS):
            try:
                found, history = qr_eigvals(
                    matrix, tolerance, maxiter, version
                )
            except np.linalg.LinAlgError:
                continue
            eigs[i, j] = found
            steps[i, j] = len(history) - 1
            histories[i, j] = history
    elapsed = time.perf_counter() - t0
    print(f"Ran {n_samples * n_versions} cases in {elapsed:.3f} s")

    # The histories have different lengths, so pad them with NaN
    longest = max((len(history) for history in histories.values()), default=0)
    distances = np.full((n_samples, n_versions, longest), np.nan)
    for (i, j), history in histories.items():
        distances[i, j, : len(history)] = history

    RESULTS.mkdir(exist_ok=True)
    np.savez(
        RESULTS / "results.npz",
        seed=seed,
        tolerance=tolerance,
        maxiter=maxiter,
        size=size,
        versions=np.array(QR_VERSIONS),
        matrices=matrices,
        numpy_eigs=numpy_eigs,
        eigvec_cond=eigvec_cond,
        eigs=eigs,
        steps=steps,
        distances=distances,
    )
    print(f"Saved {RESULTS / 'results.npz'}")


if __name__ == "__main__":
    main()
