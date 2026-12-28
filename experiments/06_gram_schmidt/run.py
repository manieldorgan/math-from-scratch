"""Run the Gram-Schmidt experiment and save its raw results."""

import time
from pathlib import Path

import numpy as np

from numerics.linalg.gram_schmidt import GS_VERSIONS, gram_schmidt
from numerics.linalg.matrices import randconditioned

RESULTS = Path(__file__).parent / "results"

# Experiment variables
seed = 0
shape = (100, 50)
conditions = 10.0 ** np.arange(0, 16)  # 1, 10, ..., 1e15
n_samples = 10
methods = [*GS_VERSIONS, "numpy"]

# The Lauchli matrix for the known-answer check. The square of delta is
# below the machine epsilon, so 1 + delta**2 rounds to 1.
delta = 1e-8


def orthogonality_loss(Q: np.ndarray) -> float:
    """Return the 2-norm of Q^T Q - I."""
    return np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]), 2)


def main() -> None:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    # ---------- Check with a known answer ----------

    # On the Lauchli matrix, classical Gram-Schmidt makes the second and
    # third columns of Q exactly (0, -1, 1, 0) and (0, -1, 0, 1) over
    # sqrt(2), whose dot product is 1/2
    lauchli = np.array(
        [
            [1.0, 1.0, 1.0],
            [delta, 0.0, 0.0],
            [0.0, delta, 0.0],
            [0.0, 0.0, delta],
        ]
    )
    check_dots = np.empty(len(GS_VERSIONS))
    for i, version in enumerate(GS_VERSIONS):
        Q, _ = gram_schmidt(lauchli, version)
        check_dots[i] = Q[:, 1] @ Q[:, 2]

    # ---------- Measurements ----------

    losses = np.empty((len(methods), len(conditions), n_samples))
    residuals = np.empty((len(methods), len(conditions), n_samples))
    for j, condition in enumerate(conditions):
        for s in range(n_samples):
            A, _ = randconditioned(shape, condition, rng)
            for i, method in enumerate(methods):
                if method == "numpy":
                    Q, R = np.linalg.qr(A)
                else:
                    Q, R = gram_schmidt(A, method)
                losses[i, j, s] = orthogonality_loss(Q)
                # The largest singular value of A is 1, so this is relative
                residuals[i, j, s] = np.linalg.norm(A - Q @ R, 2)

    print(f"Sweep took {time.perf_counter() - t0:.3f} s")
    RESULTS.mkdir(exist_ok=True)
    np.savez(
        RESULTS / "results.npz",
        seed=seed,
        shape=np.array(shape),
        n_samples=n_samples,
        methods=np.array(methods),
        versions=np.array(GS_VERSIONS),
        conditions=conditions,
        check_dots=check_dots,
        losses=losses,
        residuals=residuals,
    )
    print(f"Saved {RESULTS / 'results.npz'}")


if __name__ == "__main__":
    main()
