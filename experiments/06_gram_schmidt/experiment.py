from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from numerics.linalg.eigenstuff import GS_VERSIONS
from numerics.linalg.gram_schmidt import gram_schmidt
from numerics.linalg.matrices import randconditioned

RESULTS = Path(__file__).parent / "results"

# Experiment variables
seed = 0
shape = (100, 50)
conditions = 10.0 ** np.arange(0, 16)  # 1, 10, ..., 1e15
n_samples = 10

# Slopes are fitted where the median loss is above the rounding level and
# below saturation
fit_low = 1e-13
fit_high = 1e-2

# Condition number at which each loss is compared with its predicted scale
reference_condition = 1e4

display_names = {
    "classical": "Classical",
    "modified": "Modified",
    "reorthogonalized": "Reorthogonalized",
    "numpy": "NumPy (Householder)",
}
predicted_slopes = {"classical": 2, "modified": 1, "reorthogonalized": 0}
eps = np.finfo(np.float64).eps


def orthogonality_loss(Q: np.ndarray) -> float:
    """Return the 2-norm of Q^T Q - I."""
    return np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]), 2)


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

    # On the Lauchli matrix, classical Gram-Schmidt makes the second and
    # third columns of Q exactly (0, -1, 1, 0) and (0, -1, 0, 1) over
    # sqrt(2), whose dot product is 1/2
    delta = 1e-8
    lauchli = np.array(
        [
            [1.0, 1.0, 1.0],
            [delta, 0.0, 0.0],
            [0.0, delta, 0.0],
            [0.0, 0.0, delta],
        ]
    )
    print("Dot product of columns 2 and 3 of Q on the Lauchli matrix:")
    for version in GS_VERSIONS:
        Q, _ = gram_schmidt(lauchli, version)
        target = 0.5 if version == "classical" else 0
        print(
            f"  {display_names[version]:<17} (should be {target}): "
            f"{Q[:, 1] @ Q[:, 2]:.3e}"
        )

    # ---------- Measurements ----------

    methods = [*GS_VERSIONS, "numpy"]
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
    median_loss = np.median(losses, axis=2)

    # ---------- Main numbers ----------

    print(f"\n----- Median loss of orthogonality, {n_samples} matrices -----")
    print(
        f"{'condition':>10} "
        + " ".join(f"{display_names[method]:>19}" for method in methods)
    )
    for j, condition in enumerate(conditions):
        print(
            f"{condition:>10.0e} "
            + " ".join(
                f"{median_loss[i, j]:>19.3e}" for i in range(len(methods))
            )
        )

    print("\n----- Fitted slope against the condition number -----")
    for i, version in enumerate(GS_VERSIONS[:2]):
        print(
            f"{display_names[version]:<17} "
            f"{fitted_slope(conditions, median_loss[i]):.3f} measured, "
            f"{predicted_slopes[version]} predicted"
        )
    print(
        f"{display_names['reorthogonalized']:<17} largest median loss: "
        f"{median_loss[2].max():.3e}"
    )
    print(
        f"{display_names['numpy']:<17} largest median loss: "
        f"{median_loss[3].max():.3e}"
    )

    k = int(np.argmin(np.abs(conditions - reference_condition)))
    print(
        f"\n----- Loss over its predicted scale, at condition {conditions[k]:.0e} -----"
    )
    print(
        f"Classical, loss / (condition^2 * eps): "
        f"{median_loss[0, k] / (conditions[k] ** 2 * eps):.3f}"
    )
    print(
        f"Modified, loss / (condition * eps): "
        f"{median_loss[1, k] / (conditions[k] * eps):.3f}"
    )

    print("\n----- Largest residual, 2-norm of A - Q R -----")
    for i, method in enumerate(methods):
        print(f"{display_names[method]:<19} {residuals[i].max():.3e}")

    # ---------- Save results ----------

    np.savez(
        RESULTS / "results.npz",
        seed=seed,
        shape=np.array(shape),
        n_samples=n_samples,
        fit_low=fit_low,
        fit_high=fit_high,
        methods=np.array(methods),
        conditions=conditions,
        losses=losses,
        residuals=residuals,
    )

    # ---------- Plotting ----------

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for i, method in enumerate(methods):
        ax.loglog(
            conditions,
            median_loss[i],
            marker="o",
            markersize=4,
            label=display_names[method],
        )
    ax.loglog(
        conditions,
        np.minimum(conditions**2 * eps, 1.0),
        color="black",
        linestyle="--",
        linewidth=1,
        label="Condition squared times eps",
    )
    ax.loglog(
        conditions,
        np.minimum(conditions * eps, 1.0),
        color="black",
        linestyle=":",
        linewidth=1,
        label="Condition times eps",
    )
    ax.set_xlabel("Condition number of A")
    ax.set_ylabel("Loss of orthogonality (median)")
    ax.grid(True, which="major", alpha=0.5)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center")
    fig.suptitle("Gram-Schmidt: loss of orthogonality against conditioning")
    fig.savefig(RESULTS / "orthogonality_plot.png", dpi=200)

    plt.show()


if __name__ == "__main__":
    main()
