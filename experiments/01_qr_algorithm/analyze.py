"""Compute the statistics of the QR algorithm experiment from its saved results."""

from pathlib import Path

import numpy as np
import pandas as pd
import tabulate  # noqa: F401  (dependency of pandas to_markdown())
from helpers import history, predicted_rates

from numerics.tools.plot import method_label
from numerics.tools.reporting import Report, load_results
from numerics.tools.stats import measured_rate, representative_index

RESULTS = Path(__file__).parent / "results"

# Steps between which the linear convergence rates are measured.
# These windows were chosen for the seed-0 representative matrix.
unsh_window = (50, 150)
sh_window = (20, 45)


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    versions = [str(version) for version in results["versions"]]
    steps = results["steps"]
    tolerance = float(results["tolerance"])
    maxiter = int(results["maxiter"])
    size = int(results["size"])
    n_samples = steps.shape[0]

    with Report(RESULTS / "analysis.txt") as report:
        # ---------- Correctness check against NumPy ----------

        # The tolerance is size * cond(V) * tolerance, since eigenvalue
        # sensitivity grows with the conditioning of the eigenvectors. A
        # run that didn't converge has NaN eigenvalues and counts as a
        # disagreement.
        n_agree = 0
        for i in range(n_samples):
            atol = size * results["eigvec_cond"][i] * tolerance
            expected = np.sort(results["numpy_eigs"][i])
            for j in range(len(versions)):
                found = np.sort(results["eigs"][i, j])
                n_agree += bool(
                    np.allclose(found, expected, rtol=0, atol=atol)
                )
        n_cases = n_samples * len(versions)
        report(f"Agreement with np.linalg.eig: {n_agree} of {n_cases} cases")

        # ---------- Step counts ----------

        rep_idx = representative_index(steps)

        # NOTE: The integer conversion below only works if all matrices
        # converge. For seed 0, every sampled matrix converged so this is
        # fine.
        table = np.array(
            [
                np.median(steps, axis=0),
                np.min(steps, axis=0),
                np.max(steps, axis=0),
                np.count_nonzero(np.isinf(steps), axis=0),
                steps[rep_idx],
            ],
            dtype=np.int64,
        )
        df = pd.DataFrame(
            table,
            index=[
                "Median steps",
                "Minimum steps",
                "Maximum steps",
                f"Number of matrices that didn't converge in {maxiter} steps",
                f"Step count for representative matrix (index {rep_idx})",
            ],
            columns=[method_label(version) for version in versions],
        )
        df.index.name = "Convergence data"
        report("\n----- Step counts -----")
        report(df.to_string())
        report("\n----- Step counts, as a markdown table -----")
        report(df.to_markdown())

        # ---------- Convergence rates for the representative matrix ----------

        distances = results["distances"]
        unsh_dists = history(distances, rep_idx, versions.index("unshifted"))
        sh_dists = history(distances, rep_idx, versions.index("shifted"))
        defl_dists = history(
            distances, rep_idx, versions.index("shifted_deflation")
        )
        reference_eigs = results["numpy_eigs"][rep_idx]
        first_found = results["eigs"][rep_idx, versions.index("shifted"), 0]
        unshifted_rate, shifted_rate, settled_shift = predicted_rates(
            reference_eigs, first_found
        )

        report("\n----- Representative matrix -----")
        report(f"Eigenvalues: {np.sort(reference_eigs)[::-1]}")

        # Unshifted case (both rates should be approx 0.9155):
        report("\n----- Unshifted -----")
        report(f"Predicted convergence rate: {unshifted_rate:.4f}")
        report(
            "Measured convergence rate: "
            f"{measured_rate(unsh_dists, *unsh_window):.4f}"
        )

        # Shifted case (both rates should be approx 0.7078):
        report("\n----- Shifted -----")
        report(f"Shift settles at: {settled_shift:.3f}")
        report(f"Predicted convergence rate: {shifted_rate:.4f}")
        report(
            "Measured convergence rate: "
            f"{measured_rate(sh_dists, *sh_window):.4f}"
        )

        # Shifted against shifted with deflation
        # (for seed 0 the curves coincide through step 6)
        diff_mask = sh_dists[: len(defl_dists)] != defl_dists
        report("\n----- Shifted with deflation -----")
        report(
            f"Shifted and shifted+deflation split at step {np.argmax(diff_mask)}"
        )
        report(f"Final distance with deflation: {defl_dists[-1]:.1e}")


if __name__ == "__main__":
    main()
