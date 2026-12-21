"""Compare target degree with copy count, using the best possible linear readout.

Run from the project root:  python -m experiments.expressivity_limits
"""
import math

import matplotlib.pyplot as plt
import numpy as np

from vqc.circuits import all_linear_features, fixed_readout
from vqc.config import make_rng
from vqc.reporting import save_figure, save_table
from vqc.sphere import DEGREE, evaluate_target, sample_sphere, to_cartesian
from vqc.training import best_linear_fit, mse

TARGET_NAMES = ["z", "xz", "xyz", "xyz2"]
COPIES = [1, 2, 3, 4]


def kernel_eigenvalue(n, l):
    """Weight of degree l in the n-copy fidelity kernel ((1 + t) / 2)^n."""
    return math.factorial(n) ** 2 / (math.factorial(n - l) * math.factorial(n + l + 1)) if l <= n else 0.0


def main():
    """Measure the unexplained variance for every (copies, degree) pair and the feature rank."""
    rng = make_rng()
    train, test = sample_sphere(400, rng), sample_sphere(1024, rng)
    unexplained, rank = np.zeros((len(COPIES), len(TARGET_NAMES))), {}
    for i, n in enumerate(COPIES):
        F, G = all_linear_features(*train, n), all_linear_features(*test, n)
        rank[n] = int(np.linalg.matrix_rank(F, tol=1e-8))
        for j, name in enumerate(TARGET_NAMES):
            y, y_test = evaluate_target(name, *train), evaluate_target(name, *test)
            unexplained[i, j] = best_linear_fit(F, y, G, y_test) / np.mean(y_test**2)
    x, y, z = to_cartesian(*test)
    products = {"XZ": mse(fixed_readout(*test, "XZ"), x * z), "XY": mse(fixed_readout(*test, "XY"), x * y),
                "XYZ": mse(fixed_readout(*test, "XYZ"), x * y * z)}

    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.imshow(np.clip(unexplained, 0, 1), cmap="Blues", vmin=0, vmax=1.3, aspect="auto")
    for (i, j), value in np.ndenumerate(unexplained):
        ax.text(j, i, "0" if value < 1e-12 else f"{value:.2f}", ha="center", va="center",
                color="white" if value > 0.5 else "black")
    ax.set_xticks(range(4), [f"{n.replace('xyz2', 'xy(7z²−1)')}\ndegree {DEGREE[n]}" for n in TARGET_NAMES])
    ax.set_yticks(range(4), [f"{n} cop{'y' if n == 1 else 'ies'}" for n in COPIES])
    ax.grid(False)
    ax.set_title("Unexplained fraction of the target, best linear readout")
    save_figure(fig, "expressivity_limits")
    table = {"targets": TARGET_NAMES, "copies": COPIES, "unexplained_fraction": unexplained.tolist(),
             "feature_rank": rank, "product_readout_mse": products,
             "kernel_eigenvalues": {n: [kernel_eigenvalue(n, l) for l in range(n + 1)] for n in COPIES}}
    save_table("expressivity_limits", table)
    print(unexplained.round(3), rank, products, sep="\n")


if __name__ == "__main__":
    main()
