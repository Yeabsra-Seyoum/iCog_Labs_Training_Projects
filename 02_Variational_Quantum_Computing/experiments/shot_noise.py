"""Compare exact expectations with a finite number of measurement shots.

Run from the project root:  python -m experiments.shot_noise
"""
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml

from vqc.circuits import bloch_encoding, product_observable
from vqc.config import SEED
from vqc.reporting import save_figure, save_table
from vqc.sphere import make_dataset
from vqc.training import mse, train

SHOTS = [10, 100, 1000, 10000]


def sampled_model_c(shots, seed):
    """Build model C whose score is an average over a finite number of shots."""

    @qml.set_shots(shots)
    @qml.qnode(qml.device("default.qubit", wires=2, seed=seed), diff_method=None)
    def model(theta, phi, w):
        """Return the sampled ZZ average."""
        bloch_encoding(theta, phi, 2)
        qml.RY(w[0], wires=0)
        return qml.expval(product_observable("ZZ"))

    return model


def main():
    """Measure the error of the exact solution and of training for each shot budget."""
    train_set, test_set = make_dataset()
    rows = []
    for shots in SHOTS:
        model = sampled_model_c(shots, SEED)
        at_solution = mse(model(test_set[0], test_set[1], np.array([-np.pi / 2])), test_set[2])
        w = train(model, [0.0], train_set, test_set)[0]
        rows.append({"shots": shots, "mse_at_solution": at_solution, "theory": (1 - 1 / 15) / shots, "trained_w": float(w[0])})
        print(rows[-1])
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.loglog(SHOTS, [r["theory"] for r in rows], color="0.5", label="theory (14/15) / shots")
    ax.loglog(SHOTS, [r["mse_at_solution"] for r in rows], "o", color="#1baf7a", label="model C at w = −π/2")
    ax.set(xlabel="shots per prediction", ylabel="test MSE", title="Noise shrinks as 1 / shots")
    ax.legend()
    save_figure(fig, "shot_noise")
    save_table("shot_noise", rows)


if __name__ == "__main__":
    main()
