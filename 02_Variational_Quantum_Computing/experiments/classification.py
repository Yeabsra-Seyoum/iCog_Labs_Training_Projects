"""Classification extension: predict whether xz is positive, trained with binary cross-entropy.

Run from the project root:  python -m experiments.classification
"""
import matplotlib.pyplot as plt
import numpy as np

from vqc.circuits import MODELS
from vqc.config import make_rng
from vqc.reporting import save_figure, save_table
from vqc.sphere import make_dataset
from vqc.training import bce, bce_slope, train

STEPS = 50
N_STARTS = 5


def confusion(score, y):
    """Return [[TN, FP], [FN, TP]] for the rule: class 1 when the score is positive."""
    guess = score > 0
    return [[int(np.sum(~guess & (y == t))), int(np.sum(guess & (y == t)))] for t in (0, 1)]


def main():
    """Train every model from the same random starts and keep the lowest training loss."""
    train_set, test_set = ((t, p, (y > 0).astype(float)) for t, p, y in make_dataset())
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.3))
    table, starts = {}, make_rng(300).uniform(-np.pi, np.pi, N_STARTS)
    for ax, (name, model) in zip(axes, MODELS.items()):
        runs = [train(model, [s], train_set, test_set, steps=STEPS, loss=bce, slope=bce_slope, curves=False) for s in starts]
        w, history = min(runs, key=lambda run: run[1]["train"][-1])  # chosen on training loss only
        matrix = confusion(model(test_set[0], test_set[1], w), test_set[2])
        accuracy = (matrix[0][0] + matrix[1][1]) / len(test_set[2])
        table[name] = {"w": float(w[0]), "test_bce": history["test"][-1], "accuracy": accuracy, "confusion": matrix}
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=700)
        for (i, j), count in np.ndenumerate(np.array(matrix)):
            ax.text(j, i, count, ha="center", va="center", color="white" if count > 400 else "black")
        ax.set(title=f"{name}: {accuracy:.1%}", xlabel="predicted", xticks=[0, 1], yticks=[0, 1])
        ax.grid(False)
        print(name, table[name])
    axes[0].set_ylabel("true class")
    save_figure(fig, "classification")
    save_table("classification", table)


if __name__ == "__main__":
    main()
