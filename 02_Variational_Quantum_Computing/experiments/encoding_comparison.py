"""Train models A, B, C and the readout control on the same data, seeds and budget.

Run from the project root:  python -m experiments.encoding_comparison
"""
import matplotlib.pyplot as plt
import numpy as np

from vqc.circuits import LABELS, MODELS
from vqc.config import make_rng
from vqc.reporting import COLORS, MARKERS, save_figure, save_table
from vqc.sphere import make_dataset
from vqc.training import mse, train

N_STARTS = 20


def exact_mse(name, w):
    """Closed-form population error against xz, derived in the report."""
    c, s = np.cos(w), np.sin(w)
    if name == "A":
        return (1 + s**2) / 6 + 1 / 15 - np.pi / 16 * c
    if name == "C":
        return c**2 / 5 + s**2 / 15 + 2 * s / 15 + 1 / 15
    return np.full_like(c, 1 / 3 + 1 / 15)                # B and C-local do not depend on w


def main():
    """Compare learning curves from w = 0 and final errors over random starts."""
    train_set, test_set = make_dataset()
    starts = make_rng(100).uniform(-np.pi, np.pi, N_STARTS)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3))
    table = {"zero_predictor_mse": mse(0 * test_set[2], test_set[2]), "starts": starts.tolist(), "models": {}}
    grid = np.linspace(-np.pi, np.pi, 361)
    for name, model in MODELS.items():
        w, history = train(model, [0.0], train_set, test_set)
        finals = [train(model, [s], train_set, test_set, curves=False)[1]["test"][-1] for s in starts]
        landscape = exact_mse(name, grid)
        table["models"][name] = {
            "label": LABELS[name], "w_from_zero": float(w[0]), "test_mse_from_zero": history["test"][-1],
            "median": float(np.median(finals)), "best": min(finals), "worst": max(finals), "finals": finals,
            "population_minimum": float(landscape.min()),
        }
        left.semilogy(history["test"], color=COLORS[name], marker=MARKERS[name], ms=4, label=name)
        right.plot(grid, landscape, color=COLORS[name], lw=2, ls="--" if name == "C-local" else "-", label=name)
        print(f"{name:8s} w={w[0]:+.4f}  test MSE={history['test'][-1]:.3e}  median={np.median(finals):.3e} "
              f"best={min(finals):.3e} worst={max(finals):.3e}")
    left.set(xlabel="gradient update", ylabel="test MSE (log scale)", title="Learning curves from w = 0")
    right.set(xlabel="trainable angle w (radians)", ylabel="exact MSE", title="What each circuit could reach")
    left.legend()
    right.set_ylim(-0.02, 0.6)
    right.legend(ncols=4, loc="upper center")
    save_figure(fig, "encoding_comparison")
    save_table("encoding_comparison", table)


if __name__ == "__main__":
    main()
