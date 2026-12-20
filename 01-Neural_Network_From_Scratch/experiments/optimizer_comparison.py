"""9 - Optimizers

SGD, Momentum, Nesterov and Adam under controlled conditions: same architecture, same initial
weights (same seed), same batch order, same epochs, same λ. Tune the learning rate for each on a
small grid and compare each at its own best rate. Plot all four loss curves on one figure.

Step 1: learning-rate grid for each optimizer on a 10k subset; pick the rate with the best val acc.
Step 2: each optimizer at its best rate on the full training set.
Expected: Adam and Momentum/Nesterov converge much faster than plain SGD in the early epochs;
final accuracies are often close.

Run from the project root:  python -m experiments.optimizer_comparison
(about 3 minutes)
"""
import numpy as np

from neuralnet.config import make_rng
from neuralnet.data import load_preprocessed, subset
from neuralnet.evaluation import epochs_to, print_table, save_table, summarize_history
from neuralnet.models import MLP
from neuralnet.optimizers import OPTIMIZERS
from neuralnet.plotting import plot_curves, save_figure
from neuralnet.training import train

ARCHITECTURE = [784, 256, 128, 10]                               # ReLU + He (task 7)
LAM = 1e-4                                                       # best λ from task 8
LR_GRID = {
    "sgd":      [0.3, 0.1, 0.03, 0.01],
    "momentum": [0.05, 0.01, 0.005, 0.001],
    "nesterov": [0.05, 0.01, 0.005, 0.001],
    "adam":     [3e-3, 1e-3, 3e-4, 1e-4],
}
N_GRID = 10000
GRID_CONFIG = {"epochs": 5, "batch_size": 128, "verbose": False}
FINAL_CONFIG = {"epochs": 10, "batch_size": 128}


def run(name, lr, config, X, y, X_va, y_val, initial):
    """One controlled run: the same initial weights and the same batch order for every optimizer."""
    model = MLP(ARCHITECTURE, activation="relu", init="he", loss="softmax", lam=LAM, rng=make_rng())
    model.params = {k: v.copy() for k, v in initial.items()}
    with np.errstate(over="ignore", invalid="ignore"):          # a too-large rate may diverge
        return train(model, OPTIMIZERS[name](lr=lr), config, X, y, X_va, y_val, make_rng())


def tune(X_sub, y_sub, X_va, y_val, initial): # Learning rate 
    grid, best = {}, {}
    for name, rates in LR_GRID.items():
        grid[name] = {}
        for lr in rates:
            history = run(name, lr, GRID_CONFIG, X_sub, y_sub, X_va, y_val, initial)
            grid[name][f"{lr:g}"] = history["val_acc"][-1]
        best[name] = max(rates, key=lambda lr: grid[name][f"{lr:g}"])
        print(f"{name:9s}" + "".join(f"  lr={k:<6s} {v:.4f}" for k, v in grid[name].items())
              + f"   -> best lr = {best[name]:g}")
    return grid, best


def main():
    X_tr, X_va, y_train, y_val = load_preprocessed()              # train-only statistics (neuralnet/data.py)
    initial = MLP(ARCHITECTURE, activation="relu", init="he", rng=make_rng()).params   # shared start

    print(f"Step 1: learning-rate grid, {N_GRID} images, {GRID_CONFIG['epochs']} epochs (val acc)")
    X_sub, y_sub = subset(X_tr, y_train, N_GRID, make_rng())
    grid, best = tune(X_sub, y_sub, X_va, y_val, initial)

    print("\nStep 2: each optimizer at its best learning rate, full training set")
    results, losses, val_curves = {}, {}, {}
    for name, lr in best.items():
        label = f"{name} (lr={lr:g})"
        print(f"\n--- {label} ---")
        history = run(name, lr, FINAL_CONFIG, X_tr, y_train, X_va, y_val, initial)
        n_iter = int(np.ceil(len(X_tr) / FINAL_CONFIG["batch_size"]))
        results[label] = {**summarize_history(history), "lr": lr,
                          "loss_after_1_epoch": float(np.mean(history["loss"][:n_iter])),
                          "val_acc_epoch_1": history["val_acc"][0],
                          "epochs_to_97%": epochs_to(history["val_acc"], 0.97)}
        losses[label] = history["loss"]
        val_curves[label] = history["val_acc"]

    print()
    print_table(results, ["train_acc", "val_acc", "gap", "time_per_epoch",
                          "loss_after_1_epoch", "val_acc_epoch_1", "epochs_to_97%"])

    fig = plot_curves(losses, "iteration", "training loss",
                      f"Optimizers, each at its best learning rate (λ={LAM})", smooth=50)
    fig.axes[0].set_yscale("log")
    save_figure(fig, "optimizer_loss_curves")
    save_figure(plot_curves(val_curves, "epoch", "validation accuracy", "Validation accuracy by optimizer"),
                "optimizer_val_accuracy")
    save_table("optimizer_comparison", {"lr grid (val acc)": grid, "best lr": best, "final": results})


if __name__ == "__main__":
    main()
