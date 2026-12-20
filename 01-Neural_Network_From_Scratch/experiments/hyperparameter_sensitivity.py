"""10 - Hyperparameter sensitivity

Change one factor at a time around the best configuration
learning rate 1e-4 … 1, λ 0 … 1e-2, batch size 16 … 256, width 64 … 512, depth 1 … 3 hidden layers.
Plots: loss vs iterations, train/val accuracy vs epochs, LR sweep and λ sweep charts.
Run sweeps on a 10k training subset (data.subset) for 5-10 epochs.

Base configuration (from tasks 7-9): 784 → 256 → 128 → 10, ReLU + He, softmax, λ = 1e-4,
Nesterov with lr = 0.05, batch size 128. Every run starts from the same seed and batch order.

Run from the project root:  python -m experiments.hyperparameter_sensitivity
(about 3 minutes: 22 short runs)
"""
import matplotlib.pyplot as plt
import numpy as np

from neuralnet.config import make_rng
from neuralnet.data import load_preprocessed, subset
from neuralnet.evaluation import save_table, summarize_history
from neuralnet.models import MLP
from neuralnet.optimizers import Nesterov
from neuralnet.plotting import plot_history, plot_sweep, save_figure
from neuralnet.training import train

BASE = {"lr": 0.05, "lam": 1e-4, "batch_size": 128, "hidden": [256, 128]}
EPOCHS = 10
N_SUB = 10000

SWEEPS = {                                                       # factor: values, everything else = BASE
    "lr":         [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
    "lam":        [0.0, 1e-5, 1e-4, 1e-3, 1e-2],
    "batch_size": [16, 32, 64, 128, 256],
    "width":      [64, 128, 256, 512],                           # hidden = [w, w/2]
    "depth":      [1, 2, 3],                                     # hidden = [256], [256,128], [256,128,64]
}
DEPTHS = {1: [256], 2: [256, 128], 3: [256, 128, 64]}
LABELS = {"lr": "learning rate", "lam": "λ (L2 strength)", "batch_size": "batch size",
          "width": "width of first hidden layer", "depth": "hidden layers"}


def setting(factor, value):
    cfg = dict(BASE)
    if factor == "width":
        cfg["hidden"] = [value, value // 2]
    elif factor == "depth":
        cfg["hidden"] = DEPTHS[value]
    else:
        cfg[factor] = value
    return cfg


def run(cfg, X, y, X_va, y_val, verbose=False):
    rng = make_rng()                                             # same initial weights and batch order
    model = MLP([784, *cfg["hidden"], 10], activation="relu", init="he", loss="softmax",
                lam=cfg["lam"], rng=rng)
    config = {"epochs": EPOCHS, "batch_size": cfg["batch_size"], "verbose": verbose}
    with np.errstate(over="ignore", invalid="ignore"):          # lr = 1 diverges on purpose
        history = train(model, Nesterov(lr=cfg["lr"]), config, X, y, X_va, y_val, rng)
    return model, history


def plot_batch_size(values, results):
    """Validation accuracy and time per epoch against batch size."""
    fig, ax1 = plt.subplots(figsize=(5, 3.5))
    ax1.plot(values, [r["val_acc"] for r in results], marker="o", color="C0")
    ax1.set(xscale="log", xlabel="batch size", ylabel="validation accuracy",
            title="Batch size: accuracy and time per epoch")
    ax1.set_xticks(values, [str(v) for v in values])
    ax2 = ax1.twinx()
    ax2.plot(values, [r["time_per_epoch"] for r in results], marker="s", color="C1")
    ax2.set_ylabel("seconds per epoch", color="C1")
    fig.tight_layout()
    return fig


def main():
    X_tr, X_va, y_train, y_val = load_preprocessed()              # train-only statistics (neuralnet/data.py)
    X_sub, y_sub = subset(X_tr, y_train, N_SUB, make_rng())

    print(f"Base configuration: {BASE}, Nesterov, {N_SUB} images, {EPOCHS} epochs")
    _, history = run(BASE, X_sub, y_sub, X_va, y_val, verbose=True)
    save_figure(plot_history(history, "Base configuration (10k images): loss and train vs validation"),
                "sensitivity_base_history")

    tables, best = {}, {}
    for factor, values in SWEEPS.items():
        print(f"\n--- {factor} ---")
        rows = []
        for value in values:
            model, h = run(setting(factor, value), X_sub, y_sub, X_va, y_val)
            r = {**summarize_history(h), factor: value, "params": int(model.num_params()),
                 "diverged": bool(not np.isfinite(h["loss"][-1]))}
            rows.append(r)
            print(f"{factor} = {value:<8g} train_acc = {r['train_acc']:.4f}  val_acc = {r['val_acc']:.4f}  "
                  f"gap = {r['gap']:+.4f}  {r['time_per_epoch']:.2f}s/epoch  {r['params']:,} params"
                  + ("  DIVERGED" if r["diverged"] else ""))
        tables[factor] = rows
        best[factor] = max(rows, key=lambda r: r["val_acc"])[factor]
        print(f"best {factor}: {best[factor]}")

        scores = [r["val_acc"] for r in rows]
        if factor == "batch_size":
            fig = plot_batch_size(values, rows)
        else:
            fig = plot_sweep(values, scores, LABELS[factor], f"Sensitivity to {LABELS[factor]}",
                             log=factor in ("lr", "lam", "width"))
            if factor in ("width", "depth"):
                fig.axes[0].set_xticks(values, [str(v) for v in values])
        save_figure(fig, f"sensitivity_{factor}")

    print("\nbest value of each factor (one at a time):", best)
    save_table("hyperparameter_sensitivity", {"base": BASE, "sweeps": tables, "best": best})


if __name__ == "__main__":
    main()
