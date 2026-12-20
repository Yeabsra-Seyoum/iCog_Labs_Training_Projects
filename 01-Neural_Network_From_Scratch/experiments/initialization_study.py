"""6 - Weight initialization study

Compare zeros, 0.01·N(0,1), Xavier and He (optionally 1.0·N(0,1)) on the same network and data.
(1) Deep diagnostic net (5-6 hidden layers of 256): one batch forward, histogram + mean/std of the
    activations per layer for each scheme (MLP.hidden_activations).
(2) Training loss curves for each scheme. Biases start at 0.
Expected: zeros stays near chance (~10-11%), small random vanishes in deep nets, He is best for ReLU.

Why: Var(z) = n_in · Var(w) · Var(x). Keeping it constant across layers needs Var(w) = 1/n_in (Xavier),
or 2/n_in for ReLU (He), because ReLU zeroes half the signal. Smaller scales make the signal vanish,
larger ones make it explode (ReLU) or saturate (Tanh)

Run from the project root:  python -m experiments.initialization_study
(about 1 minute: training runs on a 10k-image subset)
"""
import matplotlib.pyplot as plt
import numpy as np

from neuralnet.config import make_rng
from neuralnet.data import load_preprocessed, subset
from neuralnet.evaluation import print_table, save_table, summarize_history
from neuralnet.models import MLP
from neuralnet.optimizers import SGD
from neuralnet.plotting import plot_curves, save_figure
from neuralnet.training import train

SCHEMES = ["zeros", "small_random", "xavier", "he", "large"]
DEPTH, WIDTH = 6, 256
DEEP_NET = [784] + [WIDTH] * DEPTH + [10]                        # the diagnostic network
BATCH = 1000                                                     # images in the diagnostic forward pass
N_TRAIN = 10000                                                  # subset for the training runs
CONFIG = {"epochs": 5, "batch_size": 128}
LR = 0.05


def activation_stats(activation, X_batch, rng):
    """Mean and std of every hidden layer's output after one forward pass, for each scheme."""
    stats, outputs = {}, {}
    for scheme in SCHEMES:
        model = MLP(DEEP_NET, activation=activation, init=scheme, rng=rng)
        with np.errstate(over="ignore", invalid="ignore"):
            hs = model.hidden_activations(X_batch)
        outputs[scheme] = hs
        stats[scheme] = {f"layer {i}": {"mean": float(h.mean()), "std": float(h.std())}
                         for i, h in enumerate(hs, start=1)}
    return stats, outputs


def plot_activation_histograms(outputs, activation):
    """Rows: initialization schemes. Columns: hidden layers."""
    fig, axes = plt.subplots(len(SCHEMES), DEPTH, figsize=(2.2 * DEPTH, 1.8 * len(SCHEMES)))
    for r, scheme in enumerate(SCHEMES):
        for c, h in enumerate(outputs[scheme]):
            ax = axes[r, c]
            values = h.ravel()
            values = values[np.isfinite(values)]
            ax.hist(values, bins=50, color="C0")
            ax.set_yticks([])
            ax.tick_params(labelsize=7)
            if r == 0:
                ax.set_title(f"layer {c + 1}", fontsize=9)
            if c == 0:
                ax.set_ylabel(scheme, fontsize=9)
            ax.text(0.97, 0.9, f"std {h.std():.2g}", transform=ax.transAxes, ha="right", fontsize=7)
    fig.suptitle(f"Hidden activations, {activation}, {DEPTH} layers of {WIDTH}, one batch of {BATCH}")
    fig.tight_layout()
    return fig


def print_stats(stats, activation):
    print(f"\nactivation std per layer ({activation})")
    print(f"{'':14s}" + "".join(f"{'layer ' + str(i):>11s}" for i in range(1, DEPTH + 1)))
    for scheme, layers in stats.items():
        print(f"{scheme:14s}" + "".join(f"{s['std']:11.3g}" for s in layers.values()))


def main():
    rng = make_rng()
    X_tr, X_va, y_train, y_val = load_preprocessed()              # train-only statistics (neuralnet/data.py)

    # (1) one forward pass through the deep net, for ReLU and Tanh
    X_batch = X_tr[rng.choice(len(X_tr), BATCH, replace=False)]
    diagnostics = {}
    for activation in ["relu", "tanh"]:
        stats, outputs = activation_stats(activation, X_batch, rng)
        print_stats(stats, activation)
        save_figure(plot_activation_histograms(outputs, activation), f"init_histograms_{activation}")
        diagnostics[activation] = stats

    # (2) train the deep ReLU net from each scheme, same data, optimizer and learning rate
    X_sub, y_sub = subset(X_tr, y_train, N_TRAIN, rng)
    losses, val_curves, results = {}, {}, {}
    for scheme in SCHEMES:
        print(f"\n--- {scheme} ---")
        model = MLP(DEEP_NET, activation="relu", init=scheme, rng=rng)
        with np.errstate(over="ignore", invalid="ignore"):
            history = train(model, SGD(lr=LR), CONFIG, X_sub, y_sub, X_va, y_val, rng)
        losses[scheme] = history["loss"]
        val_curves[scheme] = history["val_acc"]
        results[scheme] = summarize_history(history)

    print()
    print_table(results, ["train_acc", "val_acc"])

    fig = plot_curves(losses, "iteration", "training loss",
                      f"Deep ReLU net ({DEPTH}×{WIDTH}), SGD lr={LR}, by initialization", smooth=20)
    fig.axes[0].set_ylim(0, 3)                                   # chance level is ln 10 ≈ 2.3
    save_figure(fig, "init_loss_curves")
    save_figure(plot_curves(val_curves, "epoch", "validation accuracy", "Validation accuracy by initialization"),
                "init_val_accuracy")
    save_table("initialization_study", {"training (deep ReLU net)": results,
                                        "activation statistics": diagnostics})


if __name__ == "__main__":
    main()
