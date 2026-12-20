"""Plots shared by the experiments. Every figure is saved to results/figures/"""
import matplotlib

matplotlib.use("Agg")                                            # scripts save figures, no window
import matplotlib.pyplot as plt
import numpy as np

from .config import FIGURES_DIR


def save_figure(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", path.relative_to(FIGURES_DIR.parent.parent))
    return path


def plot_digit_grid(X, y, indices, title=None):
    fig, axes = plt.subplots(4, 4, figsize=(6, 6))
    for ax, i in zip(axes.ravel(), indices):
        ax.imshow(X[i].reshape(28, 28), cmap="gray")
        ax.set_title(f"label: {y[i]}", fontsize=9)
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def moving_average(x, k=50):
    return np.convolve(x, np.ones(k) / k, mode="valid")


def plot_history(history, title=""):
    """(a) training loss per iteration with a moving average, (b) train and val accuracy per epoch."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
    loss = np.asarray(history["loss"])
    ax1.plot(loss, alpha=0.3, label="per batch")
    if len(loss) > 50:
        ax1.plot(np.arange(49, len(loss)), moving_average(loss), label="moving average")
    ax1.set(title="Training loss", xlabel="iteration", ylabel="loss")
    ax1.legend()
    epochs = range(1, len(history["train_acc"]) + 1)
    ax2.plot(epochs, history["train_acc"], label="train")
    ax2.plot(epochs, history["val_acc"], label="validation")
    ax2.set(title="Accuracy", xlabel="epoch", ylabel="accuracy")
    ax2.legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_templates(W, title="Linear classifier templates (red = positive weight, blue = negative)"):
    """Each column of W (784×10) reshaped to a 28×28 image."""
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
    vmax = np.abs(W).max()
    for k, ax in enumerate(axes.ravel()):
        ax.imshow(W[:, k].reshape(28, 28), cmap="seismic", vmin=-vmax, vmax=vmax)
        ax.set_title(f"class {k}", fontsize=9)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_curves(curves, xlabel, ylabel, title, smooth=0):
    """Several runs on one figure, e.g. the loss of each optimizer. curves: {label: values}.
    With xlabel="epoch" the x axis counts epochs from 1."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, values in curves.items():
        values = np.asarray(values)
        values = moving_average(values, smooth) if smooth else values
        x = np.arange(1, len(values) + 1) if xlabel == "epoch" else np.arange(len(values))
        ax.plot(x, values, label=label)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_sweep(values, scores, xlabel, title, log=True):
    """Final validation accuracy against one hyperparameter."""
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(values, scores, marker="o")
    if log:
        if 0 in values:
            ax.set_xscale("symlog", linthresh=min(v for v in values if v > 0))
        else:
            ax.set_xscale("log")
    ax.set(xlabel=xlabel, ylabel="validation accuracy", title=title)
    fig.tight_layout()
    return fig


def show_figures(*names, width=850):
    """Display saved figures from results/figures (used by the notebook)."""
    from IPython.display import Image, display
    for name in names:
        display(Image(filename=str(FIGURES_DIR / f"{name}.png"), width=width))
