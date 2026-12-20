"""8 - Loss function and L2 regularization

Loss comparison: softmax cross-entropy vs multiclass SVM (hinge) on the same MLP.
Regularization sweep: λ in {0, 1e-5, 1e-4, 1e-3, 1e-2}; record train acc, val acc and the gap,
and plot val acc against λ on a log axis (plotting.plot_sweep).

Why cross-entropy: it gives calibrated probabilities and never stops pushing toward the correct
class, while the hinge loss is 0 (no gradient) once every margin is satisfied.
Expected for λ: 0 overfits (largest gap), a moderate λ gives the best validation accuracy,
a large λ underfits (both accuracies drop)

Run from the project root:  python -m experiments.loss_regularization
(about 1.5 minutes: two full-data runs, then the λ sweep on a 10k subset)
"""
import numpy as np

from neuralnet.config import make_rng
from neuralnet.data import load_preprocessed, subset
from neuralnet.evaluation import print_table, save_table, summarize_history
from neuralnet.models import MLP
from neuralnet.optimizers import SGD
from neuralnet.plotting import plot_curves, plot_sweep, save_figure
from neuralnet.training import train

ARCHITECTURE = [784, 256, 128, 10]                               # ReLU + He, chosen in task 7
LR = 0.1

LOSS_CONFIG = {"epochs": 10, "batch_size": 128}                  # loss comparison: full training set
LOSS_LAM = 1e-4

LAMBDAS = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]
N_SWEEP = 10000                                                  # λ sweep: small subset, many epochs,
SWEEP_CONFIG = {"epochs": 20, "batch_size": 128, "verbose": False}   # so overfitting shows clearly


def compare_losses(X_tr, y_train, X_va, y_val):
    results, val_curves = {}, {}
    for loss in ["softmax", "svm"]:
        print(f"\n--- {loss} ---")
        rng = make_rng()                                         # same initial weights and batch order
        model = MLP(ARCHITECTURE, activation="relu", init="he", loss=loss, lam=LOSS_LAM, rng=rng)
        history = train(model, SGD(lr=LR), LOSS_CONFIG, X_tr, y_train, X_va, y_val, rng)
        results[loss] = summarize_history(history)
        val_curves[loss] = history["val_acc"]
    print()
    print_table(results, ["train_acc", "val_acc", "gap", "time_per_epoch"])
    save_figure(plot_curves(val_curves, "epoch", "validation accuracy",
                            f"Softmax cross-entropy vs SVM hinge (λ={LOSS_LAM})"), "loss_comparison")
    return results


def sweep_lambda(X_sub, y_sub, X_va, y_val):
    results, train_curves, val_curves = {}, {}, {}
    for lam in LAMBDAS:
        rng = make_rng()
        model = MLP(ARCHITECTURE, activation="relu", init="he", loss="softmax", lam=lam, rng=rng)
        history = train(model, SGD(lr=LR), SWEEP_CONFIG, X_sub, y_sub, X_va, y_val, rng)
        weight_norm = float(np.sqrt(sum(np.sum(W ** 2) for k, W in model.params.items() if k[0] == "W")))
        results[f"λ = {lam:g}"] = {**summarize_history(history), "lam": lam, "weight_norm": weight_norm}
        train_curves[f"λ = {lam:g}"] = history["train_acc"]
        val_curves[f"λ = {lam:g}"] = history["val_acc"]
        r = results[f"λ = {lam:g}"]
        print(f"λ = {lam:<8g} train_acc = {r['train_acc']:.4f}  val_acc = {r['val_acc']:.4f}  "
              f"gap = {r['gap']:.4f}  ||W|| = {weight_norm:.1f}")

    best = max(results, key=lambda k: results[k]["val_acc"])
    print(f"best: {best} (val_acc = {results[best]['val_acc']:.4f})")

    save_figure(plot_sweep(LAMBDAS, [r["val_acc"] for r in results.values()], "λ (L2 strength)",
                           f"Validation accuracy vs λ ({N_SWEEP // 1000}k train images, "
                           f"{SWEEP_CONFIG['epochs']} epochs)"), "lambda_sweep")
    fig = plot_sweep(LAMBDAS, [r["train_acc"] for r in results.values()], "λ (L2 strength)",
                     "Train and validation accuracy vs λ")
    ax = fig.axes[0]
    ax.lines[0].set_label("train")
    ax.plot(LAMBDAS, [r["val_acc"] for r in results.values()], marker="o", label="validation")
    ax.set_ylabel("accuracy"); ax.legend()
    save_figure(fig, "lambda_train_vs_val")
    return results, best


def main():
    X_tr, X_va, y_train, y_val = load_preprocessed()              # train-only statistics (neuralnet/data.py)

    losses = compare_losses(X_tr, y_train, X_va, y_val)

    print(f"\nλ sweep on {N_SWEEP} training images, {SWEEP_CONFIG['epochs']} epochs")
    X_sub, y_sub = subset(X_tr, y_train, N_SWEEP, make_rng())
    sweep, best = sweep_lambda(X_sub, y_sub, X_va, y_val)

    save_table("loss_regularization", {"loss comparison": losses, "lambda sweep": sweep, "best lambda": best})


if __name__ == "__main__":
    main()
