"""11 - Final model and test evaluation

Choose the final configuration on validation accuracy only, train it on the full 50k for 20-30
epochs (optionally with lr decay: training config lr_decay / decay_every), then evaluate on the
test set once. Report test accuracy for the linear baseline and the final MLP, the confusion matrix
(evaluation.confusion_matrix), a few misclassified digits, and the summary table from results/tables.

Final configuration, each choice backed by a validation experiment:
    architecture   784 → 512 → 256 → 10  width 512 was the best width in task 10 (+0.4 points)
    activation     ReLU, He init         fastest and most accurate in tasks 6 and 7
    loss           softmax, λ = 1e-4     softmax ≥ SVM; 1e-4 best λ on full data in task 8
    optimizer      Nesterov, lr = 0.05   best optimizer in task 9; 0.05 beat 0.01 and 0.1 in task 10
    batch size     128                   best batch size in task 10
    schedule       25 epochs, lr halved every 8 epochs

Run from the project root:  python -m experiments.final_evaluation
(about 3 minutes)
"""
import matplotlib.pyplot as plt
import numpy as np

from experiments import linear_baseline
from neuralnet.config import make_rng
from neuralnet.data import load_splits
from neuralnet.evaluation import accuracy, confusion_matrix, load_table, save_table, summarize_history
from neuralnet.losses import softmax
from neuralnet.models import MLP, linear_classifier
from neuralnet.optimizers import SGD, Nesterov
from neuralnet.plotting import plot_history, save_figure
from neuralnet.preprocessing import apply_preprocess, fit_preprocess
from neuralnet.training import train

ARCHITECTURE = [784, 512, 256, 10]
LAM = 1e-4
LR = 0.05
CONFIG = {"epochs": 25, "batch_size": 128, "lr_decay": 0.5, "decay_every": 8}


def plot_confusion(M, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    off = M.copy()
    np.fill_diagonal(off, 0)
    im = ax.imshow(off, cmap="Reds")                             # colour shows the errors only
    for i in range(10):
        for j in range(10):
            ax.text(j, i, M[i, j], ha="center", va="center", fontsize=7,
                    color="black" if i != j else "tab:blue", fontweight="bold" if i == j else None)
    ax.set(xticks=range(10), yticks=range(10), xlabel="predicted", ylabel="true", title=title)
    fig.colorbar(im, ax=ax, label="misclassified images")
    fig.tight_layout()
    return fig


def plot_misclassified(X_raw, y_true, y_pred, probs, n=16):
    """The n test images the model got wrong with the highest confidence."""
    wrong = np.flatnonzero(y_pred != y_true)
    wrong = wrong[np.argsort(-probs[wrong])][:n]
    fig, axes = plt.subplots(2, 8, figsize=(12, 4.8))
    for ax, i in zip(axes.ravel(), wrong):
        ax.imshow(X_raw[i].reshape(28, 28), cmap="gray")
        ax.set_title(f"true {y_true[i]}, pred {y_pred[i]}\n({probs[i]:.0%})", fontsize=8)
        ax.axis("off")
    fig.suptitle("Most confident test errors of the final model")
    fig.tight_layout()
    return fig


def summary_table(linear, final):
    """The guide's summary table, collected from the saved results of every task."""
    init = load_table("initialization_study")["training (deep ReLU net)"]
    act = load_table("activation_comparison")["runs"]
    opt = load_table("optimizer_comparison")["final"]
    rows = {"Linear softmax (baseline)": {**linear, "notes": "784 → 10, full data"}}
    for scheme, note in [("zeros", "fails, symmetry never broken"), ("small_random", "vanishes in deep net"),
                         ("he", "")]:
        rows[f"MLP, init = {scheme}"] = {**init[scheme], "test_acc": None,
                                         "notes": "; ".join(filter(None, ["6×256 ReLU, 10k images, 5 epochs", note]))}
    for name, r in act.items():
        rows[f"MLP, {name}"] = {**r, "test_acc": None, "notes": "784-256-128-10, SGD, full data"}
    for name, r in opt.items():
        rows[f"MLP, {name}"] = {**r, "test_acc": None, "notes": "same seed and batch order"}
    rows["Final model"] = {**final, "notes": "784-512-256-10, test used once"}
    return rows


def print_summary(rows):
    fmt = lambda v: f"{v:.2%}" if isinstance(v, float) else "—"
    print(f"\n{'Model / setting':34s}{'train':>9s}{'val':>9s}{'test':>9s}{'s/epoch':>9s}   notes")
    for name, r in rows.items():
        print(f"{name:34s}{fmt(r['train_acc']):>9s}{fmt(r['val_acc']):>9s}{fmt(r.get('test_acc')):>9s}"
              f"{r['time_per_epoch']:>9.2f}   {r['notes']}")


def main():
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()   # raw X_test is kept for the error plot
    mu, sigma = fit_preprocess(X_train)                          # statistics from train only
    X_tr, X_va, X_te = (apply_preprocess(X, mu, sigma) for X in (X_train, X_val, X_test))

    print("--- linear baseline (same settings as task 3) ---")
    rng = make_rng()
    baseline = linear_classifier(lam=linear_baseline.LAM, rng=rng)
    h_lin = train(baseline, SGD(lr=linear_baseline.LR), linear_baseline.CONFIG, X_tr, y_train, X_va, y_val, rng)

    print(f"\n--- final model {' → '.join(map(str, ARCHITECTURE))} ---")
    rng = make_rng()
    model = MLP(ARCHITECTURE, activation="relu", init="he", loss="softmax", lam=LAM, rng=rng)
    print("parameters:", model.num_params())
    history = train(model, Nesterov(lr=LR), CONFIG, X_tr, y_train, X_va, y_val, rng)
    save_figure(plot_history(history, "Final model: training loss and train vs validation accuracy"),
                "final_history")

    # the one and only use of the test set
    linear = {**summarize_history(h_lin), "test_acc": accuracy(baseline, X_te, y_test)}
    final = {**summarize_history(history), "test_acc": accuracy(model, X_te, y_test),
             "parameters": int(model.num_params())}
    print(f"\nTEST ACCURACY   linear baseline: {linear['test_acc']:.2%}   final MLP: {final['test_acc']:.2%}")

    y_pred = model.predict(X_te)
    M = confusion_matrix(y_test, y_pred)
    print("\nconfusion matrix (rows: true, columns: predicted)\n", M)
    per_class = M.diagonal() / M.sum(axis=1)
    print("per-class test accuracy:", " ".join(f"{k}:{a:.1%}" for k, a in enumerate(per_class)))
    off = M.copy(); np.fill_diagonal(off, 0)  # off-diagonal elements only - misclassified images
    i, j = np.unravel_index(off.argmax(), off.shape)
    print(f"most common error: true {i} predicted as {j} ({off[i, j]} times)")

    save_figure(plot_confusion(M, f"Final model on the test set ({final['test_acc']:.2%})"), "final_confusion_matrix")
    save_figure(plot_misclassified(X_test, y_test, y_pred, softmax(model.scores(X_te)).max(axis=1)), "final_misclassified")

    rows = summary_table(linear, final)
    print_summary(rows)
    save_table("final_evaluation", {"config": {"architecture": ARCHITECTURE, "lam": LAM, "lr": LR, **CONFIG},
                                    "linear baseline": linear, "final model": final,
                                    "confusion matrix": M.tolist(),
                                    "per-class test accuracy": per_class.tolist(), "summary": rows})


if __name__ == "__main__":
    main()
