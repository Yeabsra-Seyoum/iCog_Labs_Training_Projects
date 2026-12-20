"""2 - Data preprocessing.

Trains the same model on five versions of the input: raw [0, 255], scaled to [0, 1],
centered only, centered + per-pixel std, and centered + one global std
First with one learning rate for all, then with a learning rate that suits each input scale.

Finding so far: each input scale has its own best learning rate, and eta0=0.01 happens to suit
inputs scaled to [0, 1]. The standardized inputs are about 4× larger, so the same rate is too big
for them and SGD keeps overshooting; at lr=0.001 the standardized versions score best instead.

Run from the project root:  python -m experiments.preprocessing_comparison
(about 4 minutes: the one-sample-per-step SGD loop runs in Python)
"""
import warnings

from neuralnet.baselines import SGDClassifier
from neuralnet.config import SEED
from neuralnet.data import load_splits
from neuralnet.evaluation import save_table
from neuralnet.preprocessing import StandardScaler, input_variants

BEST_LR = {
    "raw [0,255]":         1e-7,
    "scaled [0,1]":        1e-2,
    "centered":            1e-7,
    "centered+normed":     1e-3,
    "centered+global std": 1e-3,
}


def val_accuracy(Xt, yt, Xv, yv, lr):
    clf = SGDClassifier(loss="log_loss", learning_rate="constant", eta0=lr,
                        max_iter=5, tol=None, random_state=SEED)
    clf.fit(Xt, yt)
    return clf.score(Xv, yv)


def main():
    warnings.filterwarnings("ignore")
    X_train, X_val, _, y_train, y_val, _ = load_splits()

    X_train_std = StandardScaler().fit_transform(X_train)
    print("standardized train mean / std:", X_train_std.mean().round(3), X_train_std.std().round(3))

    variants = input_variants(X_train, X_val)
    results = {}

    print("\nSame learning rate (0.01) for every input")
    for name, (Xt, Xv) in variants.items():
        acc = val_accuracy(Xt, y_train, Xv, y_val, lr=0.01)
        results[name] = {"val_acc_same_lr": acc}
        print(f"{name:20s} val_acc = {acc:.4f}")

    print("\nA learning rate that suits each input scale")
    for name, (Xt, Xv) in variants.items():
        acc = val_accuracy(Xt, y_train, Xv, y_val, lr=BEST_LR[name])
        results[name].update({"best_lr": BEST_LR[name], "val_acc_best_lr": acc})
        print(f"{name:20s} lr = {BEST_LR[name]:g}  val_acc = {acc:.4f}")

    save_table("preprocessing_comparison", results)


if __name__ == "__main__":
    main()
