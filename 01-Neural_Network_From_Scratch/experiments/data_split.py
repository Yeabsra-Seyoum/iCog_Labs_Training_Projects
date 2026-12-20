"""1 - Load and split MNIST.

Loads the data, prints a summary, splits it into 50k train / 10k validation / 10k test,
and runs the two sanity checks: a 4×4 grid of digits and the class counts per split

Run from the project root:  python -m experiments.data_split
"""
import numpy as np
import pandas as pd

from neuralnet.config import make_rng
from neuralnet.data import class_counts, load_mnist, load_splits
from neuralnet.plotting import plot_digit_grid, save_figure


def summarize(X, y):
    """Quick overview of the dataset with pandas."""
    df = pd.DataFrame(X, columns=[f"px{i}" for i in range(X.shape[1])])
    df["label"] = y
    df.info()
    print(df.describe().T.describe())                            # summary of all 784 pixel columns
    print(df["label"].value_counts().sort_index())
    print("missing values:", df.isna().sum().sum())


def main():
    rng = make_rng()
    X, y = load_mnist()
    print(X.shape, y.shape, X.dtype, y.dtype, X.min(), X.max())
    summarize(X, y)

    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()
    print("train:", X_train.shape, " val:", X_val.shape, " test:", X_test.shape)

    fig = plot_digit_grid(X_train, y_train, rng.choice(len(X_train), 16, replace=False))
    save_figure(fig, "digit_grid")

    for name, labels in [("train", y_train), ("val", y_val), ("test", y_test)]:
        counts = class_counts(labels)
        print(f"{name:5s} n={len(labels):6d}", counts, np.round(counts / len(labels) * 100, 1))


if __name__ == "__main__":
    main()
