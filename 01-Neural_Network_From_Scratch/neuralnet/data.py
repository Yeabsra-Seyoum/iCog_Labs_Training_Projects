"""Loading MNIST and splitting it into train / validation / test"""
import numpy as np

from .config import DATA_PATH, SEED


def load_mnist(path=DATA_PATH):
    """Return X (70000, 784) float32 in [0, 255] and y (70000,) int64, from a local file if we have one."""
    if path.exists():
        data = np.load(path)
        return data["X"], data["y"]
    from sklearn.datasets import fetch_openml  
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X = mnist.data.astype(np.float32)
    y = mnist.target.astype(np.int64)
    np.savez_compressed(path, X=X, y=y)
    return X, y


def train_test_split(X, y, test_size, stratify=None, shuffle=True, random_state=None):
    """Split X, y into train and test parts. With stratify, every class keeps its share in both parts."""
    r = np.random.default_rng(random_state)
    n = len(X)
    n_test = test_size if isinstance(test_size, int) else int(round(test_size * n))
    if stratify is None:
        idx = r.permutation(n) if shuffle else np.arange(n)
        test_idx, train_idx = idx[:n_test], idx[n_test:]
    else:
        classes, counts = np.unique(stratify, return_counts=True)
        exact = counts * n_test / n                              # ideal test samples per class
        per_class = np.floor(exact).astype(int)
        leftover = n_test - per_class.sum()                      # hand out the rounding remainder
        per_class[np.argsort(exact - per_class)[::-1][:leftover]] += 1
        test_idx, train_idx = [], []
        for c, k in zip(classes, per_class):
            idx_c = r.permutation(np.flatnonzero(stratify == c))
            test_idx.append(idx_c[:k])
            train_idx.append(idx_c[k:])
        test_idx = r.permutation(np.concatenate(test_idx))
        train_idx = r.permutation(np.concatenate(train_idx))
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def load_splits(seed=SEED):
    """The project's fixed split: 50k train / 10k val (stratified) from the first 60k, last 10k as test.

    Every experiment calls this, so all of them see exactly the same images.
    The test part stays untouched until the final evaluation.
    """
    X, y = load_mnist()
    X_train_full, y_train_full = X[:60000], y[:60000]
    X_test, y_test = X[60000:], y[60000:]
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=10000,
        stratify=y_train_full, shuffle=True, random_state=seed,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def load_preprocessed():
    """load_splits() + preprocessing fitted on the training set only (centered, global std).
    Returns X_tr, X_va, y_train, y_val; the test set is left out (only the final evaluation uses it)."""
    from .preprocessing import apply_preprocess, fit_preprocess
    X_train, X_val, _, y_train, y_val, _ = load_splits()
    mu, sigma = fit_preprocess(X_train)                          # statistics from train only
    return apply_preprocess(X_train, mu, sigma), apply_preprocess(X_val, mu, sigma), y_train, y_val


def class_counts(labels, n_classes=10):
    return np.bincount(labels, minlength=n_classes)


def subset(X, y, n, rng):
    """A random subset of n samples, for quick sweeps."""
    idx = rng.choice(len(X), n, replace=False)
    return X[idx], y[idx]
