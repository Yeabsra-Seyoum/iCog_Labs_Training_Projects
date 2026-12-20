"""Evaluation: accuracy, confusion matrix and result tables"""
import json

import numpy as np

from .config import TABLES_DIR


def accuracy(model, X, y, batch_size=10000):
    correct = 0
    for i in range(0, len(X), batch_size):
        correct += np.sum(model.predict(X[i:i + batch_size]) == y[i:i + batch_size])
    return float(correct / len(X))


def confusion_matrix(y_true, y_pred, n_classes=10):
    M = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(M, (y_true, y_pred), 1)                            # rows: true class, columns: predicted
    return M


def summarize_history(history):
    """The numbers that go in the results table for one run."""
    return {
        "train_acc": history["train_acc"][-1],
        "val_acc": history["val_acc"][-1],
        "gap": history["train_acc"][-1] - history["val_acc"][-1],
        "time_per_epoch": float(np.mean(history["epoch_time"])),
    }


def epochs_to(val_acc, target):
    """First epoch at which validation accuracy reaches the target, or None."""
    hits = np.flatnonzero(np.asarray(val_acc) >= target)
    return int(hits[0]) + 1 if hits.size else None


def save_table(name, rows):
    """Save results to results/tables/<name>.json, so the final summary can collect them."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / f"{name}.json"
    path.write_text(json.dumps(rows, indent=2, default=float))
    return path


def load_table(name):
    return json.loads((TABLES_DIR / f"{name}.json").read_text())


def print_table(rows, columns):
    """rows: {name: {column: value}}."""
    print(f"{'':28s}" + "".join(f"{c:>16s}" for c in columns))
    for name, row in rows.items():
        cells = "".join(f"{row[c]:>16.4f}" if isinstance(row.get(c), float) else f"{str(row.get(c, '-')):>16s}"
                        for c in columns)
        print(f"{name:28s}" + cells)
