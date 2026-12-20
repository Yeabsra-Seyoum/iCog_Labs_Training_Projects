"""One generic training loop, used by every experiment."""
import time

import numpy as np

from .evaluation import accuracy

DEFAULT_CONFIG = {
    "epochs": 10,
    "batch_size": 128,
    "lr_decay": 1.0,        # multiply the learning rate by this ..
    "decay_every": 1,       # ... every this many epochs
    "verbose": True,
}


def train(model, optimizer, config, X_train, y_train, X_val, y_val, rng):
    """Mini-batch training. Returns a history dict:
    loss per iteration, train/val accuracy per epoch and time per epoch."""
    cfg = {**DEFAULT_CONFIG, **config}
    history = {"loss": [], "train_acc": [], "val_acc": [], "epoch_time": []}
    for epoch in range(1, cfg["epochs"] + 1):
        start = time.perf_counter()
        order = rng.permutation(len(X_train))                    # reshuffle every epoch
        for i in range(0, len(X_train), cfg["batch_size"]):
            idx = order[i:i + cfg["batch_size"]]
            loss, grads = model.loss(X_train[idx], y_train[idx])
            optimizer.update(model.params, grads)
            history["loss"].append(float(loss))
        history["epoch_time"].append(time.perf_counter() - start)
        history["train_acc"].append(accuracy(model, X_train, y_train))
        history["val_acc"].append(accuracy(model, X_val, y_val))
        if epoch % cfg["decay_every"] == 0:
            optimizer.lr *= cfg["lr_decay"]
        if cfg["verbose"]:
            n_iter = int(np.ceil(len(X_train) / cfg["batch_size"]))
            print(f"epoch {epoch:2d}  loss = {np.mean(history['loss'][-n_iter:]):.4f}  "
                  f"train_acc = {history['train_acc'][-1]:.4f}  val_acc = {history['val_acc'][-1]:.4f}  "
                  f"({history['epoch_time'][-1]:.1f}s)")
    return history
