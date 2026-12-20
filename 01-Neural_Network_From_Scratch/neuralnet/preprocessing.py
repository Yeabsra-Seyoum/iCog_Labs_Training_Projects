"""Input preprocessing. All statistics come from the training set only"""
import numpy as np


class StandardScaler:
    """x' = (x - mean) / std, per feature, with statistics learned in fit()."""
    def __init__(self, with_mean=True, with_std=True):
        self.with_mean, self.with_std = with_mean, with_std

    def fit(self, X):
        self.mean_ = X.mean(axis=0) if self.with_mean else np.zeros(X.shape[1])
        if self.with_std:
            std = X.std(axis=0)
            self.scale_ = np.where(std > 0, std, 1.0)           # always-black pixels: avoid dividing by 0
        else:
            self.scale_ = np.ones(X.shape[1])
        return self

    def transform(self, X):
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def fit_preprocess(X_train, mode="standardize"):
    """Per-pixel mean, and one global std ("standardize") or no scaling ("center")."""
    mu = X_train.mean(axis=0)
    sigma = X_train.std() if mode == "standardize" else 1.0     # global std is robust on MNIST
    return mu, sigma


def apply_preprocess(X, mu, sigma):
    return ((X - mu) / (sigma + 1e-8)).astype(np.float32)


def input_variants(X_train, X_val):
    """The input versions compared in the preprocessing experiment, as (train, val) pairs."""
    scaler = StandardScaler().fit(X_train)                       # center + per-pixel std
    centerer = StandardScaler(with_std=False).fit(X_train)       # center only
    mu, sigma = fit_preprocess(X_train)                          # center + one global std
    return {
        "raw [0,255]":         (X_train,                       X_val),
        "scaled [0,1]":        (X_train / 255.0,               X_val / 255.0),
        "centered":            (centerer.transform(X_train),   centerer.transform(X_val)),
        "centered+normed":     (scaler.transform(X_train),     scaler.transform(X_val)),
        "centered+global std": (apply_preprocess(X_train, mu, sigma), apply_preprocess(X_val, mu, sigma)),
    }
