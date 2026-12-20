"""NumPy version of sklearn's SGDClassifier, used in the preprocessing comparison"""
import numpy as np


class SGDClassifier:
    """One-vs-rest logistic regression trained with plain SGD, one sample per step (like sklearn's loss='log_loss')."""
    def __init__(self, loss="log_loss", learning_rate="constant", eta0=0.01, max_iter=5,
                 tol=None, alpha=1e-4, random_state=None):
        assert loss == "log_loss" and learning_rate == "constant", "only log_loss with a constant lr is implemented"
        self.eta0, self.max_iter, self.alpha, self.random_state = eta0, max_iter, alpha, random_state

    def fit(self, X, y):
        r = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y)
        T = (y[:, None] == self.classes_).astype(np.float64)     # one binary target (0/1) per class
        W = np.zeros((X.shape[1], len(self.classes_)))
        b = np.zeros(len(self.classes_))
        lr = self.eta0
        for _ in range(self.max_iter):                           # one epoch = one pass over shuffled data
            for i in r.permutation(len(X)):
                s = np.clip(X[i] @ W + b, -500, 500)             # scores, clipped so exp() cannot overflow
                g = 1.0 / (1.0 + np.exp(-s)) - T[i]              # d(log loss)/d(score) = sigmoid(s) - target
                W *= 1.0 - lr * self.alpha                       # L2 penalty (weight decay), not on the bias
                W -= lr * np.outer(X[i], g)
                b -= lr * g
        self.coef_, self.intercept_ = W.T, b
        return self

    def decision_function(self, X):
        return X @ self.coef_.T + self.intercept_

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]

    def score(self, X, y):
        return np.mean(self.predict(X) == y)
