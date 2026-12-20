"""Loss functions on the scores S (N, C). Each returns (loss, dS)."""
import numpy as np


def softmax(S):
    S = S - S.max(axis=1, keepdims=True)            # numerical stability, same probabilities
    E = np.exp(S)
    return E / E.sum(axis=1, keepdims=True)


def softmax_cross_entropy(S, y):
    N = S.shape[0]
    P = softmax(S)
    loss = -np.log(P[np.arange(N), y] + 1e-12).mean()
    dS = P.copy()
    dS[np.arange(N), y] -= 1                        # dL/dS = P - one_hot(y)  and Wnew = Wold - lr * dL/dS
    return loss, dS / N


def svm_hinge(S, y, margin=1.0):
    N = S.shape[0]
    correct = S[np.arange(N), y][:, None]
    margins = np.maximum(0, S - correct + margin)
    margins[np.arange(N), y] = 0
    loss = margins.sum() / N
    dS = (margins > 0).astype(S.dtype)
    dS[np.arange(N), y] = -dS.sum(axis=1)           # minus the count of positive margins for the correct class
    return loss, dS / N


def l2_penalty(params, lam):
    """R = (λ/2) Σ W² over weights only (not biases); its gradient is λW."""
    weights = {k: v for k, v in params.items() if k.startswith("W")}
    loss = 0.5 * lam * sum(np.sum(W ** 2) for W in weights.values())
    grads = {k: lam * W for k, W in weights.items()}
    return loss, grads


LOSSES = {
    "softmax": softmax_cross_entropy,
    "svm": svm_hinge,
}
