"""Losses, the parameter-shift rule and full-batch gradient descent."""
import numpy as np

from vqc.config import LR, STEPS


def mse(prediction, y):
    """Mean squared error for regression."""
    return float(np.mean((prediction - y) ** 2))


def mse_slope(prediction, y):
    """Derivative of the squared error with respect to each prediction."""
    return 2 * (prediction - y)


def bce(score, y, eps=1e-6):
    """Binary cross-entropy with class probability p = (1 + score) / 2."""
    p = np.clip((1 + score) / 2, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def bce_slope(score, y, eps=1e-6):
    """Derivative of the binary cross-entropy with respect to each score."""
    raw = (1 + score) / 2
    p = np.clip(raw, eps, 1 - eps)
    return np.where((raw > eps) & (raw < 1 - eps), (p - y) / (2 * p * (1 - p)), 0.0)


def predict_and_shift(model, theta, phi, w):
    """Return predictions and their exact parameter-shift gradients from one batched circuit call."""
    n, k = len(theta), len(w)
    shifts = np.vstack([np.zeros(k), np.eye(k), -np.eye(k)]) * np.pi / 2  # original, +pi/2, -pi/2
    weights = np.repeat((w + shifts).T, n, axis=1)        # one weight column per (shift, point)
    scores = np.asarray(model(np.tile(theta, 2 * k + 1), np.tile(phi, 2 * k + 1), weights)).reshape(2 * k + 1, n)
    return scores[0], (scores[1:k + 1] - scores[k + 1:]) / 2


def train(model, w0, train_set, test_set, lr=LR, steps=STEPS, loss=mse, slope=mse_slope, curves=True):
    """Run full-batch gradient descent; with curves=False only the final losses are recorded."""
    theta, phi, y = train_set
    w = np.array(w0, float)
    history = {"train": [], "test": [], "w": []}
    for step in range(steps + 1):
        prediction, jacobian = predict_and_shift(model, theta, phi, w)
        if curves or step == steps:
            history["train"].append(loss(prediction, y))
            history["test"].append(loss(model(test_set[0], test_set[1], w), test_set[2]))
            history["w"].append(w.tolist())
        if step < steps:
            w = w - lr * jacobian @ slope(prediction, y) / len(y)  # chain rule, then update
    return w, history


def best_linear_fit(features, y, test_features, y_test):
    """Least-squares optimum over all linear readouts: the representational floor (test MSE)."""
    coefficients = np.linalg.lstsq(features, y, rcond=1e-10)[0]
    return mse(test_features @ coefficients, y_test)
