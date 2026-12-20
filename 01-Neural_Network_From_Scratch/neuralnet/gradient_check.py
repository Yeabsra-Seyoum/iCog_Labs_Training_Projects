"""Numerical gradient check with centered differences"""
import numpy as np


def numerical_grad(f, theta, h=1e-5):
    grad = np.zeros_like(theta)
    it = np.nditer(theta, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = theta[i]
        theta[i] = old + h
        fp = f()
        theta[i] = old - h
        fm = f()
        theta[i] = old
        grad[i] = (fp - fm) / (2 * h)
    return grad


def relative_error(g_analytic, g_numeric):
    return np.abs(g_analytic - g_numeric) / np.maximum(np.abs(g_analytic) + np.abs(g_numeric), 1e-8)


def check_model_gradients(model, X, y, h=1e-5):
    """Max relative error per parameter. Use a tiny float64 model and λ > 0."""
    _, grads = model.loss(X, y)
    errors = {}
    for k, theta in model.params.items():
        g_num = numerical_grad(lambda: model.loss(X, y)[0], theta, h)
        errors[k] = float(relative_error(grads[k], g_num).max())
    return errors
