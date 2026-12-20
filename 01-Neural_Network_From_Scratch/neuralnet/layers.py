"""Layer building blocks. Each forward returns (output, cache); each backward takes (dout, cache)"""
import numpy as np


def affine_forward(X, W, b):
    return X @ W + b, (X, W)


def affine_backward(dout, cache):
    X, W = cache
    return dout @ W.T, X.T @ dout, dout.sum(axis=0)              # dX, dW, db


def relu_forward(z):
    return np.maximum(0, z), z


def relu_backward(dout, z):
    return dout * (z > 0)


def sigmoid_forward(z):
    a = 1.0 / (1.0 + np.exp(-z))
    return a, a


def sigmoid_backward(dout, a):
    return dout * a * (1 - a)


def tanh_forward(z):
    a = np.tanh(z)
    return a, a


def tanh_backward(dout, a):
    return dout * (1 - a ** 2)


ACTIVATIONS = {
    "relu": (relu_forward, relu_backward),
    "sigmoid": (sigmoid_forward, sigmoid_backward),
    "tanh": (tanh_forward, tanh_backward),
}
