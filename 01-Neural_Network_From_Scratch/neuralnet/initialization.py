"""Weight initialization schemes. Each returns a (n_in, n_out) matrix; biases always start at 0"""
import numpy as np


def zeros(n_in, n_out, rng):
    return np.zeros((n_in, n_out))


def small_random(n_in, n_out, rng):
    return 0.01 * rng.standard_normal((n_in, n_out))


def xavier(n_in, n_out, rng):
    return rng.standard_normal((n_in, n_out)) * np.sqrt(1.0 / n_in)     # suited to Tanh / Sigmoid


def he(n_in, n_out, rng):
    return rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in)     # suited to ReLU


def large(n_in, n_out, rng):
    return 1.0 * rng.standard_normal((n_in, n_out))


INITIALIZERS = {
    "zeros": zeros,
    "small_random": small_random,
    "xavier": xavier,
    "he": he,
    "large": large,
}
