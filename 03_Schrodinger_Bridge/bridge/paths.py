"""Conditional Markov paths and exact time marginals."""
import numpy as np

from .solver import positive_int, probability, validate_kernel


def _prepare(kernel, joint, steps):
    positive_int(steps, "steps")
    k = validate_kernel(kernel)
    q = probability(joint, "joint", k.shape)
    powers = [np.eye(len(k))]
    for _ in range(steps):
        powers.append(powers[-1] @ k)
    if np.any((q > 0) & (powers[-1] == 0)):
        raise ValueError("joint includes unreachable endpoints")
    return k, q, powers


def sample_paths(kernel, joint, steps, size, rng):
    """Return paths and separately drawn endpoint pairs for verification."""
    positive_int(size, "size")
    k, q, powers = _prepare(kernel, joint, steps)
    draws = rng.choice(q.size, size=size, p=q.ravel())
    pairs = np.column_stack(np.unravel_index(draws, q.shape))
    paths = np.empty((size, steps+1), dtype=int)
    paths[:, 0] = pairs[:, 0]
    for t in range(steps):
        weights = k[paths[:, t]] * powers[steps-t-1].T[pairs[:, 1]]
        cdf = weights.cumsum(axis=1)
        cdf /= cdf[:, -1:]
        paths[:, t+1] = (rng.random((size, 1)) >= cdf).sum(axis=1)
    return paths, pairs


def marginals(kernel, joint, steps):
    """Mix P(X_t=x | i,j) = K^t[i,x] K^(T-t)[x,j] / K^T[i,j]."""
    _, q, powers = _prepare(kernel, joint, steps)
    result = np.zeros((steps+1, len(q)))
    for t in range(steps+1):
        for i, j in zip(*np.nonzero(q)):
            weights = powers[t][i] * powers[steps-t][:, j]
            result[t] += q[i, j] * (weights / weights.sum())
    return result


def brownian(seed=7, size=8, intervals=100, x=0., y=2.):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, intervals+1)
    increments = rng.normal(scale=np.sqrt(1/intervals), size=(size, intervals))
    w = np.column_stack([np.zeros(size), increments.cumsum(1)])
    return t, x + (y-x)*t + w - t*w[:, -1:]
