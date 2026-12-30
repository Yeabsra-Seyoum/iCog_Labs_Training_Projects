"""Finite-state Schrödinger bridges with a transportation feasibility check."""
from collections import deque
from dataclasses import dataclass

import numpy as np


def positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def probability(values, name, shape=None):
    a = np.asarray(values)
    if a.dtype.kind not in "fiu" or not a.size or (shape and a.shape != shape):
        raise ValueError(f"Invalid {name} shape or type, expected {shape} real values")
    a = a.astype(float)
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative")
    if abs(a.sum() - 1) > 1e-12:
        raise ValueError(f"{name} must sum to one")
    return a


def validate_kernel(kernel):
    k = np.asarray(kernel)
    if k.ndim != 2 or k.shape[0] != k.shape[1] or not k.size:
        raise ValueError("kernel must be a nonempty square matrix")
    return np.stack([probability(row, "kernel row") for row in k])


def reference_joint(kernel, initial, steps):
    positive_int(steps, "steps")
    k = validate_kernel(kernel)
    u = probability(initial, "initial", (len(k),))
    joint = u[:, None] * np.linalg.matrix_power(k, steps)
    # Boolean powers distinguish structural zeros from float64 underflow.
    reachable = (u[:, None] > 0) & np.linalg.matrix_power(k > 0, steps)
    if np.any(reachable & (joint == 0)):
        raise FloatingPointError("reference mass underflow on a reachable pair")
    return joint


def errors(joint, initial, terminal):
    return (float(np.max(abs(joint.sum(1) - initial))),
            float(np.max(abs(joint.sum(0) - terminal))))


def residual(joint, initial, terminal):
    return max(errors(joint, initial, terminal))


def support_failure(mask, u, v):
    """Return a witness if the supported pairs cannot transport one unit."""
    n = len(u)
    for j, demand in enumerate(v):
        supply = u[mask[:, j]].sum()
        if demand > supply + 1e-12 or (demand > 0 and supply == 0):
            return f"state {j} needs {demand:g}, at most {supply:g} reachable"
    if np.any((u > 0) & ~mask[:, v > 0].any(axis=1)):
        return "positive start has no supported destination"

    # Edmonds–Karp. Reverse edges let later augmentations reroute earlier ones.
    source, sink = 2*n, 2*n+1
    capacity = np.zeros((sink+1, sink+1))
    capacity[source, :n] = u
    capacity[:n, n:2*n] = mask
    capacity[n:2*n, sink] = v
    while True:
        parent = {source: source}
        queue = deque([source])
        while queue and sink not in parent:
            i = queue.popleft()
            for j in np.flatnonzero(capacity[i] > 0):
                if j not in parent:
                    parent[j] = i
                    queue.append(j)
        if sink not in parent:
            missing = capacity[source].sum()
            return f"maximum flow {1-missing:g} < 1" if missing > 1e-12 else ""
        edges = []
        j = sink
        while j != source:
            edges.append((parent[j], j))
            j = parent[j]
        amount = min(capacity[i, j] for i, j in edges)
        for i, j in edges:
            capacity[i, j] -= amount
            capacity[j, i] += amount


@dataclass
class Fit:
    joint: np.ndarray | None
    history: list[float]
    status: str
    reason: str = ""


def fit_joint(reference, initial, terminal, tol=1e-6, cap=200):
    """Scale rows then columns. Only a converged fit is ready for sampling."""
    positive_int(cap, "cap")
    if not isinstance(tol, (float, int, np.floating, np.integer)) or isinstance(tol, bool) or not 0 < tol < np.inf:
        raise ValueError("tol must be positive and finite")
    u = probability(initial, "initial")
    if u.ndim != 1:
        raise ValueError("initial must be a vector")
    v = probability(terminal, "terminal", u.shape)
    q = probability(reference, "reference", (len(u), len(u)))
    reason = support_failure(q > 0, u, v)
    if reason:
        return Fit(None, [], "infeasible", reason)
    q[u == 0] = 0
    q[:, v == 0] = 0
    history = []
    for _ in range(cap):
        for table, target in ((q, u), (q.T, v)):
            sums = table.sum(1, keepdims=True)
            if np.any((sums[:, 0] == 0) & (target > 0)):
                raise FloatingPointError("lost positive support during scaling")
            # Normalize before multiplying to avoid large scaling factors.
            np.divide(table, sums, out=table, where=sums > 0)
            table *= target[:, None]
        history.append(residual(q, u, v))
        if history[-1] <= tol:
            return Fit(q, history, "converged")
    return Fit(q, history, "iteration_cap", "tolerance unmet")


def solve(kernel, initial, terminal, steps, tol=1e-6, cap=200):
    return fit_joint(reference_joint(kernel, initial, steps), initial, terminal, tol, cap)
