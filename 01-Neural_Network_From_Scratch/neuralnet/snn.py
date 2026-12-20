"""Spiking neural network building blocks in NumPy, for the ANN vs SNN comparison (task 12)

Nothing here is trained with spikes. The functions illustrate the ideas of the snnTorch tutorials
(spike encoding, the LIF neuron, a feedforward SNN, surrogate gradients) and convert a trained ReLU MLP into a spiking
network, so the two can be compared on the same data.
"""
import numpy as np


# ---------- 12.1 spike encoding (inputs in [0, 1]) ----------

def rate_encode(x, T, rng):
    """Rate coding: at every step each pixel spikes with probability equal to its intensity.
    Returns (T, *x.shape) of 0/1. Information is in the spike count."""
    return (rng.random((T, *x.shape)) < x).astype(np.float32)


def latency_encode(x, T, threshold=0.01):
    """Latency coding (linear form): brighter pixels fire earlier, each pixel at most once.
    Pixel x fires at step round((1 - x)·(T - 1)); pixels below the threshold never fire."""
    spikes = np.zeros((T, *x.shape), dtype=np.float32)
    t_fire = np.round((1 - x) * (T - 1)).astype(int)
    idx = np.nonzero(x > threshold)
    spikes[(t_fire[idx], *idx)] = 1
    return spikes


def delta_encode(signal, threshold):
    """Delta modulation: +1 when the input rises by more than the threshold since the last step,
    -1 when it falls by more than the threshold, 0 otherwise."""
    d = np.diff(signal, prepend=signal[0])
    return (d > threshold).astype(int) - (d < -threshold).astype(int)


# ---------- 12.2 the LIF neuron ----------

def beta_exact(dt, tau):
    """Decay over one step, from the RC circuit: U(t + Δt) = U(t)·e^(-Δt/τ) with no input."""
    return np.exp(-dt / tau)


def beta_euler(dt, tau):
    """Forward-Euler approximation of the same decay: β ≈ 1 - Δt/τ."""
    return 1 - dt / tau


def lif_simulate(current, beta, threshold=1.0, reset="subtract"):
    """One LIF neuron, U[t+1] = β·U[t] + I[t+1] - S[t]·U_thr with S[t] = 1 if U[t] > U_thr.
    Each step: leak and integrate, spike if above threshold, then reset (by subtraction, or to zero)
    in the same step. Returns the membrane potential (after reset) and the spikes over time."""
    U, u, s = np.zeros(len(current)), 0.0, 0.0
    S = np.zeros(len(current))
    for t, i in enumerate(current):
        u = beta * u + i
        s = float(u > threshold)
        if s:
            u = u - threshold if reset == "subtract" else 0.0
        U[t], S[t] = u, s
    return U, S


# ---------- 12.4 surrogate gradients ----------

def heaviside(u, threshold=1.0):
    return (u > threshold).astype(float)


def fast_sigmoid_grad(u, threshold=1.0, k=25.0):
    """Surrogate for dS/dU used in the backward pass: 1 / (1 + k·|U - U_thr|)²."""
    return 1.0 / (1.0 + k * np.abs(u - threshold)) ** 2


# ---------- 12.3 a feedforward SNN: ANN → SNN conversion ----------

def convert_to_snn(model, X_norm, percentile=99.9):
    """Data-based weight normalization (Diehl et al. 2015): scale each hidden layer so that its
    large activations (the percentile over X_norm) correspond to a firing rate of about 1 spike per step.
    The output layer is not normalized: it only integrates, its scores are read at the end.
    model: a trained ReLU MLP (neuralnet.models.MLP); its hidden_activations() give the ReLU outputs."""
    params, n_layers = model.params, model.n_layers
    scales = [1.0] + [float(np.percentile(h, percentile)) for h in model.hidden_activations(X_norm)]
    snn = {}
    for i in range(1, n_layers + 1):
        prev, cur = scales[i - 1], (scales[i] if i < n_layers else 1.0)
        snn[f"W{i}"] = (params[f"W{i}"] * prev / cur).astype(np.float32)
        snn[f"b{i}"] = (params[f"b{i}"] / cur).astype(np.float32)
    return snn


def snn_run(snn, n_layers, X, T, rng, encoding="rate", beta=1.0, threshold=1.0, checkpoints=()):
    """Simulate the converted network for T steps.

    Hidden layers are (leaky) integrate-and-fire neurons with reset by subtraction:
        U ← β·U + W·s_in + b ;  s = 1 if U ≥ U_thr ;  U ← U - s·U_thr.
    The output layer integrates without spiking; the prediction is the argmax of its potential.
    encoding: "rate" (Bernoulli spikes from pixel intensities) or "direct" (the pixels as constant current).
    Returns {T_checkpoint: predictions} and the average spike rate of every hidden layer.
    """
    N = len(X)
    U = [np.zeros((N, snn[f"W{i}"].shape[1]), dtype=np.float32) for i in range(1, n_layers + 1)]
    spike_counts = [0.0] * (n_layers - 1)
    preds, checkpoints = {}, set(checkpoints) | {T}
    for t in range(1, T + 1):
        s = (rng.random(X.shape) < X).astype(np.float32) if encoding == "rate" else X
        for i in range(1, n_layers):
            U[i - 1] = beta * U[i - 1] + s @ snn[f"W{i}"] + snn[f"b{i}"]
            s = (U[i - 1] >= threshold).astype(np.float32)
            U[i - 1] -= s * threshold
            spike_counts[i - 1] += s.mean()
        U[-1] += s @ snn[f"W{n_layers}"] + snn[f"b{n_layers}"]
        if t in checkpoints:
            preds[t] = U[-1].argmax(axis=1)
    rates = [c / T for c in spike_counts]                        # spikes per neuron per step
    return preds, rates
