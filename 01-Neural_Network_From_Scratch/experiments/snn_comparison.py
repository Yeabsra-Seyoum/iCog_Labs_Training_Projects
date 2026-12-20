"""12 - Spiking neural networks: study and comparison with the ANN

The goal is not to train an SNN but to connect each SNN idea to the matching part of the MLP.
Everything is NumPy (neuralnet/snn.py); no snnTorch or PyTorch.

12.1 Spike encoding: rate, latency and delta coding of one digit / one signal.
12.2 The LIF neuron: membrane traces for several β, reset by subtraction vs to zero,
     and β = e^(-Δt/τ) (exact) vs 1 - Δt/τ (forward Euler).
12.3 A feedforward SNN: a ReLU MLP trained with backprop is converted into a spiking network
     (integrate-and-fire neurons, data-based weight normalization) and run for T time steps.
     Accuracy approaches the ANN's as T grows; spikes stay sparse.
12.4 Surrogate gradients: the step function's derivative is 0 almost everywhere;
     the fast-sigmoid surrogate 1 / (1 + k|U - U_thr|)² replaces it in the backward pass.
Validation data only: the test set was used once in task 11.

Run from the project root:  python -m experiments.snn_comparison
(about 2 minutes)
"""
import matplotlib.pyplot as plt
import numpy as np

from neuralnet.config import make_rng
from neuralnet.data import load_splits
from neuralnet.evaluation import accuracy, save_table
from neuralnet.models import MLP
from neuralnet.optimizers import Nesterov
from neuralnet.plotting import save_figure
from neuralnet.snn import (beta_euler, beta_exact, convert_to_snn, delta_encode, fast_sigmoid_grad,
                           heaviside, latency_encode, lif_simulate, rate_encode, snn_run)
from neuralnet.training import train

ARCHITECTURE = [784, 256, 128, 10]                               # the task 7 network
CONFIG = {"epochs": 10, "batch_size": 128}
N_EVAL = 2000                                                    # validation images simulated
T_MAX = 200
CHECKPOINTS = [1, 2, 5, 10, 20, 50, 100, 200]
BETAS = [1.0, 0.99, 0.95, 0.9]


def plot_encodings(x, rng, T=100):
    rate = rate_encode(x, T, rng)
    latency = latency_encode(x, T)
    t = np.linspace(0, 4 * np.pi, 200)
    signal = np.sin(t) + 0.3 * np.sin(3 * t)
    delta = delta_encode(signal, threshold=0.05)

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    axes[0, 0].imshow(x.reshape(28, 28), cmap="gray"); axes[0, 0].set_title("input digit (scaled to [0, 1])")
    axes[0, 1].imshow(rate.sum(0).reshape(28, 28), cmap="gray")
    axes[0, 1].set_title(f"rate coding: spike count over {T} steps")
    axes[0, 2].imshow(np.where(latency.any(0), latency.argmax(0), np.nan).reshape(28, 28), cmap="viridis_r")
    axes[0, 2].set_title("latency coding: time of first spike\n(bright pixels fire early)")
    for ax in axes[0]:
        ax.axis("off")
    lit = np.flatnonzero(x > 0.01)
    lit = lit[np.argsort(-x[lit])]                               # lit pixels, brightest first
    active = lit[np.linspace(0, len(lit) - 1, 60).astype(int)]   # 60 of them across all intensities
    ts, ns = np.nonzero(rate[:, active].T)
    axes[1, 0].scatter(ns, ts, s=2, c="k")
    axes[1, 0].set(title="rate coding raster (60 pixels, bright → dim)", xlabel="time step", ylabel="pixel")
    ts, ns = np.nonzero(latency[:, active].T)
    axes[1, 1].scatter(ns, ts, s=6, c="k")
    axes[1, 1].set(title="latency coding raster: one spike per pixel", xlabel="time step", ylabel="pixel",
                   xlim=(0, T))
    axes[1, 2].plot(signal, color="C0", label="input signal")
    axes[1, 2].vlines(np.flatnonzero(delta > 0), 1.4, 1.7, color="C2", label="+ spike (rise)")
    axes[1, 2].vlines(np.flatnonzero(delta < 0), -1.7, -1.4, color="C3", label="− spike (fall)")
    axes[1, 2].set(title="delta modulation: spikes only on change", xlabel="time step")
    axes[1, 2].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    return fig, {"rate_spikes_per_step": float(rate.sum() / T), "latency_spikes_total": float(latency.sum()),
                 "delta_events": int(np.abs(delta).sum()), "delta_steps": len(signal)}


def plot_lif():
    T = 100
    current = np.zeros(T); current[10:70] = 0.15                 # a step of input current
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for beta in [0.99, 0.9, 0.8]:
        U, S = lif_simulate(current, beta)
        axes[0].plot(U, label=f"β = {beta} ({int(S.sum())} spikes)")
    axes[0].axhline(1.0, ls="--", c="gray", lw=1)
    axes[0].set(title="LIF membrane U[t], step input 0.15\n(larger β: longer memory, more spikes)",
                xlabel="time step", ylabel="membrane potential")
    axes[0].legend(fontsize=8)

    current2 = np.full(T, 0.35)
    for reset in ["subtract", "zero"]:
        U, S = lif_simulate(current2, 0.95, reset=reset)
        axes[1].plot(U, label=f"reset {'by subtraction' if reset == 'subtract' else 'to zero'} "
                              f"({int(S.sum())} spikes)")
    axes[1].axhline(1.0, ls="--", c="gray", lw=1)
    axes[1].set(title="Reset mechanisms, constant input 0.35, β = 0.95", xlabel="time step")
    axes[1].legend(fontsize=8)

    ratio = np.linspace(0.01, 1.0, 100)                          # Δt / τ
    axes[2].plot(ratio, beta_exact(ratio, 1.0), label="exact  β = e^(−Δt/τ)")
    axes[2].plot(ratio, beta_euler(ratio, 1.0), "--", label="Euler  β ≈ 1 − Δt/τ")
    axes[2].set(title="Decay per step from the RC circuit", xlabel="Δt / τ", ylabel="β")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_surrogate():
    u = np.linspace(-0.5, 2.5, 600)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(u, heaviside(u), label="spike S = H(U − U_thr)")
    axes[0].set(title="Forward pass: hard threshold", xlabel="membrane potential U", ylabel="S")
    axes[0].legend(fontsize=8)
    axes[1].plot(u, np.zeros_like(u), label="true dS/dU (0, ∞ at U_thr)", c="gray")
    axes[1].annotate("", xy=(1, 1.05), xytext=(1, 0), arrowprops=dict(arrowstyle="->", color="gray"))
    for k in [5, 25]:
        axes[1].plot(u, fast_sigmoid_grad(u, k=k), label=f"fast-sigmoid surrogate, k = {k}")
    axes[1].set(title="Backward pass: surrogate gradient", xlabel="membrane potential U", ylabel="dS/dU")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return fig


def synaptic_ops(rates, input_rate, T):
    """Accumulate operations per image: every spike is sent to every neuron of the next layer.
    The ANN instead does n_in·n_out multiply-accumulates per layer, once."""
    sizes = ARCHITECTURE
    in_rates = [input_rate] + rates
    sops = T * sum(r * n_in * n_out for r, n_in, n_out in zip(in_rates, sizes[:-1], sizes[1:]))  # SNN operations, firing rates
    macs = sum(n_in * n_out for n_in, n_out in zip(sizes[:-1], sizes[1:]))
    return float(sops), int(macs)


def main():
    rng = make_rng()
    X_train, X_val, _, y_train, y_val, _ = load_splits()
    X_tr, X_va = (X_train / 255.0).astype(np.float32), (X_val / 255.0).astype(np.float32)   # [0, 1] for spikes

    fig, enc = plot_encodings(X_va[0], rng)
    save_figure(fig, "snn_encodings")
    print(f"encodings of one digit: rate {enc['rate_spikes_per_step']:.0f} spikes/step, "
          f"latency {enc['latency_spikes_total']:.0f} spikes in total, "
          f"delta {enc['delta_events']} events in {enc['delta_steps']} steps")
    save_figure(plot_lif(), "snn_lif_neuron")
    for dt_tau in [0.01, 0.1, 0.5]:
        print(f"Δt/τ = {dt_tau:<5}  exact β = {beta_exact(dt_tau, 1):.4f}   Euler β = {beta_euler(dt_tau, 1):.4f}")
    save_figure(plot_surrogate(), "snn_surrogate_gradient")

    print("\n--- ANN: ReLU MLP on [0, 1] inputs ---")
    model = MLP(ARCHITECTURE, activation="relu", init="he", loss="softmax", lam=1e-4, rng=rng)
    train(model, Nesterov(lr=0.05), CONFIG, X_tr, y_train, X_va, y_val, rng)
    X_eval, y_eval = X_va[:N_EVAL], y_val[:N_EVAL]
    ann_acc = accuracy(model, X_eval, y_eval)
    print(f"ANN accuracy on {N_EVAL} validation images: {ann_acc:.4f}")

    n_layers = model.n_layers
    snn = convert_to_snn(model, X_tr[:10000])

    results = {}
    for encoding in ["rate", "direct"]:
        preds, rates = snn_run(snn, n_layers, X_eval, T_MAX, make_rng(), encoding=encoding, checkpoints=CHECKPOINTS)
        accs = {T: float((preds[T] == y_eval).mean()) for T in CHECKPOINTS}
        results[encoding] = {"accuracy_vs_T": accs, "hidden_spike_rates": rates}
        print(f"\nSNN, {encoding} input: " + "  ".join(f"T={T}: {a:.3f}" for T, a in accs.items()))
        print("  hidden spike rate (spikes per neuron per step): " + ", ".join(f"{r:.3f}" for r in rates))

    sops, macs = synaptic_ops(results["rate"]["hidden_spike_rates"], float(X_eval.mean()), T_MAX)
    results["rate"]["synaptic_ops_T200"], results["ann_macs"] = sops, macs
    for T in [20, 50, 100]:
        s, _ = synaptic_ops(results["rate"]["hidden_spike_rates"], float(X_eval.mean()), T)
        results["rate"][f"synaptic_ops_T{T}"] = s
        print(f"T={T:<4d} SNN accumulates per image ≈ {s:,.0f}   vs ANN multiply-accumulates {macs:,}")

    leak = {}
    for beta in BETAS:
        preds, _ = snn_run(snn, n_layers, X_eval, 100, make_rng(), encoding="rate", beta=beta)
        leak[beta] = float((preds[100] == y_eval).mean())
    print("\nleak (rate input, T=100): " + "  ".join(f"β={b}: {a:.3f}" for b, a in leak.items()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for encoding, r in results.items():
        if encoding in ("rate", "direct"):
            ax1.plot(CHECKPOINTS, list(r["accuracy_vs_T"].values()), marker="o", label=f"SNN, {encoding} input")
    ax1.axhline(ann_acc, ls="--", c="gray", label=f"ANN ({ann_acc:.1%})")
    ax1.set(xscale="log", xlabel="time steps T", ylabel="validation accuracy",
            title="Converted SNN: accuracy vs simulation time")
    ax1.legend(fontsize=8)
    ax2.plot(BETAS, list(leak.values()), marker="o")
    ax2.set(xlabel="β (1 = no leak)", ylabel="validation accuracy", title="Effect of membrane leak (rate, T=100)")
    ax2.axhline(ann_acc, ls="--", c="gray", label=f"ANN ({ann_acc:.1%})")
    ax2.set_ylim(0.90, 1.0)
    ax2.legend(fontsize=8)
    ax2.invert_xaxis()
    fig.tight_layout()
    save_figure(fig, "snn_conversion")

    save_table("snn_comparison", {"ann_accuracy": ann_acc, "n_eval": N_EVAL, "encodings": enc,
                                  "conversion": results, "leak_T100": leak})


if __name__ == "__main__":
    main()
