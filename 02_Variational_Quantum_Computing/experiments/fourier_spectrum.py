"""Show which Fourier frequencies each encoding opens for a periodic function on a circle.

Run from the project root:  python -m experiments.fourier_spectrum
"""
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml

from vqc.circuits import product_observable, rotation_layers
from vqc.config import make_rng
from vqc.reporting import save_figure, save_table

GRID = np.arange(32) * 2 * np.pi / 32                     # one full period for the FFT
CASES = {                                                 # name: (parallel encodings, entangle?, readout)
    "1 encoding, Z": (1, False, "Z"),
    "2 parallel, ZZ": (2, False, "ZZ"),
    "2 parallel, ZI (no gate)": (2, False, "ZI"),
    "2 parallel, CNOT then IZ": (2, True, "IZ"),
    "3 parallel, ZZZ": (3, False, "ZZZ"),
}


def circuit_output(u, copies, entangle, word, w):
    """Encode u by RY on each wire, apply trainable gates, and read a Pauli product."""

    @qml.qnode(qml.device("default.qubit", wires=copies))
    def circuit():
        """Run the encoding followed by the trainable block."""
        for j in range(copies):
            qml.RY(u, wires=j)
            qml.Rot(*w[j], wires=j)
        if entangle:
            qml.CNOT(wires=[0, 1])
        return qml.expval(product_observable(word))

    return circuit()


def spectrum(values):
    """Return the magnitude of the real Fourier amplitude at frequencies 0..5."""
    c = np.abs(np.fft.rfft(values)) / len(values)
    c[1:] *= 2                                            # join the +k and -k terms
    return c[:6]


def general_features(copies):
    """Return every density-matrix entry of the encoded circle state (best linear readout)."""

    @qml.qnode(qml.device("default.qubit", wires=copies))
    def circuit():
        """Prepare the parallel encoding only."""
        for j in range(copies):
            qml.RY(GRID, wires=j)
        return qml.state()

    psi = np.asarray(circuit()).real
    return np.einsum("pi,pj->pij", psi, psi).reshape(len(GRID), -1)


def main():
    """Average the spectrum over random gates, then fit a three-frequency target."""
    rng, table = make_rng(), {"spectra": {}, "fit_mse": {}}
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3))
    shown = {}
    for name, (copies, entangle, word) in CASES.items():
        draws = [spectrum(circuit_output(GRID, copies, entangle, word, rng.uniform(-np.pi, np.pi, (copies, 3)))) for _ in range(50)]
        shown[name] = np.mean(draws, axis=0)
        reachable = [k for k in range(6) if np.max(draws, axis=0)[k] > 1e-10]
        table["spectra"][name] = {"mean_amplitude": shown[name].tolist(), "frequencies": reachable}
        print(f"{name:26s} frequencies {reachable}")
    bars = np.array(list(shown.values()))
    left.imshow(np.where(bars > 1e-10, bars, np.nan), cmap="Blues", vmin=-0.1, vmax=0.6, aspect="auto")
    for (i, k), value in np.ndenumerate(bars):
        left.text(k, i, f"{value:.2f}" if value > 1e-10 else "0", ha="center", va="center", fontsize=8,
                  color="white" if value > 0.4 else "black")
    left.set_yticks(range(len(shown)), shown)
    left.set(xlabel="frequency (cycles per turn)", title="Mean amplitude over 50 random settings")
    left.grid(False)

    target = 0.1 + 0.4 * np.cos(GRID) + 0.3 * np.cos(2 * GRID) + 0.15 * np.cos(3 * GRID)
    right.plot(GRID, target, color="0.2", lw=4, alpha=0.3, label="target (frequencies 0-3)")
    for copies, color in [(1, "#eb6834"), (2, "#2a78d6"), (3, "#1baf7a")]:
        F = general_features(copies)
        fit = F @ np.linalg.lstsq(F, target, rcond=1e-10)[0]
        table["fit_mse"][copies] = float(np.mean((fit - target) ** 2))
        right.plot(GRID, fit, color=color, label=f"{copies} encoding{'s' if copies > 1 else ''}")
    right.set(xlabel="input u (radians)", title="Best fit with n parallel encodings")
    right.legend(fontsize=7)
    print(table["fit_mse"])
    save_figure(fig, "fourier_spectrum")
    save_table("fourier_spectrum", table)


if __name__ == "__main__":
    main()
