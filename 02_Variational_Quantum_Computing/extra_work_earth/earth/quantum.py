"""n-copy Bloch circuits with a trainable unitary and trainable outcome weights."""
import pennylane as qml
from pennylane import numpy as pnp

from vqc.circuits import bloch_encoding, rotation_layers


def make_earth_circuit(copies, layers):
    """Build the circuit: encode the direction, apply trainable layers, return outcome probabilities."""

    @qml.qnode(qml.device("default.qubit", wires=copies), interface="autograd", diff_method="backprop")
    def circuit(theta, phi, w):
        """Return the 2**copies outcome probabilities for every direction."""
        bloch_encoding(theta, phi, copies)
        rotation_layers(w)
        return qml.probs(wires=range(copies))

    return circuit


def train_earth_circuit(copies, layers, theta, phi, y, rng, steps, lr=0.05):
    """Fit the gates w and outcome weights c with Adam; the score is sum_k c_k p_k."""
    circuit = make_earth_circuit(copies, layers)
    w = pnp.array(rng.uniform(-3.14, 3.14, (layers, copies, 3)), requires_grad=True)
    c = pnp.array(rng.normal(0, 1, 2**copies), requires_grad=True)
    cost = lambda w, c: pnp.mean((circuit(theta, phi, w) @ c - y) ** 2)
    optimizer, losses = qml.AdamOptimizer(lr), []
    for step in range(steps):
        optimizer.stepsize = lr * (1 - step / steps) + 1e-3  # shrink the step to settle at the end
        (w, c), loss = optimizer.step_and_cost(cost, w, c)
        losses.append(float(loss))
    return (lambda t, p: pnp.asarray(circuit(t, p, w) @ c)), losses
