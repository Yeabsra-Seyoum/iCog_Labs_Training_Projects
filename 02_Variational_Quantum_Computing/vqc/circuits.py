"""Encodings, trainable circuits and measurements built with PennyLane."""
import numpy as np
import pennylane as qml

PAULI = {"X": qml.X, "Y": qml.Y, "Z": qml.Z}


def angle_encoding(theta, phi):
    """Encode theta on wire 0 and phi on wire 1 with separate Y rotations."""
    qml.RY(theta, wires=0)
    qml.RY(phi, wires=1)


def bloch_encoding(theta, phi, copies=1):
    """Prepare the same direction as a Bloch vector on every wire."""
    for j in range(copies):
        qml.RY(theta, wires=j)                            # polar angle
        qml.RZ(phi, wires=j)                              # azimuth becomes the relative phase


def rotation_layers(weights):
    """Apply L layers of general one-qubit rotations joined by a ring of CNOTs; shape (L, n, 3)."""
    n = weights.shape[1]
    for layer in weights:
        for j in range(n):
            qml.Rot(layer[j, 0], layer[j, 1], layer[j, 2], wires=j)
        if n > 1:
            for j in range(n if n > 2 else 1):            # two wires need only one CNOT
                qml.CNOT(wires=[j, (j + 1) % n])


def product_observable(word):
    """Turn a word such as 'XZ' into a Pauli product, skipping identities."""
    factors = [PAULI[p](j) for j, p in enumerate(word) if p != "I"]
    return qml.prod(*factors) if len(factors) > 1 else factors[0]


def _device(wires):
    """Return an ideal state-vector simulator."""
    return qml.device("default.qubit", wires=wires)


@qml.qnode(_device(2))
def model_a(theta, phi, w):
    """Model A: separate angles, RY(w) on wire 0, joint ZZ readout = cos(theta+w) cos(phi)."""
    angle_encoding(theta, phi)
    qml.RY(w[0], wires=0)
    return qml.expval(product_observable("ZZ"))


@qml.qnode(_device(1))
def model_b(theta, phi, w):
    """Model B: one Bloch copy, RY(w), Z readout = z cos(w) - x sin(w)."""
    bloch_encoding(theta, phi)
    qml.RY(w[0], wires=0)
    return qml.expval(qml.Z(0))


@qml.qnode(_device(2))
def model_c(theta, phi, w):
    """Model C: two Bloch copies, RY(w) on wire 0, joint ZZ readout = z (z cos(w) - x sin(w))."""
    bloch_encoding(theta, phi, copies=2)
    qml.RY(w[0], wires=0)
    return qml.expval(product_observable("ZZ"))


@qml.qnode(_device(2))
def model_c_local(theta, phi, w):
    """Readout control: model C but only wire 0 is measured, so the second copy is wasted."""
    bloch_encoding(theta, phi, copies=2)
    qml.RY(w[0], wires=0)
    return qml.expval(qml.Z(0))


MODELS = {"A": model_a, "B": model_b, "C": model_c, "C-local": model_c_local}
LABELS = {
    "A": "A: separate angles, ZZ",
    "B": "B: one Bloch copy, Z",
    "C": "C: two Bloch copies, ZZ",
    "C-local": "C-local: two copies, Z on wire 1 only",
}


def make_layered_model(copies, layers, word):
    """Build a Bloch-encoded VQC with `layers` rotation layers and a Pauli-product readout."""

    @qml.qnode(_device(copies))
    def model(theta, phi, w):
        """Return the expected score; w holds layers*copies*3 angles, optionally batched."""
        bloch_encoding(theta, phi, copies)
        rotation_layers(w.reshape(layers, copies, 3, *w.shape[1:]))
        return qml.expval(product_observable(word))

    return model


def fixed_readout(theta, phi, word):
    """Measure a fixed Pauli product on len(word) Bloch copies without training."""

    @qml.qnode(_device(len(word)))
    def circuit():
        """Prepare the copies and return the product expectation."""
        bloch_encoding(theta, phi, len(word))
        return qml.expval(product_observable(word))

    return circuit()


def encoded_state(theta, phi, copies):
    """Return the encoded state vectors, shape (points, 2**copies)."""

    @qml.qnode(_device(copies))
    def circuit():
        """Prepare the copies and return the full state."""
        bloch_encoding(theta, phi, copies)
        return qml.state()

    return np.asarray(circuit())


def all_linear_features(theta, phi, copies):
    """Return every entry of the density matrix: all that any linear readout can use."""
    psi = encoded_state(theta, phi, copies)
    rho = np.einsum("pi,pj->pij", psi, psi.conj()).reshape(len(psi), -1)
    return np.concatenate([rho.real, rho.imag], axis=1)
