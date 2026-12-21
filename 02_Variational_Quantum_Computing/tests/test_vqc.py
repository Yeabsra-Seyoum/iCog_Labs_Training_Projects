"""Checks that the circuits, harmonics and gradients match the hand derivations."""
import numpy as np
import pytest

from vqc import circuits as c
from vqc.config import make_rng
from vqc.harmonics import degree_power, quadrature, real_harmonics
from vqc.sphere import DEGREE, evaluate_target, make_dataset, sample_sphere, to_cartesian
from vqc.training import predict_and_shift, train

THETA, PHI = sample_sphere(50, make_rng(0))
X, Y, Z = to_cartesian(THETA, PHI)


@pytest.mark.parametrize("w", [-1.2, 0.0, 0.7])
def test_models_match_their_formulas(w):
    """Each simulated score equals the closed form derived in the report."""
    p = np.array([w])
    rotated = Z * np.cos(w) - X * np.sin(w)
    assert np.allclose(c.model_a(THETA, PHI, p), np.cos(THETA + w) * np.cos(PHI))
    assert np.allclose(c.model_b(THETA, PHI, p), rotated)
    assert np.allclose(c.model_c(THETA, PHI, p), Z * rotated)
    assert np.allclose(c.model_c_local(THETA, PHI, p), rotated)


def test_slide_31_check_point():
    """The workshop check: theta = pi/4, phi = 0, w = -pi/2 gives 0.5."""
    assert np.isclose(c.model_c(np.pi / 4, 0.0, np.array([-np.pi / 2])), 0.5)


def test_product_readouts():
    """XZ, XY and XYZ readouts give the coordinate products exactly."""
    assert np.allclose(c.fixed_readout(THETA, PHI, "XZ"), X * Z)
    assert np.allclose(c.fixed_readout(THETA, PHI, "XY"), X * Y)
    assert np.allclose(c.fixed_readout(THETA, PHI, "XYZ"), X * Y * Z)


def test_parameter_shift_matches_finite_difference():
    """The two-circuit gradient equals the numerical derivative."""
    model = c.make_layered_model(2, 2, "ZZ")
    w, h = make_rng(1).uniform(-3, 3, 12), 1e-5
    prediction, exact = predict_and_shift(model, THETA, PHI, w)
    assert np.allclose(prediction, model(THETA, PHI, w))
    for k in range(12):
        e = np.eye(12)[k] * h
        assert np.allclose(exact[k], (model(THETA, PHI, w + e) - model(THETA, PHI, w - e)) / (2 * h), atol=1e-8)


def test_harmonics_are_orthonormal():
    """The Gram matrix of the real harmonics is the identity."""
    theta, phi, w = quadrature(8)
    Q = real_harmonics(8, theta, phi)
    assert np.allclose(Q.T @ (w[:, None] * Q), np.eye(81), atol=1e-12)


@pytest.mark.parametrize("name", DEGREE)
def test_targets_have_a_single_degree(name):
    """Every target lives purely in its stated degree."""
    power = degree_power(lambda t, p: evaluate_target(name, t, p), 5)
    assert np.isclose(power[DEGREE[name]], power.sum()) and power.sum() > 0.01


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_copies_span_dimension(n):
    """n copies give exactly (n+1)^2 independent functions."""
    theta, phi = sample_sphere(200, make_rng(2))
    assert np.linalg.matrix_rank(c.all_linear_features(theta, phi, n), tol=1e-8) == (n + 1) ** 2


def test_reproduces_workshop_numbers():
    """Our PennyLane run reproduces the two test errors printed in the slide notes."""
    data = make_dataset()
    assert np.isclose(train(c.model_c, [0.0], *data)[1]["test"][-1], 3.15298125e-8, rtol=1e-4)
    assert np.isclose(train(c.model_c, [np.pi / 2], *data)[1]["test"][-1], 0.262617164, rtol=1e-8)
