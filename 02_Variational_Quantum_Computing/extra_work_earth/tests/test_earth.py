"""Checks of the Earth model against published WGS84 and EGM96 facts."""
import numpy as np

from extra_work_earth.earth.constants import A, B, GM, J2
from extra_work_earth.earth.gravity import geoid_height, gravity, normal_coefficients, potential, somigliana
from extra_work_earth.earth.shape import ellipsoid_radius, geodetic_latitude, position
from vqc.config import make_rng
from vqc.harmonics import degree_power
from vqc.sphere import sample_sphere

THETA, PHI = sample_sphere(200, make_rng(3))
SURFACE = position(THETA, PHI, ellipsoid_radius(THETA))


def test_radius_at_equator_and_pole():
    """The ellipsoid has radius a at the equator and b at the pole."""
    assert np.isclose(ellipsoid_radius(np.pi / 2), A) and np.isclose(ellipsoid_radius(0.0), B)


def test_inverse_square_radius_has_degree_at_most_two():
    """1/r^2 contains degrees 0 and 2 only, so two copies are enough."""
    power = degree_power(lambda t, p: A**2 / ellipsoid_radius(t) ** 2, 6)
    assert power[2] > 1e-6 and power[1] < 1e-20 and power[3:].max() < 1e-20


def test_ellipsoid_is_an_equipotential():
    """The normal potential equals the published WGS84 constant everywhere on the ellipsoid."""
    assert np.allclose(potential(SURFACE, normal_coefficients(), GM, A), 62636851.7146, rtol=0, atol=0.01)


def test_gravity_matches_somigliana():
    """The numerical gradient agrees with the exact formula, including 9.7803 and 9.8322 m/s^2."""
    assert np.allclose(gravity(SURFACE, normal_coefficients(), GM, A), somigliana(THETA), atol=1e-7)
    assert np.isclose(somigliana(np.pi / 2), 9.7803253359) and np.isclose(somigliana(0.0), 9.8321849378, atol=1e-8)


def test_normal_coefficient_j2():
    """The first normal coefficient reproduces J2."""
    assert np.isclose(-normal_coefficients()[6] * np.sqrt(5), J2, rtol=1e-8)


def test_geoid_low_and_high_regions():
    """The geoid is low south of India and high near New Guinea."""
    t, p = np.radians([90 - 4, 90 + 5]), np.radians([78, 145])
    low, high = geoid_height(t, p)
    assert -110 < low < -90 and 60 < high < 90
