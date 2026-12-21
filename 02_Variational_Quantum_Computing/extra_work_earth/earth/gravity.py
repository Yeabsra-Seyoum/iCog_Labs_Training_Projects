"""Layer 3: the gravity potential, gravity everywhere and the geoid from EGM96."""
import numpy as np

from extra_work_earth.earth.constants import A, DATA, E2, GAMMA_E, GAMMA_K, GM, J2, L_MAX, OMEGA, R_MEAN
from extra_work_earth.earth.shape import geodetic_latitude
from vqc.harmonics import real_harmonics

EGM_GM, EGM_A = 3.986004415e14, 6378136.3                 # constants that belong to the EGM96 coefficients


def load_egm96(L=L_MAX):
    """Return EGM96 coefficients as a vector ordered by l, then m = -l..l (S for m < 0, C for m >= 0)."""
    c = np.zeros((L + 1) ** 2)
    for l, m, cos, sin in np.loadtxt(DATA / "egm96_degree36.csv", delimiter=",", skiprows=1):
        l, m = int(l), int(m)
        if l <= L:
            c[l * l + l + m] = cos
            if m:
                c[l * l + l - m] = sin
    return c


def normal_coefficients(L=L_MAX):
    """Coefficients of the ideal rotating ellipsoid: only even zonal terms J2, J4, ... are nonzero."""
    c = np.zeros((L + 1) ** 2)
    c[0] = 1
    for n in range(1, L // 2 + 1):
        J = (-1) ** (n + 1) * 3 * E2**n / ((2 * n + 1) * (2 * n + 3)) * (1 - n + 5 * n * J2 / E2)
        l = 2 * n
        c[l * l + l] = -J / np.sqrt(2 * l + 1)            # convert to the fully normalized convention
    return c


def potential(xyz, c, gm, a):
    """Gravitational plus centrifugal potential at Earth-centered points (m^2/s^2)."""
    x, y, z = xyz
    r = np.sqrt(x**2 + y**2 + z**2)
    L = int(np.sqrt(len(c))) - 1
    decay = np.concatenate([np.tile((a / r)[:, None] ** l, (1, 2 * l + 1)) for l in range(L + 1)], axis=1)
    Y = np.sqrt(4 * np.pi) * real_harmonics(L, np.arccos(z / r), np.arctan2(y, x))
    return gm / r * ((decay * Y) @ c) + 0.5 * OMEGA**2 * (x**2 + y**2)


def gravity(xyz, c, gm, a, h=100.0):
    """Gravity strength |grad W| by central differences of the potential (m/s^2)."""
    parts = []
    for k in range(3):
        step = np.zeros((3, 1))
        step[k] = h
        parts.append((potential(xyz + step, c, gm, a) - potential(xyz - step, c, gm, a)) / (2 * h))
    return np.sqrt(sum(p**2 for p in parts))


def somigliana(theta):
    """Exact closed-form gravity on the reference ellipsoid (m/s^2)."""
    s2 = np.sin(geodetic_latitude(theta)) ** 2
    return GAMMA_E * (1 + GAMMA_K * s2) / np.sqrt(1 - E2 * s2)


def geoid_coefficients(L=L_MAX):
    """Harmonic coefficients (meters) of the geoid height in the spherical approximation."""
    egm, normal = load_egm96(L), normal_coefficients(L)
    d = np.zeros_like(egm)
    for l in range(2, L + 1):
        block = slice(l * l, (l + 1) ** 2)                # rescale the normal field to EGM96 constants
        d[block] = egm[block] - normal[block] * (GM / EGM_GM) * (A / EGM_A) ** l
    return R_MEAN * np.sqrt(4 * np.pi) * d


def geoid_height(theta, phi, L=L_MAX):
    """Geoid height above the ellipsoid in meters, using degrees 2..L."""
    return real_harmonics(L, theta, phi) @ geoid_coefficients(L)
