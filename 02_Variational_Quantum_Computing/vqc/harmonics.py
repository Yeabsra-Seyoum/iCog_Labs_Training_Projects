"""Real orthonormal spherical harmonics and exact integration on the sphere."""
import math

import numpy as np


def legendre_normalized(L, z):
    """Return fully normalized associated Legendre values P[l][m] by stable recursion."""
    z = np.asarray(z, float)
    s = np.sqrt(np.clip(1 - z**2, 0, None))
    P = [[None] * (l + 1) for l in range(L + 1)]
    P[0][0] = np.full_like(z, math.sqrt(1 / (4 * math.pi)))
    for m in range(1, L + 1):                             # diagonal terms P_mm
        P[m][m] = math.sqrt((2 * m + 1) / (2 * m)) * s * P[m - 1][m - 1]
    for l in range(1, L + 1):                             # raise the degree at fixed order
        for m in range(l):
            a = math.sqrt((4 * l**2 - 1) / (l**2 - m**2))
            b = math.sqrt(((l - 1) ** 2 - m**2) / (4 * (l - 1) ** 2 - 1)) if l - 1 > m else 0.0
            P[l][m] = a * (z * P[l - 1][m] - (b * P[l - 2][m] if b else 0))
    return P


def real_harmonics(L, theta, phi):
    """Return a (points, (L+1)^2) matrix of real harmonics ordered by l, then m = -l..l."""
    P = legendre_normalized(L, np.cos(theta))
    columns = []
    for l in range(L + 1):
        for m in range(-l, l + 1):
            wave = 1.0 if m == 0 else math.sqrt(2) * (np.cos(m * phi) if m > 0 else np.sin(-m * phi))
            columns.append(P[l][abs(m)] * wave)
    return np.stack(columns, axis=1)


def quadrature(L):
    """Return directions and weights that integrate polynomials up to degree 2L+1 exactly."""
    z, wz = np.polynomial.legendre.leggauss(L + 1)
    phi = np.arange(2 * L + 2) * 2 * np.pi / (2 * L + 2)
    Z, F = np.meshgrid(z, phi, indexing="ij")
    W = np.repeat(wz[:, None], len(phi), axis=1) * 2 * np.pi / len(phi)
    return np.arccos(Z.ravel()), F.ravel(), W.ravel()


def degree_power(function, L):
    """Return the squared-coefficient power of a function in each degree 0..L."""
    theta, phi, w = quadrature(2 * L)
    c = real_harmonics(L, theta, phi).T @ (w * function(theta, phi))
    return np.array([np.sum(c[l**2:(l + 1) ** 2] ** 2) for l in range(L + 1)])
