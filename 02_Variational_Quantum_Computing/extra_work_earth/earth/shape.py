"""Layer 1 (sphere) and layer 2 (ellipsoid): the shape of the Earth."""
import numpy as np

from extra_work_earth.earth.constants import A, B, E2


def latlon_to_angles(lat, lon):
    """Convert geocentric latitude and longitude in degrees to theta and phi in radians."""
    return np.radians(90 - np.asarray(lat, float)), np.radians(np.asarray(lon, float)) % (2 * np.pi)


def ellipsoid_radius(theta):
    """Distance from the Earth's center to the ellipsoid: 1/r^2 = sin^2/a^2 + cos^2/b^2."""
    return 1 / np.sqrt(np.sin(theta) ** 2 / A**2 + np.cos(theta) ** 2 / B**2)


def geodetic_latitude(theta):
    """Latitude of the surface normal, which is what maps and GPS report (radians)."""
    return np.arctan2(np.cos(theta), (1 - E2) * np.sin(theta))


def position(theta, phi, r):
    """Return Earth-centered x, y, z coordinates in meters."""
    return np.stack([r * np.sin(theta) * np.cos(phi), r * np.sin(theta) * np.sin(phi), r * np.cos(theta)])
