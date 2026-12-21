"""Points on the unit sphere, target functions and datasets."""
import numpy as np

from vqc.config import N_PAIRS, N_TEST, make_rng

# The five independent degree-two patterns (unnormalized) and one target of each other degree.
TARGETS = {
    "xy": lambda x, y, z: x * y,
    "xz": lambda x, y, z: x * z,
    "yz": lambda x, y, z: y * z,
    "x2-y2": lambda x, y, z: x**2 - y**2,
    "3z2-1": lambda x, y, z: 3 * z**2 - 1,
    "z": lambda x, y, z: z,
    "xyz": lambda x, y, z: x * y * z,
    "xyz2": lambda x, y, z: x * y * (7 * z**2 - 1),
}
DEGREE = {"xy": 2, "xz": 2, "yz": 2, "x2-y2": 2, "3z2-1": 2, "z": 1, "xyz": 3, "xyz2": 4}


def to_cartesian(theta, phi):
    """Convert polar angle and azimuth to unit-sphere coordinates x, y, z."""
    return np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)


def sample_sphere(n, rng):
    """Draw n area-uniform directions by sampling z (not theta) uniformly."""
    z = rng.uniform(-1, 1, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    return np.arccos(z), phi


def reflect_x(theta, phi):
    """Append the mirror image of every direction across the plane x = 0."""
    return np.concatenate([theta, theta]), np.concatenate([phi, (np.pi - phi) % (2 * np.pi)])


def evaluate_target(name, theta, phi):
    """Evaluate a named target function at the given directions."""
    return TARGETS[name](*to_cartesian(theta, phi))


def make_dataset(target="xz", symmetric=True, seed=None):
    """Return train and test sets as (theta, phi, label), with a fixed split per seed."""
    rng = make_rng() if seed is None else make_rng(seed)
    if symmetric:
        train = reflect_x(*sample_sphere(N_PAIRS, rng))   # workshop design: mirrored pairs
    else:
        train = sample_sphere(2 * N_PAIRS, rng)           # same size, no imposed symmetry
    test = sample_sphere(N_TEST, rng)
    return (*train, evaluate_target(target, *train)), (*test, evaluate_target(target, *test))
