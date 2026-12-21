"""Layers 1 and 2: how well a sphere and an ellipsoid fit, and the two-qubit circuit for the ellipsoid.

Run from the project root:  python -m extra_work_earth.experiments.shape_layers
"""
import matplotlib.pyplot as plt
import numpy as np

from extra_work_earth.earth.constants import A, B, F, FIGURES, R_MEAN, TABLES
from extra_work_earth.earth.shape import ellipsoid_radius
from vqc.circuits import fixed_readout
from vqc.config import make_rng
from vqc.reporting import save_figure, save_table
from vqc.sphere import sample_sphere


def fit_radius(score, theta):
    """Fit 1/r^2 = c0 + c1 * score by least squares and return the radius and coefficients."""
    y = A**2 / ellipsoid_radius(theta) ** 2               # dimensionless target, close to one
    M = np.stack([np.ones_like(score), score], axis=1)
    c = np.linalg.lstsq(M, y, rcond=None)[0]
    return A / np.sqrt(M @ c), c


def main():
    """Compare the sphere, one Bloch copy (Z) and two Bloch copies (ZZ) as models of the ellipsoid."""
    theta, phi = sample_sphere(500, make_rng())
    r = ellipsoid_radius(theta)
    r1, _ = fit_radius(fixed_readout(theta, phi, "Z"), theta)
    r2, c = fit_radius(fixed_readout(theta, phi, "ZZ"), theta)
    learned_a, learned_b = A / np.sqrt(c[0]), A / np.sqrt(c[0] + c[1])
    table = {"a_m": A, "b_m": B, "flattening": F, "bulge_km": (A - B) / 1000, "mean_radius_m": R_MEAN,
             "max_error_m": {"sphere": float(np.abs(R_MEAN - r).max()), "one_copy": float(np.abs(r1 - r).max()),
                             "two_copies": float(np.abs(r2 - r).max())},
             "learned_a_m": float(learned_a), "learned_b_m": float(learned_b)}
    save_table("shape_layers", table, TABLES)
    print(table)

    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    order = np.argsort(theta)
    lat = 90 - np.degrees(theta[order])
    ax.plot(lat, r[order] / 1000, color="0.2", lw=5, alpha=0.3, label="WGS84 ellipsoid")
    ax.axhline(R_MEAN / 1000, color="#4a3aa7", ls=":", label="sphere")
    ax.plot(lat, r1[order] / 1000, color="#eb6834", label="1 copy, Z")
    ax.plot(lat, r2[order] / 1000, color="#1baf7a", label="2 copies, ZZ (exact)")
    ax.set(xlabel="geocentric latitude (degrees)", ylabel="radius (km)", title="The ellipsoid needs degree two")
    ax.legend(fontsize=7, loc="lower center")
    save_figure(fig, "shape_layers", FIGURES)


if __name__ == "__main__":
    main()
