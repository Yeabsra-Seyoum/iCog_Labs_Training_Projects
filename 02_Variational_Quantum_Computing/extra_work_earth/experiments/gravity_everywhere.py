"""Layer 3: compute gravity and the geoid everywhere and validate them against known values.

Run from the project root:  python -m extra_work_earth.experiments.gravity_everywhere
"""
import matplotlib.pyplot as plt
import numpy as np

from extra_work_earth.earth.constants import A, FIGURES, GM, L_MAX, TABLES
from extra_work_earth.earth.gravity import (EGM_A, EGM_GM, geoid_coefficients, geoid_height, gravity, load_egm96,
                                            normal_coefficients, potential, somigliana)
from extra_work_earth.earth.globe import add_colorbar, draw_globe, globe_grid, world_grid
from extra_work_earth.earth.shape import ellipsoid_radius, latlon_to_angles, position
from vqc.reporting import save_figure, save_table


def main():
    """Validate the normal field, then draw the real field and the geoid."""
    lat, lon = world_grid()
    theta, phi = latlon_to_angles(lat.ravel(), lon.ravel())
    xyz = position(theta, phi, ellipsoid_radius(theta))
    normal = normal_coefficients()
    U = potential(xyz, normal, GM, A)                     # must be constant on the ellipsoid
    formula_error = np.abs(gravity(xyz, normal, GM, A) - somigliana(theta))
    g = gravity(xyz, load_egm96(), EGM_GM, EGM_A)
    N = geoid_height(theta, phi)
    d = geoid_coefficients()
    power = np.array([np.sum(d[l * l:(l + 1) ** 2] ** 2) for l in range(L_MAX + 1)]) / (4 * np.pi)
    spot = lambda i: {"height_m": float(N[i]), "lat": float(lat.ravel()[i]), "lon": float(lon.ravel()[i])}
    table = {"max_degree": L_MAX, "normal_potential_mean": float(U.mean()), "normal_potential_spread": float(np.ptp(U)),
             "wgs84_potential": 62636851.7146, "max_error_vs_somigliana_m_s2": float(formula_error.max()),
             "gravity_min": float(g.min()), "gravity_max": float(g.max()),
             "gravity_equator_mean": float(g[np.abs(lat.ravel()) < 2].mean()), "gravity_poles_mean": float(g[np.abs(lat.ravel()) > 88].mean()),
             "geoid_low": spot(N.argmin()), "geoid_high": spot(N.argmax()), "geoid_rms_m": float(np.sqrt(power.sum())),
             "geoid_power_m2_by_degree": power.tolist()}
    save_table("gravity_everywhere", table, TABLES)
    print({k: v for k, v in table.items() if "by_degree" not in k}, (power / power.sum()).round(3)[:10])

    theta, phi = globe_grid()
    surface = position(theta.ravel(), phi.ravel(), ellipsoid_radius(theta.ravel()))
    strength = gravity(surface, load_egm96(), EGM_GM, EGM_A).reshape(theta.shape)
    height = geoid_height(theta.ravel(), phi.ravel()).reshape(theta.shape)
    fig = plt.figure(figsize=(9.5, 2.9), layout="constrained")
    axes = [fig.add_subplot(1, 3, k + 1, projection="3d") for k in range(3)]
    draw_globe(axes[0], strength, "Gravity on the ellipsoid", (g.min(), g.max()))
    draw_globe(axes[1], height, "Geoid, Indian Ocean side", (-100, 100))
    draw_globe(axes[2], height, "Geoid, Atlantic side", (-100, 100), lon=-40)
    add_colorbar(fig, axes[0], (g.min(), g.max()), "m/s²")
    add_colorbar(fig, axes[1:], (-100, 100), "geoid height (m)")
    save_figure(fig, "gravity_and_geoid", FIGURES)


if __name__ == "__main__":
    main()
