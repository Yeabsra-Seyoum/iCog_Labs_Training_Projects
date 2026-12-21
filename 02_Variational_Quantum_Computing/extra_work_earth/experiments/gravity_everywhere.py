"""Layer 3: compute gravity and the geoid everywhere and validate them against known values.

Run from the project root:  python -m extra_work_earth.experiments.gravity_everywhere
"""
import matplotlib.pyplot as plt
import numpy as np

from extra_work_earth.earth.constants import A, FIGURES, GM, L_MAX, TABLES
from extra_work_earth.earth.gravity import (EGM_A, EGM_GM, geoid_coefficients, geoid_height, gravity, load_egm96,
                                            normal_coefficients, potential, somigliana)
from extra_work_earth.earth.maps import draw_map, world_grid
from extra_work_earth.earth.shape import ellipsoid_radius, latlon_to_angles, position
from vqc.reporting import save_figure, save_table


def main():
    """Validate the normal field, then map the real field and the geoid."""
    lat, lon = world_grid()
    theta, phi = latlon_to_angles(lat.ravel(), lon.ravel())
    xyz = position(theta, phi, ellipsoid_radius(theta))
    normal = normal_coefficients()
    U = potential(xyz, normal, GM, A)                     # must be constant on the ellipsoid
    formula_error = np.abs(gravity(xyz, normal, GM, A) - somigliana(theta))
    g = gravity(xyz, load_egm96(), EGM_GM, EGM_A)
    anomaly = (g - somigliana(theta)) * 1e5               # 1 mGal = 1e-5 m/s^2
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

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 2.7), layout="constrained")
    image = draw_map(axes[0], lat, lon, g.reshape(lat.shape), "Gravity on the ellipsoid (m/s²)", "viridis", (g.min(), g.max()))
    fig.colorbar(image, ax=axes[0], shrink=0.8)
    image = draw_map(axes[1], lat, lon, N.reshape(lat.shape), "Geoid height above the ellipsoid (m)")
    fig.colorbar(image, ax=axes[1], shrink=0.8)
    save_figure(fig, "gravity_and_geoid", FIGURES)

    fig = plt.figure(figsize=(3.4, 3.2))
    ax = fig.add_subplot(projection="3d")
    T, P = np.meshgrid(np.linspace(0, np.pi, 121), np.linspace(0, 2 * np.pi, 241), indexing="ij")
    H = geoid_height(T.ravel(), P.ravel()).reshape(T.shape)
    ax.plot_surface(*position(T, P, 1 + 15000 * H / A), facecolors=plt.get_cmap("RdBu_r")(0.5 + H / 220),
                    rstride=1, cstride=1, shade=False, antialiased=False)
    ax.set_box_aspect((1, 1, 1), zoom=1.4)
    ax.view_init(10, 100)
    ax.set_axis_off()
    save_figure(fig, "geoid_3d", FIGURES)


if __name__ == "__main__":
    main()
