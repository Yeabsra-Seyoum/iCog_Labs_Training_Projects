"""Show the three layers of the Earth in 3-D and save a rotating globe.

Run from the project root:  python -m extra_work_earth.experiments.earth_globes
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from extra_work_earth.earth.constants import A, F, FIGURES
from extra_work_earth.earth.globe import add_colorbar, draw_globe, globe_grid
from extra_work_earth.earth.gravity import EGM_A, EGM_GM, geoid_height, gravity, load_egm96, somigliana
from extra_work_earth.earth.shape import ellipsoid_radius, position
from vqc.reporting import save_figure

FLATTEN = 60                                              # exaggeration, or the eye could not see the flattening


def main():
    """Draw sphere, ellipsoid and geoid side by side, then animate gravity on a round globe."""
    theta, phi = globe_grid()
    height = geoid_height(theta.ravel(), phi.ravel()).reshape(theta.shape)
    drop = ellipsoid_radius(theta) / A - 1                # 0 at the equator, -1/298 at the poles
    surface = position(theta.ravel(), phi.ravel(), ellipsoid_radius(theta.ravel()))
    real = gravity(surface, load_egm96(), EGM_GM, EGM_A)
    difference = 1e5 * (real - somigliana(theta.ravel())).reshape(theta.shape)  # 1 mGal = 0.00001 m/s^2
    print(f"gravity difference: {difference.min():.0f} to {difference.max():.0f} mGal")

    fig = plt.figure(figsize=(9, 3.2))
    axes = [fig.add_subplot(1, 3, k + 1, projection="3d") for k in range(3)]
    draw_globe(axes[0], 0 * theta, "1. Sphere: same radius everywhere", (-1, 2), "Blues")
    draw_globe(axes[1], drop, f"2. Ellipsoid: flattened poles (×{FLATTEN})", (-F, 0), radius=1 + FLATTEN * drop)
    draw_globe(axes[2], height, "3. Geoid: color shows uneven gravity", (-100, 100))
    save_figure(fig, "earth_layers_3d", FIGURES)

    fig = plt.figure(figsize=(5, 4))
    ax = fig.add_subplot(projection="3d")
    add_colorbar(fig, ax, (-60, 60), "mGal (red: stronger, violet: weaker)", extend="both")

    def frame(k):
        """Redraw the globe turned by 15 degrees per frame."""
        ax.clear()
        draw_globe(ax, difference, "Gravity compared with a perfect ellipsoid", (-60, 60), lon=100 + 15 * k)

    FuncAnimation(fig, frame, frames=24).save(FIGURES / "gravity_rotating.gif", writer=PillowWriter(fps=6), dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main()
