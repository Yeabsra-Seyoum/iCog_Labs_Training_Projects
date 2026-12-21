"""Draw the Earth as a 3-D globe with coastlines."""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from extra_work_earth.earth.constants import DATA
from extra_work_earth.earth.shape import latlon_to_angles, position

# The seven rainbow colors, from the lowest value (violet) to the highest (red).
SEVEN_COLORS = LinearSegmentedColormap.from_list(
    "seven", ["#7b1fa2", "#303f9f", "#1e88e5", "#43a047", "#fdd835", "#fb8c00", "#d32f2f"])


def world_grid(step=2.0):
    """Return latitude and longitude cell centers covering the globe."""
    return np.meshgrid(np.arange(-90 + step / 2, 90, step), np.arange(-180 + step / 2, 180, step), indexing="ij")


def globe_grid(step=2.0):
    """Return a closed grid of theta and phi (radians), from pole to pole and all the way around."""
    return np.meshgrid(np.radians(np.arange(0, 181, step)), np.radians(np.arange(0, 361, step)), indexing="ij")


def draw_globe(ax, values, title, limits, cmap=SEVEN_COLORS, lon=100, lat=10, radius=None):
    """Draw values on a 3-D globe seen from above (lat, lon); radius changes the shape."""
    theta, phi = globe_grid(180 / (values.shape[0] - 1))
    radius = np.ones_like(values) if radius is None else radius
    colors = plt.get_cmap(cmap)(plt.Normalize(*limits)(values))  # step 1: value -> color
    ax.plot_surface(*position(theta, phi, radius), facecolors=colors, rstride=1, cstride=1,  # step 2: angles -> x, y, z
                    shade=False, antialiased=False, zorder=1)
    camera = position(*latlon_to_angles(lat, lon), 1.0)
    for line in json.loads((DATA / "coastline_110m.json").read_text()):  # step 3: coastlines on top
        t, p = latlon_to_angles(*np.array(line).T[::-1])
        row = np.rint(t / np.pi * (values.shape[0] - 1)).astype(int)
        column = np.rint(p / (2 * np.pi) * (values.shape[1] - 1)).astype(int)
        points = position(t, p, radius[row, column] * 1.003)
        points[:, camera @ points < 0.08] = np.nan       # hide the far side of the Earth
        ax.plot(*points, color="0.1", lw=0.6, zorder=2)
    ax.computed_zorder = False                            # keep the coastlines above the surface
    ax.set_proj_type("ortho")
    ax.set_box_aspect((1, 1, 1), zoom=1.3)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
    ax.view_init(lat, lon)
    ax.set_axis_off()
    ax.set_title(title, fontsize=9, y=1.03)


def add_colorbar(fig, axes, limits, label, cmap=SEVEN_COLORS, extend="neither"):
    """Add one color scale; extend="both" marks values beyond the limits with arrows."""
    fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(*limits), cmap), ax=axes, shrink=0.75, label=label, extend=extend)
