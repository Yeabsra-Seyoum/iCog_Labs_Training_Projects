"""World maps with coastlines."""
import json

import numpy as np

from extra_work_earth.earth.constants import DATA


def world_grid(step=2.0):
    """Return latitude and longitude cell centers covering the globe."""
    return np.meshgrid(np.arange(-90 + step / 2, 90, step), np.arange(-180 + step / 2, 180, step), indexing="ij")


def draw_map(ax, lat, lon, values, title, cmap="RdBu_r", limits=None):
    """Draw one equirectangular map with coastlines and return the image."""
    low, high = limits or (-np.abs(values).max(), np.abs(values).max())
    image = ax.pcolormesh(lon, lat, values, cmap=cmap, vmin=low, vmax=high, shading="nearest", rasterized=True)
    for line in json.loads((DATA / "coastline_110m.json").read_text()):
        x, y = np.array(line).T
        ax.plot(x, y, color="0.15", lw=0.5)
    ax.set(xlim=(-180, 180), ylim=(-90, 90), xticks=[], yticks=[], aspect="equal")
    ax.set_title(title, fontsize=9)
    ax.grid(False)
    return image
