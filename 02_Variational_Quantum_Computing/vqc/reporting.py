"""Save tables and figures in one consistent style."""
import json

import matplotlib

matplotlib.use("Agg")                                     # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np

from vqc.config import FIGURES, TABLES

COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "C-local": "#4a3aa7"}
MARKERS = {"A": "o", "B": "s", "C": "^", "C-local": "x"}
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
})


def save_table(name, data, folder=TABLES):
    """Write results as JSON so the report reads the numbers instead of copying them."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")


def load_table(name, folder=TABLES):
    """Read a saved result table."""
    return json.loads((folder / f"{name}.json").read_text())


def save_figure(fig, name, folder=FIGURES):
    """Write a figure as PNG and close it."""
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_sphere(ax, function, title, cmap="RdBu_r", n=90):
    """Color a 3-D sphere by the value of a function of theta and phi."""
    theta, phi = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n), indexing="ij")
    values = function(theta, phi)
    limit = np.max(np.abs(values)) or 1
    colors = plt.get_cmap(cmap)(0.5 + 0.5 * values / limit)
    ax.plot_surface(np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta),
                    facecolors=colors, rstride=1, cstride=1, shade=False, antialiased=False)
    ax.set_box_aspect((1, 1, 1), zoom=1.45)
    ax.set_axis_off()
    ax.set_title(title, fontsize=9, y=0.95)
