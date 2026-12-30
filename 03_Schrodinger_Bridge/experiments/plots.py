"""Workbook figures. Ribbon widths represent probability, including self loops."""
import json
import numpy as np
import matplotlib.pyplot as plt

from bridge.paths import brownian

INK, TEAL, GOLD, BLUE = "#142c46", "#008778", "#cf632a", "#4264b6"
COLORS = [BLUE, "#8d56a0", TEAL, GOLD]


def flow(ax, k, q, title):
    powers = [np.linalg.matrix_power(k, t) for t in range(4)]
    ratio = np.divide(q, powers[3], out=np.zeros_like(q), where=powers[3] > 0)
    for t in range(3):
        # Sum the conditional single-step flow over all endpoint pairs.
        flow_t = k * (powers[t].T @ ratio @ powers[2-t].T)
        left, right = -flow_t.sum(1)/2, -flow_t.sum(0)/2
        s = np.linspace(0, 1, 100)
        blend = s*s*(3-2*s)
        for i, j in zip(*np.nonzero(flow_t)):
            mass = flow_t[i, j]
            y = (i+left[i])*(1-blend) + (j+right[j])*blend
            ax.fill_between(t+s, y, y+mass, color=COLORS[j], alpha=.42, lw=0)
            left[i] += mass
            right[j] += mass
        for x, values in [(t, flow_t.sum(1)), (t+1, flow_t.sum(0))]:
            if x != t and x != 3:
                continue
            for i, mass in enumerate(values):
                if mass > 0:
                    ax.plot([x, x], [i-mass/2, i+mass/2], lw=5,
                            color=COLORS[i], solid_capstyle="round")
                    ax.text(x, i-.39, f"{mass:.1%}", ha="center", fontsize=9)
    ax.set(xticks=range(4), xticklabels=["Start", "1", "2", "Finish"],
           yticks=range(4), yticklabels=list("ABCD"), ylim=(3.55, -.66), xlim=(-.25, 3.25))
    ax.set_title(title, loc="left", weight="bold", pad=12)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def render(out):
    def read(name):
        return json.loads((out / f"{name}.json").read_text())

    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=155)
        plt.close(fig)

    runs = [read(name) for name in ("baseline", "balanced", "longer")]
    base = runs[0]
    k = np.array(base["kernel"])
    with plt.rc_context({"text.color": INK, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bac7d2", "font.size": 10,
                         "xtick.color": INK, "ytick.color": INK}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
        flow(axes[0], k, np.array(base["reference"]), "Reference walk")
        flow(axes[1], k, np.array(base["joint"]), "Fitted bridge")
        save(fig, "flow")

        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
        labels = ["Baseline", "50% at D", "Four rounds"]
        for run, label, color in zip(runs, labels, [TEAL, GOLD, BLUE]):
            a.semilogy(range(1, run["sweeps"]+1), run["history"], "o-", ms=4,
                       label=label, color=color)
        a.axhline(base["tolerance"], ls=":", color=INK)
        a.set(xlabel="Full IPF sweep", ylabel="Maximum marginal error")
        a.legend(frameon=False)
        bars = b.barh(labels, [100*r["A_to_D"] for r in runs], color=[TEAL, GOLD, BLUE], height=.54)
        b.bar_label(bars, fmt="%.2f%%", padding=5)
        b.set(xlim=(0, 31), xlabel="Share of all paths from A to D (%)")
        b.invert_yaxis()
        save(fig, "comparison")

        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
        history = read("boundary_200")["history"]
        a.loglog(range(1, len(history)+1), history, color=BLUE, lw=2)
        a.axhline(base["tolerance"], ls=":", color=INK, label="Tolerance")
        a.scatter([20, 200], [history[19], history[-1]], color=GOLD)
        a.set(xlabel="Full IPF sweep", ylabel="Maximum marginal error", title="Two rounds, balanced target")
        a.legend(frameon=False)
        t, paths = brownian()
        b.plot(t, paths.T, lw=1, alpha=.78)
        b.plot(t, 2*t, "--", color=INK, label="Mean")
        b.scatter([0, 1], [0, 2], color=INK, zorder=4)
        b.set(xlabel="Time", ylabel="Position", title="Eight Brownian bridges")
        b.legend(frameon=False)
        save(fig, "extensions")
