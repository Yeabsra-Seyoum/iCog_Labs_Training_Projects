"""Explain why model C, which can represent xz, sometimes stops at -xz.

Run from the project root:  python -m experiments.optimization_failure
"""
import matplotlib.pyplot as plt
import numpy as np

from vqc.circuits import model_c
from vqc.config import make_rng
from vqc.reporting import save_figure, save_table
from vqc.sphere import make_dataset
from vqc.training import train

N_STARTS = 60
STEPS = 100                                               # long budget: separates "stuck" from "slow"


def main():
    """Train from the designed bad start and from many random starts, with and without mirrored data."""
    table, fig, axes = {}, *plt.subplots(1, 2, figsize=(9, 3))
    data = {"mirrored": make_dataset(), "independent": make_dataset(symmetric=False)}
    for start, color, label in [(0.0, "#1baf7a", "start w = 0"), (np.pi / 2, "#eb6834", "start w = +π/2")]:
        history = train(model_c, [start], *data["mirrored"])[1]
        axes[0].semilogy(history["train"], color=color, marker="o", ms=4, label=label)
        table[f"start_{start:.4f}"] = {"w": history["w"][-1][0], "test_mse": history["test"][-1]}
    axes[0].set(xlabel="gradient update", ylabel="training MSE (log scale)", title="Same circuit, two starts")
    axes[0].legend(loc="lower left")

    starts = make_rng(200).uniform(-np.pi, np.pi, N_STARTS)
    for offset, (name, sets) in enumerate(data.items()):
        ends = np.array([train(model_c, [s], *sets, steps=STEPS, curves=False)[0][0] for s in starts])
        stuck = np.sin(ends) > 0                          # the wrong minimum has sin(w) near +1
        bad = train(model_c, [np.pi / 2], *sets, steps=STEPS, curves=False)
        table[name] = {"random_starts": N_STARTS, "stuck": int(stuck.sum()), "stuck_fraction": float(stuck.mean()),
                       "from_plus_half_pi_w": float(bad[0][0]), "from_plus_half_pi_test_mse": bad[1]["test"][-1]}
        axes[1].scatter(starts, (ends + np.pi) % (2 * np.pi) - np.pi, s=16, marker="ox"[offset], label=f"{name} data",
                        color=["#2a78d6", "#eb6834"][offset])
        print(name, table[name])
    axes[1].axvspan(np.pi / 6, 5 * np.pi / 6, color="0.5", alpha=0.15, label="predicted trap (π/6, 5π/6)")
    axes[1].set(xlabel="starting angle", ylabel="final angle", title="Where 60 random starts end")
    axes[1].legend(fontsize=7, loc="center left")
    table["predicted_stuck_fraction"] = 1 / 3
    save_figure(fig, "optimization_failure")
    save_table("optimization_failure", table)


if __name__ == "__main__":
    main()
