"""Change depth, qubit count and measurement one at a time.

Run from the project root:  python -m experiments.depth_and_readout
"""
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np

from vqc.circuits import make_layered_model
from vqc.config import make_rng
from vqc.reporting import save_figure, save_table
from vqc.sphere import make_dataset
from vqc.training import train

DEPTHS = [1, 2, 3]
SEEDS = 5
STEPS = 100
DESIGNS = {                                               # name: (copies, measured Pauli word, color)
    "one copy, Z": (1, "Z", "#eb6834"),
    "two copies, ZI": (2, "ZI", "#4a3aa7"),
    "two copies, ZZ": (2, "ZZ", "#1baf7a"),
}


def run_design(job):
    """Train one (target, design, depth) combination from every seed."""
    target, name, depth = job
    copies, word, _ = DESIGNS[name]
    data, model, finals = make_dataset(target, symmetric=False), make_layered_model(copies, depth, word), []
    for seed in range(SEEDS):
        w0 = make_rng(seed).uniform(-np.pi, np.pi, 3 * copies * depth)
        finals.append(train(model, w0, *data, steps=STEPS, curves=False)[1]["test"][-1])
    return {"target": target, "design": name, "depth": depth, "parameters": 3 * copies * depth,
            "best": min(finals), "median": float(np.median(finals)), "finals": finals}


def main():
    """Train every design and depth on xz and xy from several random starts."""
    jobs = [(target, name, depth) for target in ("xz", "xy") for name in DESIGNS for depth in reversed(DEPTHS)]
    with ProcessPoolExecutor(max_workers=4) as pool:      # runs are independent and seeded
        runs = list(pool.map(run_design, jobs))
    table = {"steps": STEPS, "seeds": SEEDS, "runs": sorted(runs, key=lambda r: (r["target"], r["design"], r["depth"]))}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
    for ax, target in zip(axes, ["xz", "xy"]):
        for shift, (name, (_, _, color)) in enumerate(DESIGNS.items()):
            for run in (r for r in table["runs"] if r["target"] == target and r["design"] == name):
                ax.semilogy([run["depth"] + 0.15 * (shift - 1)] * SEEDS, np.maximum(run["finals"], 1e-9), "o", ms=5,
                            alpha=0.7, color=color, label=name if run["depth"] == 1 else None)
                print(f"{target} {name:16s} depth {run['depth']}: best {run['best']:.2e} median {run['median']:.2e}")
        ax.set(xlabel="trainable layers", title=f"Target {target}", xticks=DEPTHS)
    axes[0].set_ylabel("final test MSE (floor 1e-9)")
    axes[0].legend(fontsize=7, loc="lower left")
    save_figure(fig, "depth_and_readout")
    save_table("depth_and_readout", table)


if __name__ == "__main__":
    main()
