"""Build the degree-two dataset and show why z, not theta, must be sampled uniformly.

Run from the project root:  python -m experiments.dataset_generation
"""
import matplotlib.pyplot as plt
import numpy as np

from vqc.config import N_TEST, SEED, make_rng
from vqc.harmonics import degree_power
from vqc.reporting import draw_sphere, save_figure, save_table
from vqc.sphere import evaluate_target, make_dataset, sample_sphere

PATTERNS = {"xy": "xy", "xz": "xz (our target)", "yz": "yz", "x2-y2": "x² − y²", "3z2-1": "3z² − 1"}


def main():
    """Plot the five patterns, compare the two samplers and save dataset facts."""
    train, test = make_dataset()
    rng = make_rng()
    good, _ = sample_sphere(5000, rng)
    bad = rng.uniform(0, np.pi, 5000)                     # wrong: equal angles are not equal areas

    fig = plt.figure(figsize=(9, 2.1))
    for i, (name, title) in enumerate(PATTERNS.items()):
        draw_sphere(fig.add_subplot(1, 5, i + 1, projection="3d"),
                    lambda t, p, name=name: evaluate_target(name, t, p), title)
    save_figure(fig, "degree_two_patterns")

    fig, ax = plt.subplots(figsize=(5, 2.6))
    ax.hist(np.cos(good), 20, histtype="step", lw=2, color="#2a78d6", label="z uniform (correct)")
    ax.hist(np.cos(bad), 20, histtype="step", lw=2, color="#eb6834", label="θ uniform (crowds the poles)")
    ax.set(xlabel="z", ylabel="points per equal-area band", ylim=(0, None))
    ax.legend(loc="upper center")
    save_figure(fig, "sampling_check")

    power = degree_power(lambda t, p: evaluate_target("xz", t, p), 4)
    cap = lambda t: float(np.mean(np.abs(np.cos(t)) > 0.9))
    table = {
        "target": "xz", "seed": SEED, "train_points": len(train[0]), "test_points": N_TEST,
        "power_fraction_by_degree": (power / power.sum()).round(12).tolist(),
        "test_variance": float(np.var(test[2])), "population_variance": 1 / 15,
        "polar_cap_fraction": {"expected": 0.1, "z_uniform": cap(good), "theta_uniform": cap(bad)},
    }
    save_table("dataset", table)
    print(table)


if __name__ == "__main__":
    main()
