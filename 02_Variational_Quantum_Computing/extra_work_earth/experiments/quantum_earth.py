"""Train n-copy circuits on the geoid and compare them with the proven floor for n copies.

Run from the project root:  python -m extra_work_earth.experiments.quantum_earth
"""
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np

from extra_work_earth.earth.constants import FIGURES, L_MAX, TABLES
from extra_work_earth.earth.gravity import geoid_coefficients, geoid_height
from extra_work_earth.earth.maps import draw_map, world_grid
from extra_work_earth.earth.quantum import train_earth_circuit
from extra_work_earth.earth.shape import latlon_to_angles
from vqc.config import make_rng
from vqc.reporting import save_figure, save_table
from vqc.sphere import sample_sphere

COPIES, LAYERS, SEEDS = [1, 2, 3, 4], 5, 3
N_TRAIN, N_TEST = 800, 2000
STEPS_PER_COPY = 125                                      # larger circuits need more Adam steps


def floor_rms(n):
    """Smallest possible RMS error (m) with n copies: the geoid power above degree n."""
    d = geoid_coefficients()
    return float(np.sqrt(np.sum(d[(n + 1) ** 2:] ** 2) / (4 * np.pi)))


def run(job):
    """Train one circuit and return its test error and its world map."""
    n, seed = job
    rng = make_rng()
    train, test = sample_sphere(N_TRAIN, rng), sample_sphere(N_TEST, rng)
    scale = 30.0                                          # meters per unit, keeps the targets near one
    predict, losses = train_earth_circuit(n, LAYERS, *train, geoid_height(*train) / scale, make_rng(1000 + seed),
                                          steps=STEPS_PER_COPY * n)
    lat, lon = world_grid(3.0)
    world = scale * np.asarray(predict(*latlon_to_angles(lat.ravel(), lon.ravel())))
    error = scale * np.asarray(predict(*test)) - geoid_height(*test)
    return {"copies": n, "seed": seed, "train_rms_m": scale * losses[-1] ** 0.5,
            "test_rms_m": float(np.sqrt(np.mean(error**2)))}, world.reshape(lat.shape)


def main():
    """Train every copy count and seed, then plot errors and reconstructed maps."""
    jobs = [(n, seed) for n in reversed(COPIES) for seed in range(SEEDS)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run, jobs))
    total = floor_rms(0)
    rows, best_map = [], {}
    for n in COPIES:
        group = [r for r in results if r[0]["copies"] == n]
        best = min(group, key=lambda r: r[0]["train_rms_m"])  # selected on training error only
        best_map[n] = best[1]
        rows.append({"copies": n, "floor_rms_m": floor_rms(n), "floor_explained": 1 - (floor_rms(n) / total) ** 2,
                     "test_rms_m": best[0]["test_rms_m"], "all_test_rms_m": [r[0]["test_rms_m"] for r in group]})
        print(rows[-1])
    needed = next(n for n in range(1, L_MAX + 1) if 1 - (floor_rms(n) / total) ** 2 >= 0.99)
    save_table("quantum_earth", {"geoid_rms_m": total, "layers": LAYERS, "steps_per_copy": STEPS_PER_COPY, "train_points": N_TRAIN, "test_points": N_TEST,
                                 "rows": rows, "copies_for_99_percent": needed}, TABLES)

    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    n = np.arange(0, 13)
    ax.plot(n, [floor_rms(k) for k in n], "o-", color="0.5", ms=4, label="proven floor for n copies")
    for row in rows:
        ax.plot([row["copies"]] * SEEDS, row["all_test_rms_m"], "^", color="#1baf7a", alpha=0.7,
                label="trained circuits (test)" if row["copies"] == 1 else None)
    ax.set(xlabel="Bloch copies n", ylabel="geoid RMS error (m)", ylim=(0, None), title="Each copy opens one more degree")
    ax.legend()
    save_figure(fig, "error_vs_copies", FIGURES)

    lat, lon = world_grid(3.0)
    truth = geoid_height(*latlon_to_angles(lat.ravel(), lon.ravel())).reshape(lat.shape)
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 4.6), layout="constrained")
    panels = [(truth, f"EGM96 geoid, degrees 2-{L_MAX}")] + [(best_map[k], f"Trained circuit, {k} copies") for k in (2, 3, 4)]
    for ax, (values, title) in zip(axes.flat, panels):
        image = draw_map(ax, lat, lon, values, title, limits=(-100, 100))
    fig.colorbar(image, ax=axes, shrink=0.8, label="geoid height (m)")
    save_figure(fig, "quantum_geoid_maps", FIGURES)


if __name__ == "__main__":
    main()
