"""Run the workbook fixtures and persist the inputs, iterates and samples."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from bridge.paths import marginals, sample_paths
from bridge.solver import errors, reference_joint, solve

OUT = Path(__file__).resolve().parents[1] / "evidence"
K = np.array([[3, 1, 0, 0], [1, 2, 1, 0], [0, 1, 2, 1], [0, 0, 1, 3]]) / 4
START = np.array([.5, .5, 0, 0])
TARGET = np.array([0, 0, .4, .6])
BALANCED = np.array([0, 0, .5, .5])
SEED, SIZE, TOL = 42, 20_000, 1e-6
CASES = {
    "baseline": (3, TARGET, 200, "Six sweeps and A to D near 0.2312 per workbook."),
    "balanced": (3, BALANCED, 200, "Lower demand at D reduces A to D mass."),
    "longer": (4, TARGET, 200, "Extra routes from A raise A to D mass and reduce sweeps."),
    "short": (2, TARGET, 200, "Only B can reach D, so demand exceeds supply."),
    "one_sweep": (3, TARGET, 1, "Rows miss tolerance after column scaling."),
    "boundary_20": (2, BALANCED, 20, "Feasible but slow as B to C must vanish."),
    "boundary_200": (2, BALANCED, 200, "Smaller residual but still above tolerance."),
}


def run_case(name):
    OUT.mkdir(exist_ok=True)
    steps, target, cap, prediction = CASES[name]
    fit = solve(K, START, target, steps, TOL, cap)
    q = fit.joint
    row = dict(case=name, steps=steps, demand_D=target[3], cap=cap, status=fit.status,
               sweeps=len(fit.history), start_error=None, end_error=None,
               A_to_D=None, C_round2=None, reason=fit.reason)
    record = dict(kernel=K.tolist(), start=START.tolist(), target=target.tolist(),
                  tolerance=TOL, prediction=prediction, history=fit.history,
                  reference=reference_joint(K, START, steps).tolist())
    if q is not None:
        row["start_error"], row["end_error"] = errors(q, START, target)
        record.update(joint=q.tolist(), initial_fit=q.sum(1).tolist(),
                      terminal_fit=q.sum(0).tolist(), mass=float(q.sum()))
    if fit.status == "converged":
        exact = marginals(K, q, steps)
        row.update(A_to_D=q[0, 3], C_round2=exact[2, 2])
        paths, pairs = sample_paths(K, q, steps, SIZE, np.random.default_rng(SEED))
        np.testing.assert_array_equal(paths[:, [0, -1]], pairs)
        if not np.all(K[paths[:, :-1], paths[:, 1:]] > 0):
            raise RuntimeError("illegal transition")
        empirical = [np.bincount(col, minlength=len(K))/SIZE for col in paths.T]
        record.update(seed=SEED, size=SIZE, marginals=exact.tolist(),
                      empirical=np.array(empirical).tolist())
        np.savez_compressed(OUT / f"{name}.npz", paths=paths, pairs=pairs)
    record.update(row)
    (OUT / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(name, fit.status, len(fit.history), fit.history[-1:] or fit.reason, row["A_to_D"])
    return row


def run_all():
    rows = [run_case(name) for name in CASES]
    with (OUT / "experiments.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    from .plots import render
    render(OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", nargs="?", choices=CASES)
    args = parser.parse_args()
    run_case(args.case) if args.case else run_all()
