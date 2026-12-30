# Schrödinger bridges

[Main notebook](Schrodinger_Bridge.ipynb) · [Three-page report](report/Report.pdf) · [Experiment table](evidence/experiments.csv) · [Test results](evidence/tests.txt)

The reference walk sends **6.25%** of the mass to D after three rounds. The fitted bridge sends **60%** there while keeping the starting split within 3.32 × 10⁻⁷. Each ribbon shows the probability of a single move. Its color identifies the destination.

![Reference and fitted flows between states A through D over three rounds](evidence/flow.png)

## Video resources

- Introduction to Markov chains — [Video 1](https://www.youtube.com/watch?v=rHdX3ANxofs) · [Video 2](https://www.youtube.com/watch?v=1GKtfgwf3ig)
- [KL divergence](https://www.youtube.com/watch?v=q0AkK8aYbLY&t=117s) (starts at 1:57)

## Run locally

Run from this directory. The checked environment used Python 3.14.4 on Linux. The notebook contains saved outputs, so it can also be read without executing it.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab Schrodinger_Bridge.ipynb
```

Use **Run All** to work through E1–E11, C1–C3 and the stretch case. The last cell accepts a custom transition matrix, endpoints and horizon. To run from a terminal with the environment active, use the following commands.

```bash
# Baseline only
python -m experiments.run_all baseline

# All seven cases, comparison table and figures
python -m experiments.run_all

# Automated checks
python -m unittest discover -v

# Rebuild the report after running all cases
python -m experiments.report

# Execute and save the notebook without opening the browser
jupyter nbconvert --execute --to notebook --inplace Schrodinger_Bridge.ipynb
```

## Results

| Case | Rounds | Requested at D | Sweeps | Maximum error | A → D mass | Outcome |
|---|---:|---:|---:|---:|---:|---|
| baseline | 3 | 60% | 6 | 3.315e-7 | 23.12% | converged |
| balanced | 3 | 50% | 6 | 3.010e-7 | 17.81% | converged |
| longer | 4 | 60% | 5 | 1.198e-7 | 25.25% | converged |
| short | 2 | 60% | 0 | — | — | infeasible |
| one_sweep | 3 | 60% | 1 | 0.10595 | — | iteration_cap |
| boundary_20 | 2 | 50% | 20 | 0.01242 | — | iteration_cap |
| boundary_200 | 2 | 50% | 200 | 0.001249 | — | iteration_cap |

The A → D column gives the fraction of **all paths** that start at A and finish at D. The solver checks both endpoints after every complete row and column sweep. A two-round walk can send at most half its mass to D. Reaching that bound requires the B → C endpoint mass to vanish, which explains the slow convergence for the balanced two-round target.

## Project map

| Path | Purpose |
|---|---|
| [bridge/solver.py](bridge/solver.py) | Validation, reference joint, support bounds, maximum flow and IPF |
| [bridge/paths.py](bridge/paths.py) | Conditional sampling, exact time marginals and Brownian demo |
| [experiments/run_all.py](experiments/run_all.py) | Configurations, predictions, seeded sampling and evidence export |
| [experiments/plots.py](experiments/plots.py) | Exact probability flow, convergence, comparisons and Brownian paths |
| [experiments/report.py](experiments/report.py) | PDF generator for the fixed workbook experiments |
| [tests/test_bridge.py](tests/test_bridge.py) | 12 automated tests, all passing in the recorded run |
| [evidence/](evidence/) | JSON per case, compressed sample arrays for converged cases, CSV, plots and test log |

## Use the solver

```python
import numpy as np
from bridge.solver import solve
from bridge.paths import sample_paths, marginals

k = [[0.8, 0.2], [0.3, 0.7]]
fit = solve(k, [0.7, 0.3], [0.2, 0.8], steps=4)
if fit.status == "converged":
    print(marginals(k, fit.joint, 4))
    paths, pairs = sample_paths(k, fit.joint, 4, 1000, np.random.default_rng(42))
else:
    print(fit.status, fit.reason, fit.history[-1:])
```

Supply a square row-stochastic kernel, two normalized vectors and a positive integer horizon. The default tolerance is 1e-6 with a 200-sweep cap. A capped fit retains the last iterate and an infeasible fit returns no joint. Malformed inputs raise ValueError. The implementation uses dense float64 arrays for small chains. A Boolean reachability check raises FloatingPointError if the reference joint loses a reachable pair to underflow. Larger systems with rare transitions may need log-domain arithmetic.

## Evidence and verification

The JSON files include inputs, predictions, statuses, histories and endpoint errors where defined. For each converged run, the corresponding NPZ stores 20,000 paths and their selected endpoint pairs with seed 42. Load them with `np.load("evidence/baseline.npz")` using keys `paths` and `pairs`. State indices 0–3 represent A–D. The notebook uses seed 12 for the live walk simulation and 7 for the Brownian example.

Tests check the workbook benchmarks, legal paths, endpoint selection, deterministic replay, invalid inputs, underflow, competing demands and cap behavior. An independent enumeration over all 256 four-state routes checks the exact intermediate marginals.

The [intern workbook](Schrodinger_Bridges_Intern_Workbook.pdf) supplies the exercises and benchmarks. [Chen, Georgiou and Pavon](https://arxiv.org/abs/2005.10963) informed the endpoint reduction and scaling. [De Bortoli et al., Figure 3](https://proceedings.neurips.cc/paper_files/paper/2021/file/940392f5f32a7ade1cc201767cf83e31-Paper.pdf) informed the diffusion discussion. OpenAI Codex generated the implementation, experiments, tests, notebook and report and executed the verification commands. The workbook calls for individual work and disclosure of AI assistance.
