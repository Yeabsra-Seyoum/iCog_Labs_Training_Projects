# Variational Quantum Computing

Can a small quantum circuit learn a function on a sphere? This project trains three circuits on
the degree-two spherical harmonic `f = xz` and explains which ones can learn it, and why.

- **Report (3 pages):** [report/Report.pdf](report/Report.pdf)
- **Walkthrough:** [VQC_Sphere.ipynb](VQC_Sphere.ipynb)
- **Extra work, the Earth:** [extra_work_earth/](extra_work_earth/README.md)

## Main results

| Model | Encoding | Readout | Test MSE from w = 0 |
|---|---|---|---|
| A | `θ` and `φ` on separate qubits | Z⊗Z | 0.035 |
| B | one Bloch copy | Z | 0.416 (cannot learn it, proved) |
| **C** | **two Bloch copies** | **Z⊗Z** | **3.2e-8** |
| C-local | two Bloch copies | Z on wire 0 only | 0.416 |

- `n` copies reach harmonics up to degree `n`, and no higher.
- About one third of random starts trap model C at the wrong answer, even though it can represent the target.

## Structure

```
vqc/                 library: sphere, harmonics, circuits, training, reporting, pdf
experiments/         one script per experiment
tests/               checks against the hand derivations and the workshop numbers
results/             figures (PNG) and tables (JSON) written by the experiments
report/              build_report.py and Report.pdf
extra_work_earth/    extra work: the Earth's shape and gravity, and its quantum model
resources/           study notes
VQC_Sphere.ipynb     short guided tour of the project
```

| Experiment | Question |
|---|---|
| `circuit_diagrams` | What do the three circuits look like? |
| `dataset_generation` | How is the sphere sampled fairly? |
| `encoding_comparison` | Which encoding learns `xz`? |
| `optimization_failure` | Why does a capable circuit sometimes fail? |
| `expressivity_limits` | How many copies does each degree need? |
| `depth_and_readout` | Do more layers or another measurement help? |
| `shot_noise` | What changes with a finite number of shots? |
| `fourier_spectrum` | Which frequencies does each encoding open? |
| `classification` | Can the circuits predict the sign of `xz`? |

## Run it

Requires Python 3.12 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest                             # all checks
python -m experiments.encoding_comparison    # one experiment
python -m experiments.run_all                # all experiments
python -m report.build_report                # rebuild the PDF (needs Chrome or Chromium)
```

## Learning resources

- Video: [What is quantum computing? — 3Blue1Brown](https://www.youtube.com/watch?v=RQWpF2Gb-gU)
- Study notes: [VQC / QNN Sphere Study Notes (PDF)](resources/VQC_QNN_Sphere_Study_Notes.pdf)
