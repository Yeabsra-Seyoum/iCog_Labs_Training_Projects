# Extra work: the Earth, mathematically and with qubits

**Not part of the required project.** It applies the same circuits to a real sphere-like object.
Full explanation: [report/Earth_Report.pdf](report/Earth_Report.pdf)

The key idea: **the number of qubit copies is the resolution of the Earth model.**

| Layer | What it adds | Copies needed |
|---|---|---|
| 1. Sphere | mean radius, 6,371 km | 0 |
| 2. Ellipsoid | 21.4 km difference between equator and pole | 2, exact |
| 3. Geoid | sea level bent by uneven mass, −104 m to +79 m | `n` copies reach degree `n` |

```
earth/          constants, shape, gravity, quantum circuit, maps
data/           EGM96 gravity coefficients and coastlines (see SOURCES.md)
experiments/    shape_layers, gravity_everywhere, quantum_earth
tests/          checks against published WGS84 values
results/        figures and tables
report/         build_report.py and Earth_Report.pdf
```

Run from the main project folder (`02_Variational_Quantum_Computing`):

```bash
python -m extra_work_earth.experiments.run_all
python -m extra_work_earth.report.build_report
```
