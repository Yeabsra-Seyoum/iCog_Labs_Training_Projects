"""Run every Earth experiment.

Run from the project root:  python -m extra_work_earth.experiments.run_all
"""
from extra_work_earth.experiments import earth_globes, gravity_everywhere, quantum_earth, shape_layers


def main():
    """Execute the stages in order."""
    for stage in (shape_layers, earth_globes, gravity_everywhere, quantum_earth):
        print(f"\n=== {stage.__name__} ===")
        stage.main()


if __name__ == "__main__":
    main()
