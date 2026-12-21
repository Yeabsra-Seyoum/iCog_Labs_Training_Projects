"""Run every experiment in order and rebuild all figures and tables.

Run from the project root:  python -m experiments.run_all
"""
from experiments import (circuit_diagrams, classification, dataset_generation, depth_and_readout, encoding_comparison,
                         expressivity_limits, fourier_spectrum, optimization_failure, shot_noise)

STAGES = [circuit_diagrams, dataset_generation, encoding_comparison, optimization_failure, expressivity_limits,
          depth_and_readout, shot_noise, fourier_spectrum, classification]


def main():
    """Execute each experiment's main function."""
    for stage in STAGES:
        print(f"\n=== {stage.__name__} ===")
        stage.main()


if __name__ == "__main__":
    main()
