"""5 - Numerical gradient check (the gate before any big experiment)

Compares the analytic gradients from backpropagation with centered-difference gradients on a tiny
float64 network (15 → 10 → 3, 5 samples, λ > 0), for every activation and both losses.
Interpretation: < 1e-7 excellent; 1e-6 to 1e-5 acceptable (ReLU kinks); > 1e-3 means a bug.

Run from the project root:  python -m experiments.gradient_verification
"""
import numpy as np

from neuralnet.config import make_rng
from neuralnet.evaluation import save_table
from neuralnet.gradient_check import check_model_gradients
from neuralnet.models import MLP


def main():
    rng = make_rng()
    X = rng.standard_normal((5, 15))
    y = rng.integers(0, 3, size=5)
    results = {}
    for loss in ["softmax", "svm"]:
        for activation in ["relu", "sigmoid", "tanh"]:
            model = MLP([15, 10, 3], activation=activation, init="xavier", loss=loss, lam=1e-2,
                        rng=rng, dtype=np.float64)
            results[f"{loss} + {activation}"] = check_model_gradients(model, X, y)

    params = list(next(iter(results.values())))
    print(f"{'max relative error':22s}" + "".join(f"{p:>12s}" for p in params))
    for name, errors in results.items():
        print(f"{name:22s}" + "".join(f"{errors[p]:12.2e}" for p in params))
    worst = max(e for errors in results.values() for e in errors.values())
    print(f"\nworst error: {worst:.2e}  ->  {'PASS' if worst < 1e-5 else 'CHECK THE GRADIENTS'}")
    save_table("gradient_check", results)


if __name__ == "__main__":
    main()
