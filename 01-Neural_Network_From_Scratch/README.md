# Neural-Network-from-Scratch
Multi-layer neural network built from scratch in NumPy for MNIST, with a comparison to spiking neural networks.

## Results

| Model | Train | Validation | Test |
|---|---|---|---|
| Linear softmax (baseline) | 92.95% | 91.69% | 92.12% |
| **Final MLP** 784 → 512 → 256 → 10 | 100.00% | 98.21% | **98.41%** |

The final model uses ReLU with He initialization, softmax cross-entropy, λ = 1e-4, and Nesterov momentum (lr 0.05, halved every 8 epochs) with batch size 128 for 25 epochs.
Every choice was made on validation accuracy, and the test set was used once.
Backpropagation passes the numerical gradient check: the worst relative error is 4.4e-7.
Converted into integrate-and-fire spiking neurons, the MLP matches its own accuracy after about 10–20 time steps.

Deliverables:
- `NN_from_Scratch.ipynb`: runs every task in order (Restart & Run All, about 20 minutes)
- `report/Report.pdf`: the 3-page technical report
- `report/Slides.pdf`: the presentation

## Project structure

```
neuralnet/                      the library: NumPy only (sklearn only to download MNIST)
    config.py                   seed, paths, random generator
    data.py                     loading MNIST, 50k / 10k / 10k split
    preprocessing.py            centering and normalization (train statistics only)
    initialization.py           zeros, small random, Xavier, He, large
    layers.py                   forward and backward: affine, ReLU, Sigmoid, Tanh
    losses.py                   softmax cross-entropy, multiclass SVM, L2 penalty
    models.py                   MLP: score function (forward) and backpropagation (backward)
    optimizers.py               SGD, Momentum, Nesterov, Adam
    training.py                 the generic train() loop, returns a history dict
    evaluation.py               accuracy, confusion matrix, result tables
    gradient_check.py           numerical gradients and relative error
    baselines.py                NumPy SGDClassifier for the preprocessing comparison
    snn.py                      spike encoding, LIF neuron, surrogate gradient, ANN → SNN conversion
    plotting.py                 shared figures

experiments/                    one script per task, in project order
    data_split.py               1  load and split MNIST, sanity checks
    preprocessing_comparison.py 2  raw / scaled / centered / standardized inputs
    linear_baseline.py          3  linear softmax classifier (~92% val)
    gradient_verification.py    5  numerical gradient check (the gate)
    initialization_study.py     6  weight initialization schemes
    activation_comparison.py    7  architecture, Sigmoid / Tanh / ReLU
    loss_regularization.py      8  softmax vs SVM, λ sweep
    optimizer_comparison.py     9  SGD, Momentum, Nesterov, Adam
    hyperparameter_sensitivity.py 10  LR, λ, batch size, width, depth
    final_evaluation.py         11  final model, one-time test evaluation
    snn_comparison.py           12  ANN vs SNN: encodings, LIF, surrogate gradients, conversion

report/                         13  report and presentation (Report.pdf, Slides.pdf)

results/figures/                saved plots
results/tables/                 saved results (JSON), collected by the final evaluation
NN_from_Scratch.ipynb           the notebook: runs every experiment in order
```

Task 4 (building blocks) is the library itself: `layers.py`, `losses.py`, `models.py`.

## Running

From the project root, with the virtual environment:

```
pip install -r requirements.txt
python -m experiments.data_split          # any task, e.g. experiments.final_evaluation
```

Or open `NN_from_Scratch.ipynb` and choose Restart & Run All.
