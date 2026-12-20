"""7 - Architecture and activation functions

Default architecture 784 → 256 → 128 → 10 (235,146 parameters, 384 hidden neurons):
report MLP.num_params() and MLP.num_neurons()
Train it with Sigmoid and Tanh (Xavier init) and ReLU (He init).
Expected: ReLU converges fastest, Sigmoid slowest, Tanh in between.

Why Sigmoid is slowest: its derivative is at most 0.25, so the gradient shrinks at every layer,
and its outputs are all positive (not zero-centered), so the weight updates of one neuron share a sign.

Run from the project root:  python -m experiments.activation_comparison
(about 2 minutes: three full-data runs of 10 epochs)
"""
from neuralnet.config import make_rng
from neuralnet.data import load_preprocessed
from neuralnet.evaluation import epochs_to, print_table, save_table, summarize_history
from neuralnet.models import MLP
from neuralnet.optimizers import SGD
from neuralnet.plotting import plot_curves, save_figure
from neuralnet.training import train

ARCHITECTURE = [784, 256, 128, 10]
RUNS = {                                                         # activation: initialization
    "sigmoid": "xavier",
    "tanh": "xavier",
    "relu": "he",
}
CONFIG = {"epochs": 10, "batch_size": 128}
LR = 0.1


def describe_architecture(model):
    """Parameters per layer (n_in·n_out + n_out) and neuron counts."""
    print(f"{'layer':14s}{'weights':>10s}{'biases':>10s}{'parameters':>12s}")
    for n_in, n_out in zip(model.layer_sizes[:-1], model.layer_sizes[1:]):
        print(f"{f'{n_in} → {n_out}':14s}{n_in * n_out:>10,d}{n_out:>10,d}{n_in * n_out + n_out:>12,d}")
    hidden, total = model.num_neurons()
    print(f"{'total':14s}{'':>20s}{model.num_params():>12,d}")
    print(f"neurons: {hidden} hidden, {total} including the 10 outputs (inputs are not neurons)")
    return {"layer_sizes": model.layer_sizes, "parameters": int(model.num_params()),
            "hidden_neurons": hidden, "neurons_with_output": total}


def main():
    rng = make_rng()
    X_tr, X_va, y_train, y_val = load_preprocessed()              # train-only statistics (neuralnet/data.py)

    architecture = describe_architecture(MLP(ARCHITECTURE, rng=rng))

    losses, val_curves, results = {}, {}, {}
    for activation, init in RUNS.items():
        name = f"{activation} ({init})"
        print(f"\n--- {name} ---")
        model = MLP(ARCHITECTURE, activation=activation, init=init, rng=rng)
        history = train(model, SGD(lr=LR), CONFIG, X_tr, y_train, X_va, y_val, rng)
        losses[name] = history["loss"]
        val_curves[name] = history["val_acc"]
        results[name] = {**summarize_history(history),
                         "epochs_to_95%": epochs_to(history["val_acc"], 0.95),
                         "epochs_to_97%": epochs_to(history["val_acc"], 0.97)}

    print()
    print_table(results, ["train_acc", "val_acc", "gap", "time_per_epoch", "epochs_to_95%", "epochs_to_97%"])

    title = f"{' → '.join(map(str, ARCHITECTURE))}, SGD lr={LR}"
    save_figure(plot_curves(losses, "iteration", "training loss", f"Training loss by activation\n{title}",
                            smooth=50), "activation_loss_curves")
    save_figure(plot_curves(val_curves, "epoch", "validation accuracy",
                            f"Validation accuracy by activation\n{title}"), "activation_val_accuracy")
    save_table("activation_comparison", {"architecture": architecture, "runs": results})


if __name__ == "__main__":
    main()
