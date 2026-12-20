"""3 - Linear classifier baseline.

Softmax classifier S = XW + b (W: 784×10, 7,850 parameters) on centered + global std inputs,
trained with mini-batch SGD. Every later model is compared to its validation accuracy (~92%)

Run from the project root:  python -m experiments.linear_baseline
"""
from neuralnet.config import make_rng
from neuralnet.data import load_preprocessed
from neuralnet.evaluation import save_table, summarize_history
from neuralnet.models import linear_classifier
from neuralnet.optimizers import SGD
from neuralnet.plotting import plot_history, plot_templates, save_figure
from neuralnet.training import train

CONFIG = {"epochs": 10, "batch_size": 128}
LR = 0.1
LAM = 1e-4


def main():
    rng = make_rng()
    X_tr, X_va, y_train, y_val = load_preprocessed()              # train-only statistics (neuralnet/data.py)

    model = linear_classifier(lam=LAM, rng=rng)
    print("parameters:", model.num_params())                     # 784·10 + 10 = 7,850
    history = train(model, SGD(lr=LR), CONFIG, X_tr, y_train, X_va, y_val, rng)

    save_figure(plot_history(history, "Linear softmax classifier"), "linear_baseline_history")
    save_figure(plot_templates(model.params["W1"]), "linear_baseline_templates")
    save_table("linear_baseline", {"Linear softmax (baseline)": summarize_history(history)})


if __name__ == "__main__":
    main()
