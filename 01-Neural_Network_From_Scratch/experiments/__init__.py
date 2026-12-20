"""Experiment scripts, one per stage, built on the neuralnet library

Modules:
    data_split                  1  load MNIST, 50k / 10k / 10k split, sanity checks
    preprocessing_comparison    2  raw, [0, 1], centered, per-pixel std, global std inputs
    linear_baseline             3  softmax linear classifier baseline
    gradient_verification       5  numerical gradient check of backpropagation
    initialization_study        6  zeros, small random, Xavier, He initialization
    activation_comparison       7  architecture and Sigmoid / Tanh / ReLU activations
    loss_regularization         8  softmax vs SVM loss, L2 regularization sweep
    optimizer_comparison        9  SGD, Momentum, Nesterov, Adam
    hyperparameter_sensitivity  10 learning rate, λ, batch size, width, depth sweeps
    final_evaluation            11 final model trained on 50k, test set evaluation
    snn_comparison              12 spiking neural networks compared with the ANN
"""
