"""Neural network from scratch in NumPy, for MNIST

Modules:
    config          seed, paths
    data            loading MNIST, train / validation / test split
    preprocessing   centering and normalization
    initialization  weight initialization schemes
    layers          forward and backward of each layer (affine, ReLU, Sigmoid, Tanh)
    losses          softmax cross-entropy, multiclass SVM, L2 penalty
    models          MLP: score function (forward) and backpropagation (backward)
    optimizers      SGD, Momentum, Nesterov, Adam
    training        the generic train() loop
    evaluation      accuracy, confusion matrix, result tables
    gradient_check  numerical gradients and relative error
    baselines       NumPy SGDClassifier for the preprocessing comparison
    plotting        figures saved to results/figures
"""
