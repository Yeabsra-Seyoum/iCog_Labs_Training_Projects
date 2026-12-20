"""Models: a fully connected network built as a chain of layers

forward()  is the score function S = f(X; params),
backward() is backpropagation (the chain rule in reverse order),
loss()     joins them and adds the L2 penalty.
A network with layer_sizes=[784, 10] is the linear softmax classifier.
"""
import numpy as np

from .initialization import INITIALIZERS
from .layers import ACTIVATIONS, affine_backward, affine_forward
from .losses import LOSSES, l2_penalty


class MLP:
    def __init__(self, layer_sizes, activation="relu", init="he", loss="softmax", lam=0.0,
                 rng=None, dtype=np.float32):
        self.layer_sizes = list(layer_sizes)
        self.n_layers = len(layer_sizes) - 1
        self.activation = activation
        self.act_forward, self.act_backward = ACTIVATIONS[activation]
        self.loss_fn = LOSSES[loss]
        self.lam = lam
        self.params = {}
        for i, (n_in, n_out) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:]), start=1):  # Pair consecutive layer
            self.params[f"W{i}"] = INITIALIZERS[init](n_in, n_out, rng).astype(dtype)
            self.params[f"b{i}"] = np.zeros(n_out, dtype=dtype)

    def forward(self, X):
        """Score function. Returns the scores (N, C) and the caches needed by backward()."""
        caches, h = [], X
        for i in range(1, self.n_layers + 1):
            h, affine_cache = affine_forward(h, self.params[f"W{i}"], self.params[f"b{i}"])
            act_cache = None
            if i < self.n_layers:                                  # no activation on the output layer
                h, act_cache = self.act_forward(h)
            caches.append((affine_cache, act_cache))
        return h, caches

    def backward(self, dS, caches):
        """Backpropagation: gradients of the data loss for every parameter."""
        grads, dout = {}, dS
        for i in range(self.n_layers, 0, -1):
            affine_cache, act_cache = caches[i - 1]
            if act_cache is not None:
                dout = self.act_backward(dout, act_cache)
            dout, grads[f"W{i}"], grads[f"b{i}"] = affine_backward(dout, affine_cache)
        return grads

    def loss(self, X, y):
        """Total loss (data + L2) and the gradient for every parameter."""
        S, caches = self.forward(X)
        data_loss, dS = self.loss_fn(S, y)
        grads = self.backward(dS, caches)
        reg_loss, reg_grads = l2_penalty(self.params, self.lam)
        for k, g in reg_grads.items():
            grads[k] += g     # add the L2 gradient to the data gradient
        return data_loss + reg_loss, grads

    def scores(self, X):
        return self.forward(X)[0]  # forward return final score and cache, [0] choose the score

    def predict(self, X):
        return self.scores(X).argmax(axis=1)

    def hidden_activations(self, X):
        """Output of every hidden layer, for the activation histograms in the initialization study."""
        outputs, h = [], X
        for i in range(1, self.n_layers):
            h, _ = affine_forward(h, self.params[f"W{i}"], self.params[f"b{i}"])
            h, _ = self.act_forward(h)
            outputs.append(h)
        return outputs

    def num_params(self):
        return sum(p.size for p in self.params.values())

    def num_neurons(self):
        """Hidden neurons, and hidden + output neurons (the inputs are not neurons)."""
        hidden = sum(self.layer_sizes[1:-1])
        return hidden, hidden + self.layer_sizes[-1]


def linear_classifier(n_in=784, n_out=10, init="small_random", loss="softmax", lam=0.0, rng=None):
    """Linear softmax classifier S = XW + b, W of shape 784×10: 7,850 parameters."""
    return MLP([n_in, n_out], init=init, loss=loss, lam=lam, rng=rng)
