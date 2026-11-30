"""Small, explicitly differentiated NumPy MLP used by the CPU pilot.

Hidden activations are tanh and the output is linear. Physics objectives supply
their derivative with respect to the network output. No numerical gradient is
used during training. This implementation is checked against finite differences.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-np.logaddexp(0.0, -x))


def softplus(x):
    return np.logaddexp(0.0, np.asarray(x, dtype=float))


@dataclass
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x):
        x = np.asarray(x, dtype=float)
        scale = x.std(axis=0)
        return cls(x.mean(axis=0), np.where(scale > 1e-12, scale, 1.0))

    def transform(self, x):
        return (np.asarray(x, dtype=float) - self.mean) / self.scale

    def inverse_transform(self, x):
        return np.asarray(x, dtype=float) * self.scale + self.mean


class MLP:
    def __init__(self, input_dim: int, hidden_dims: Sequence[int], output_dim: int,
                 seed: int = 0):
        self.dims = [int(input_dim), *[int(v) for v in hidden_dims], int(output_dim)]
        rng = np.random.default_rng(seed)
        self.parameters: list[np.ndarray] = []
        for d_in, d_out in zip(self.dims[:-1], self.dims[1:]):
            self.parameters.extend([
                rng.normal(0, np.sqrt(2.0 / (d_in + d_out)), (d_in, d_out)),
                np.zeros(d_out),
            ])
        self.gradients = [np.zeros_like(p) for p in self.parameters]
        self._m = [np.zeros_like(p) for p in self.parameters]
        self._v = [np.zeros_like(p) for p in self.parameters]
        self._step = 0
        self._cache = None

    @property
    def parameter_count(self):
        return int(sum(p.size for p in self.parameters))

    def forward(self, x, cache=True):
        a = np.asarray(x, dtype=float)
        if a.ndim != 2 or a.shape[1] != self.dims[0]:
            raise ValueError("Expected a two-dimensional design matrix.")
        activations = [a]
        n_layers = len(self.dims) - 1
        for layer in range(n_layers):
            a = a @ self.parameters[2 * layer] + self.parameters[2 * layer + 1]
            if layer < n_layers - 1:
                a = np.tanh(a)
            activations.append(a)
        if cache:
            self._cache = activations
        return a

    def predict(self, x):
        return self.forward(x, cache=False)

    def backward(self, grad_output):
        if self._cache is None:
            raise RuntimeError("Call forward(cache=True) before backward.")
        grad = np.asarray(grad_output, dtype=float)
        if grad.shape != self._cache[-1].shape:
            raise ValueError("Output derivative shape does not match predictions.")
        for layer in reversed(range(len(self.dims) - 1)):
            a_prev = self._cache[layer]
            self.gradients[2 * layer][...] = a_prev.T @ grad
            self.gradients[2 * layer + 1][...] = grad.sum(axis=0)
            if layer:
                grad = (grad @ self.parameters[2 * layer].T) * (1 - a_prev ** 2)
        return self.gradients

    def step(self, lr=0.003, clip_norm=10.0):
        if not all(np.all(np.isfinite(g)) for g in self.gradients):
            raise FloatingPointError("Nonfinite gradient.")
        norm = float(np.sqrt(sum(np.sum(g * g) for g in self.gradients)))
        factor = min(1.0, clip_norm / (norm + 1e-30)) if clip_norm else 1.0
        self._step += 1
        for p, g, m, v in zip(self.parameters, self.gradients, self._m, self._v):
            g = factor * g
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            m_hat = m / (1 - 0.9 ** self._step)
            v_hat = v / (1 - 0.999 ** self._step)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def train_batch(self, x, loss_grad_fn: Callable, lr=0.003, clip_norm=10.0):
        out = self.forward(x, cache=True)
        loss, grad = loss_grad_fn(out)
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite training objective.")
        self.backward(grad)
        self.step(lr=lr, clip_norm=clip_norm)
        return float(loss)

    def get_state(self):
        return [p.copy() for p in self.parameters]

    def set_state(self, state):
        if len(state) != len(self.parameters):
            raise ValueError("Parameter count mismatch.")
        for p, new in zip(self.parameters, state):
            if p.shape != np.asarray(new).shape:
                raise ValueError("Parameter shape mismatch.")
            p[...] = new

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, dims=np.asarray(self.dims),
                            **{f"p{i}": p for i, p in enumerate(self.parameters)})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            dims = data["dims"].astype(int).tolist()
            obj = cls(dims[0], dims[1:-1], dims[-1])
            obj.set_state([data[f"p{i}"] for i in range(len(obj.parameters))])
        return obj


def mse_loss_grad(pred, target):
    diff = np.asarray(pred) - np.asarray(target)
    return float(np.mean(diff ** 2)), 2 * diff / diff.size
