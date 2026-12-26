"""A small two-layer NumPy MLP with a fixed sparse topology."""

from __future__ import annotations

import numpy as np


class FixedMLP:
    """Two-layer classifier whose initial connection mask never changes.

    The fixed mask is shared in shape and density with DynamicSparseNetwork,
    making active parameters and per-sample multiply-accumulates comparable.
    """

    def __init__(self, input_size: int, hidden_size: int, classes: int, *, seed: int = 0, density: float = 0.65) -> None:
        rng = np.random.default_rng(seed)
        self.input_size, self.hidden_size, self.classes = input_size, hidden_size, classes
        self.w1 = rng.normal(0, np.sqrt(2 / input_size), (input_size, hidden_size))
        self.w2 = rng.normal(0, np.sqrt(2 / hidden_size), (hidden_size, classes))
        self.b1 = np.zeros(hidden_size)
        self.b2 = np.zeros(classes)
        self.mask1 = (rng.random(self.w1.shape) < density).astype(float)
        self.mask2 = (rng.random(self.w2.shape) < density).astype(float)
        self._match_density()

    def _match_density(self) -> None:
        """Ensure the two baseline masks have the same rounded density."""
        total = self.mask1.size + self.mask2.size
        active = max(1, round(total * float(np.mean(np.concatenate((self.mask1.ravel(), self.mask2.ravel()))))))
        flat = np.concatenate((self.mask1.ravel(), self.mask2.ravel()))
        if int(flat.sum()) > active:
            flat[np.flatnonzero(flat)[:int(flat.sum()) - active]] = 0
        elif int(flat.sum()) < active:
            zeros = np.flatnonzero(flat == 0)
            flat[zeros[:active - int(flat.sum())]] = 1
        split = self.mask1.size
        self.mask1 = flat[:split].reshape(self.w1.shape)
        self.mask2 = flat[split:].reshape(self.w2.shape)

    @property
    def active_parameters(self) -> int:
        return int(self.mask1.sum() + self.mask2.sum() + self.b1.size + self.b2.size)

    @property
    def macs_per_sample(self) -> int:
        return int(self.mask1.sum() + self.mask2.sum())

    def logits(self, x: np.ndarray) -> np.ndarray:
        hidden = np.tanh(x @ (self.w1 * self.mask1) + self.b1)
        return hidden @ (self.w2 * self.mask2) + self.b2

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.logits(x), axis=1)

    def fit_epoch(self, x: np.ndarray, y: np.ndarray, *, learning_rate: float = 0.04, batch_size: int = 32) -> None:
        for start in range(0, len(x), batch_size):
            xb, yb = x[start:start + batch_size], y[start:start + batch_size]
            if len(xb) == 0:
                continue
            probabilities = _softmax(self.logits(xb))
            probabilities[np.arange(len(yb)), yb] -= 1.0
            probabilities /= len(yb)
            hidden = np.tanh(xb @ (self.w1 * self.mask1) + self.b1)
            grad_w2 = hidden.T @ probabilities * self.mask2
            grad_b2 = probabilities.sum(axis=0)
            grad_hidden = (probabilities @ (self.w2 * self.mask2).T) * (1 - hidden**2)
            grad_w1 = xb.T @ grad_hidden * self.mask1
            grad_b1 = grad_hidden.sum(axis=0)
            self.w2 -= learning_rate * grad_w2
            self.b2 -= learning_rate * grad_b2
            self.w1 -= learning_rate * grad_w1
            self.b1 -= learning_rate * grad_b1


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)
