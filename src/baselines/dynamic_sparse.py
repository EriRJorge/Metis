"""A NumPy SET-style sparse MLP with prune-and-regrow connectivity."""

from __future__ import annotations

import numpy as np

from .fixed_mlp import FixedMLP


class DynamicSparseNetwork(FixedMLP):
    """FixedMLP topology that periodically replaces weak edges with new ones."""

    def __init__(self, input_size: int, hidden_size: int, classes: int, *, seed: int = 0, density: float = 0.65) -> None:
        super().__init__(input_size, hidden_size, classes, seed=seed, density=density)
        self.rng = np.random.default_rng(seed + 1009)

    def rewire(self, prune_fraction: float = 0.1) -> None:
        for weights, mask in ((self.w1, self.mask1), (self.w2, self.mask2)):
            active = np.flatnonzero(mask)
            count = min(len(active), int(round(len(active) * prune_fraction)))
            if count == 0:
                continue
            weakest = active[np.argsort(np.abs(weights.ravel()[active]))[:count]]
            mask.ravel()[weakest] = 0
            dormant = np.flatnonzero(mask == 0)
            chosen = self.rng.choice(dormant, size=min(count, len(dormant)), replace=False)
            mask.ravel()[chosen] = 1
            weights.ravel()[chosen] = self.rng.normal(0, 0.05, len(chosen))
        self.mask1 *= 1.0
        self.mask2 *= 1.0

    def fit_epoch(self, x: np.ndarray, y: np.ndarray, *, learning_rate: float = 0.04, batch_size: int = 32) -> None:
        super().fit_epoch(x, y, learning_rate=learning_rate, batch_size=batch_size)
        self.rewire()
