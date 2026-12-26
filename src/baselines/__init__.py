"""Lightweight NumPy baselines for MNM experiments."""

from .fixed_mlp import FixedMLP
from .dynamic_sparse import DynamicSparseNetwork

__all__ = ["FixedMLP", "DynamicSparseNetwork"]
