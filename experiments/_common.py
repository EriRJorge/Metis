"""Shared deterministic data and metric helpers for the experiment scripts."""

from __future__ import annotations

from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def seed_everything(seed: int) -> np.random.Generator:
    """Seed legacy and Python RNGs and return the run's primary Generator."""
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def seed_values(first_seed: int, count: int) -> list[int]:
    if count < 3:
        raise ValueError("scientific summaries require at least 3 seeds")
    if not 0 <= first_seed < 2**32 or first_seed + count > 2**32:
        raise ValueError("seed range must stay within [0, 2**32)")
    return list(range(first_seed, first_seed + count))


def mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("cannot summarize an empty sample")
    standard_deviation = float(np.std(array, ddof=1)) if array.size > 1 else 0.0
    return float(np.mean(array)), standard_deviation


def synthetic_task(task: int, seed: int, samples: int = 180, spread: float = 0.28) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a reproducible three-class task with task-specific concept drift."""
    rng = np.random.default_rng(seed + task * 7919)
    base = np.array([[-1.0, -0.15], [1.0, -0.15], [0.0, 1.0]])
    angle = task * 0.48
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    drift = np.array([0.28 * task, -0.16 * task])
    centers = base @ rotation.T + drift
    per_class = max(8, samples // 3)

    def draw(count: int) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for label, center in enumerate(centers):
            xs.append(rng.normal(center, spread, size=(count, 2)))
            ys.append(np.full(count, label, dtype=np.int64))
        x, y = np.concatenate(xs), np.concatenate(ys)
        order = rng.permutation(len(y))
        return x[order], y[order]

    train_x, train_y = draw(per_class)
    test_x, test_y = draw(max(12, per_class // 2))
    return train_x, train_y, test_x, test_y


def accuracy(predicted: np.ndarray, expected: np.ndarray) -> float:
    return float(np.mean(predicted == expected)) if len(expected) else 0.0


def normalized_mutual_information(labels: list[int], predicted: list[int]) -> float:
    """Compute NMI without scikit-learn."""
    if not labels:
        return 0.0
    _, left = np.unique(labels, return_inverse=True)
    _, right = np.unique(predicted, return_inverse=True)
    table = np.zeros((left.max() + 1, right.max() + 1), dtype=float)
    np.add.at(table, (left, right), 1)
    joint = table / table.sum()
    p_left, p_right = joint.sum(axis=1), joint.sum(axis=0)
    nz = joint > 0
    expected = p_left[:, None] * p_right[None, :]
    mutual_info = float(np.sum(joint[nz] * np.log(joint[nz] / expected[nz])))
    entropy_left = float(-np.sum(p_left[p_left > 0] * np.log(p_left[p_left > 0])))
    entropy_right = float(-np.sum(p_right[p_right > 0] * np.log(p_right[p_right > 0])))
    denom = np.sqrt(entropy_left * entropy_right)
    return mutual_info / denom if denom else 1.0


def leaf_ids(graph: object, node_id: int) -> list[int]:
    node = graph.nodes[node_id]
    if not node.constituents:
        return [node_id]
    return [leaf for child in node.constituents for leaf in leaf_ids(graph, child)]


def macro_label(graph: object, node_id: int, labels: dict[int, int]) -> int:
    leaves = leaf_ids(graph, node_id)
    return int(np.bincount([labels[leaf] for leaf in leaves]).argmax())
