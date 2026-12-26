"""Phase 2: continual learning without raw-example replay."""

from __future__ import annotations

import argparse

import numpy as np

from _common import accuracy, synthetic_task
from baselines import DynamicSparseNetwork, FixedMLP
from mnm import MNMGraph


def _prototype_predict(graph: MNMGraph, labels: dict[int, int], x: np.ndarray) -> np.ndarray:
    active = graph.active_nodes
    positions = np.stack([node.position for node in active])
    class_labels = np.array([labels.get(node.id, labels.get(next(iter(node.constituents), -1), 0)) for node in active])
    return class_labels[np.argmin(((x[:, None, :] - positions[None, :, :]) ** 2).sum(axis=2), axis=1)]


def run(seed: int = 7, quick: bool = False) -> dict[str, object]:
    samples = 72 if quick else 180
    epochs = 2 if quick else 6
    task_data = [synthetic_task(task, seed, samples=samples) for task in range(3)]
    fixed = FixedMLP(2, 16, 3, seed=seed, density=0.68)
    sparse = DynamicSparseNetwork(2, 16, 3, seed=seed, density=0.68)
    names = ["Fixed-Topology MLP", "Dynamic Sparse", "MNM Prototype Graph"]
    retention: dict[str, list[list[float]]] = {name: [] for name in names}
    mnm_graph: MNMGraph | None = None
    mnm_labels: dict[int, int] = {}
    for task_index, (train_x, train_y, _, _) in enumerate(task_data):
        for _ in range(epochs):
            fixed.fit_epoch(train_x, train_y, learning_rate=0.035)
            sparse.fit_epoch(train_x, train_y, learning_rate=0.035)
        if mnm_graph is None:
            mnm_graph = MNMGraph(dimension=2, merge_radius=0.07, growth_radius=0.55, split_displacement=0.18)
        for label in range(3):
            center = train_x[train_y == label].mean(axis=0)
            node_id = mnm_graph.add_node(center)
            mnm_graph.nodes[node_id].activation = 0.95
            mnm_labels[node_id] = label
            for prior_id, prior_label in list(mnm_labels.items()):
                if prior_label == label and prior_id != node_id:
                    mnm_graph.connect(node_id, prior_id, 0.8)
        # No training examples are retained; the model carries only class-level
        # concept nodes (one per class per task) as structural memory.
        current_scores: dict[str, list[float]] = {name: [] for name in names}
        for previous_task in range(task_index + 1):
            _, _, test_x, test_y = task_data[previous_task]
            current_scores["Fixed-Topology MLP"].append(accuracy(fixed.predict(test_x), test_y))
            current_scores["Dynamic Sparse"].append(accuracy(sparse.predict(test_x), test_y))
            current_scores["MNM Prototype Graph"].append(accuracy(_prototype_predict(mnm_graph, mnm_labels, test_x), test_y))
        for name in names:
            retention[name].append(current_scores[name])
    final_rows: dict[str, dict[str, float]] = {}
    for name, values in retention.items():
        matrix = np.full((3, 3), np.nan)
        for row_index, row in enumerate(values):
            matrix[row_index, :len(row)] = row
        t1_start, t1_final = float(matrix[0, 0]), float(matrix[2, 0])
        transfer = [matrix[2, task] - matrix[task, task] for task in range(2)]
        final_rows[name] = {
            "t1_after_t1": t1_start,
            "t1_after_t2": float(matrix[1, 0]),
            "t1_after_t3": t1_final,
            "t3_accuracy_after_t3": float(matrix[2, 2]),
            "backward_transfer": float(np.mean(transfer)),
            "forgetting": t1_start - t1_final,
        }
    fixed_counts = {"active_parameters": fixed.active_parameters, "macs_per_sample": fixed.macs_per_sample}
    sparse_counts = {"active_parameters": sparse.active_parameters, "macs_per_sample": sparse.macs_per_sample}
    return {
        "retention_by_task": {name: [[float(value) for value in row] for row in values] for name, values in retention.items()},
        "summary": final_rows,
        "baseline_costs": {"Fixed-Topology MLP": fixed_counts, "Dynamic Sparse": sparse_counts},
        "mnm_nodes": len(mnm_graph.active_nodes) if mnm_graph else 0,
        "epochs_per_task": epochs,
        "samples_per_task": samples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    result = run(seed=args.seed, quick=args.quick)
    for name, row in result["summary"].items():
        print(f"{name}: T1 after T3={row['t1_after_t3']:.3f}, "
              f"T3={row['t3_accuracy_after_t3']:.3f}, BWT={row['backward_transfer']:.3f}")
