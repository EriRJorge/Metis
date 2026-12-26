"""Phase 3: controlled ablations of the MNM graph mechanisms."""

from __future__ import annotations

import argparse

import numpy as np

from _common import accuracy, macro_label, synthetic_task
from mnm import MNMGraph


def _predict(graph: MNMGraph, labels: dict[int, int], x: np.ndarray) -> np.ndarray:
    active = graph.active_nodes
    points = np.stack([node.position for node in active])
    classes = np.array([macro_label(graph, node.id, labels) for node in active])
    return classes[np.argmin(((x[:, None, :] - points[None, :, :]) ** 2).sum(axis=2), axis=1)]


def run(seed: int = 7, quick: bool = False) -> dict[str, object]:
    samples = 48 if quick else 90
    ticks_per_task = 3 if quick else 8
    variants = {
        "Full MNM": {"distance_decay": True, "coalescence": True, "fission": True},
        "No distance decay": {"distance_decay": False, "coalescence": True, "fission": True},
        "No compound coalescence": {"distance_decay": True, "coalescence": False, "fission": True},
        "No fission": {"distance_decay": True, "coalescence": True, "fission": False},
    }
    summary: dict[str, dict[str, float | int]] = {}
    for variant_index, (name, settings) in enumerate(variants.items()):
        graph = MNMGraph(
            distance_scale=0.7,
            growth_radius=0.18,
            merge_radius=0.15,
            persistence_threshold=0.07,
            similarity_threshold=0.25,
            split_variance_threshold=0.04,
            gradient_conflict_threshold=0.7,
            split_displacement=0.19,
            attraction=0.018,
            repulsion=0.003,
            learning_decay=0.0003,
            **settings,
        )
        labels: dict[int, int] = {}
        task_scores: list[float] = []
        first_test: tuple[np.ndarray, np.ndarray] | None = None
        total_ticks = 0
        for task in range(3):
            train_x, train_y, test_x, test_y = synthetic_task(task, seed + variant_index * 101, samples=samples)
            if task == 0:
                first_test = (test_x, test_y)
            anchors: dict[int, int] = {}
            for label in range(3):
                anchor_id = graph.add_node(train_x[train_y == label].mean(axis=0))
                labels[anchor_id] = label
                graph.nodes[anchor_id].activation = 0.94
                anchors[label] = anchor_id
            # Graph nodes retain learned concept prototypes, not a replay queue:
            # each sample becomes a low-dimensional structural node.
            for point, label in zip(train_x, train_y):
                node_id = graph.add_node(point)
                labels[node_id] = int(label)
                graph.nodes[node_id].activation = 0.94
                graph.connect(node_id, anchors[int(label)], 0.8)
                graph.connect(anchors[int(label)], node_id, 0.75)
            for tick in range(ticks_per_task):
                active = graph.active_nodes
                graph.step(stimuli={node.id: 0.94 for node in active}, learning_rate=0.55)
                # A deliberately nonstationary error stream exercises the
                # measurable fission trigger on coalesced nodes.
                for node in graph.active_nodes:
                    if node.constituents:
                        graph.observe_error(node.id, float((tick + task) % 2))
                total_ticks += 1
            task_scores.append(accuracy(_predict(graph, labels, test_x), test_y))
            assert first_test is not None
            t1_final = accuracy(_predict(graph, labels, first_test[0]), first_test[1])
        summary[name] = {
            "accuracy": task_scores[-1],
            "t1_accuracy_after_t1": task_scores[0],
                "t1_accuracy_after_t3": t1_final,
            "active_edges": len(graph.active_edges),
            "active_nodes": len(graph.active_nodes),
            "merges": graph.merge_count,
            "splits": graph.split_count,
            "oscillation_rate": (graph.merge_count + graph.split_count) / max(total_ticks, 1),
            "forgetting": task_scores[0] - t1_final,
        }
    return {"variants": summary, "ticks_per_task": ticks_per_task, "samples_per_task": samples}
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    result = run(seed=args.seed, quick=args.quick)
    for name, row in result["variants"].items():
        print(f"{name}: accuracy={row['accuracy']:.3f}, edges={row['active_edges']}, "
              f"merges={row['merges']}, splits={row['splits']}, forgetting={row['forgetting']:.3f}")
