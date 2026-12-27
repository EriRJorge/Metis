"""Phase 4: online continual learning on the packaged handwritten-digits data."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
from sklearn.datasets import load_digits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if __package__:
    from ._common import mean_std, seed_everything, seed_values
else:
    from _common import mean_std, seed_everything, seed_values
from mnm import MNMGraph

TASK_CLASSES = ((0, 1), (2, 3), (4, 5))
INPUT_SIZE = 64
OUTPUT_SIZE = 6
EMBEDDING_SIZE = 16


def _digit_arrays() -> tuple[np.ndarray, np.ndarray]:
    loaded = load_digits(return_X_y=True)
    if not isinstance(loaded, tuple):
        raise RuntimeError("load_digits did not return feature and label arrays")
    return np.asarray(loaded[0]), np.asarray(loaded[1])


class DigitContinualTrainer:
    """One-pass class-incremental trainer; only the current task's train split is held."""

    def __init__(self, *, seed: int = 7, quick: bool = False) -> None:
        seed_everything(seed)
        self.seed = seed
        self.quick = quick
        self.max_per_class = 20 if quick else None
        self.task_index = 0
        self.cursor = 0
        self.completed = False
        self.task_sample_counts: dict[int, int] = {}
        self.task_train_x = np.empty((0, INPUT_SIZE), dtype=np.float64)
        self.task_train_y = np.empty(0, dtype=np.int64)
        self.task_test: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.task_boundaries: list[dict[str, Any]] = []
        self._load_test_partitions()
        self._load_training_task(0)
        self.graph, self.input_node_ids = self._build_graph()
        self.readout_bias = np.zeros(OUTPUT_SIZE, dtype=np.float64)

    def _class_partition(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        digit: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        indices = np.flatnonzero(labels == digit)
        rng = np.random.default_rng(self.seed + 104729 * (digit + 1))
        indices = rng.permutation(indices)
        if self.max_per_class is not None:
            indices = indices[:self.max_per_class]
        test_count = max(1, int(round(len(indices) * 0.25)))
        test_indices, train_indices = indices[:test_count], indices[test_count:]
        return (
            images[train_indices].reshape((-1, INPUT_SIZE)).astype(np.float64) / 16.0,
            labels[train_indices].astype(np.int64),
            images[test_indices].reshape((-1, INPUT_SIZE)).astype(np.float64) / 16.0,
            labels[test_indices].astype(np.int64),
        )

    def _load_test_partitions(self) -> None:
        images, labels = _digit_arrays()
        for task_id, digits in enumerate(TASK_CLASSES):
            parts = [self._class_partition(images, labels, digit)[2:] for digit in digits]
            self.task_test[task_id] = (
                np.concatenate([part[0] for part in parts]),
                np.concatenate([part[1] for part in parts]),
            )

    def _load_training_task(self, task_id: int) -> None:
        images, labels = _digit_arrays()
        parts = [self._class_partition(images, labels, digit)[:2] for digit in TASK_CLASSES[task_id]]
        features = np.concatenate([part[0] for part in parts])
        labels = np.concatenate([part[1] for part in parts])
        order = np.random.default_rng(self.seed + 65537 * (task_id + 1)).permutation(len(labels))
        self.task_train_x = features[order]
        self.task_train_y = labels[order]
        self.task_sample_counts[task_id] = len(labels)
        self.task_index = task_id
        self.cursor = 0

    def _build_graph(self) -> tuple[MNMGraph, list[int]]:
        rng = np.random.default_rng(self.seed + 31337)
        graph = MNMGraph(
            dimension=EMBEDDING_SIZE,
            distance_scale=6.0,
            growth_radius=2.8,
            merge_radius=0.42,
            growth_threshold=0.2,
            persistence_threshold=0.12,
            similarity_threshold=0.9,
            split_variance_threshold=0.12,
            gradient_conflict_threshold=0.3,
            split_displacement=0.62,
            attraction=0.035,
            repulsion=0.008,
            threshold_base=0.2,
            threshold_mass_scale=0.04,
            learning_decay=0.0001,
            hebbian_rate=0.0006,
            prune_threshold=1e-5,
            gradient_history_size=32,
            gradient_decay=0.9,
            cooldown_ticks=32,
        )
        input_node_ids: list[int] = []
        for pixel in range(INPUT_SIZE):
            row, column = divmod(pixel, 8)
            position = np.zeros(EMBEDDING_SIZE, dtype=np.float64)
            position[0] = (column - 3.5) / 3.5
            position[1] = (row - 3.5) / 3.5
            for axis in range(2, EMBEDDING_SIZE):
                position[axis] = 0.04 * np.sin((axis + 1) * (row + 1)) + 0.04 * np.cos((axis + 1) * (column + 1))
            input_node_ids.append(graph.add_node(position, role="input"))

        hidden_ids: list[int] = []
        for hidden_index in range(18):
            cluster = hidden_index // 6
            center = np.zeros(EMBEDDING_SIZE, dtype=np.float64)
            center[0] = (cluster - 1) * 1.2
            center[1] = (cluster % 2) * 0.6
            position = center + rng.normal(0.0, 0.07, EMBEDDING_SIZE)
            readout = np.full(OUTPUT_SIZE, 0.03) + rng.normal(0.0, 0.001, OUTPUT_SIZE)
            hidden_id = graph.add_node(position, output_weights=readout)
            hidden_ids.append(hidden_id)
            for input_id in input_node_ids:
                graph.connect(input_id, hidden_id, float(rng.normal(0.0, 0.13)))
        return graph, input_node_ids

    def _readout(self) -> tuple[np.ndarray, np.ndarray]:
        hidden = [node for node in self.graph.active_nodes if node.role != "input"]
        logits = self.readout_bias.copy()
        for node in hidden:
            if node.output_weights is not None:
                logits += node.activation * node.output_weights
        shifted = logits - float(np.max(logits))
        exp = np.exp(shifted)
        probabilities = exp / float(exp.sum())
        return logits, probabilities

    def _clamped(self, features: np.ndarray) -> dict[int, float]:
        return {
            node_id: float(value)
            for node_id, value in zip(self.input_node_ids, features, strict=True)
        }

    def _reset_hidden_activations(self) -> None:
        for node in self.graph.active_nodes:
            if node.role != "input":
                node.activation = 0.0

    def train_one(self) -> dict[str, Any]:
        if self.completed:
            return {"complete": True, "task": self.task_index}
        if self.cursor >= len(self.task_train_y):
            next_task = self.task_index + 1
            if next_task >= len(TASK_CLASSES):
                self.completed = True
                return {"complete": True, "task": self.task_index}
            self._load_training_task(next_task)

        features = self.task_train_x[self.cursor]
        label = int(self.task_train_y[self.cursor])
        task_at_start = self.task_index
        self.cursor += 1
        self._reset_hidden_activations()
        self.graph.step(clamped_activations=self._clamped(features), learning_rate=0.15)
        _, probabilities = self._readout()
        prediction = int(np.argmax(probabilities))
        loss = float(-np.log(max(float(probabilities[label]), np.finfo(np.float64).tiny)))
        residual = probabilities.copy()
        residual[label] -= 1.0

        for node in self.graph.active_nodes:
            if node.role == "input" or node.output_weights is None:
                continue
            gradient = node.activation * residual
            self.graph.observe_error(node.id, loss, gradient)
            node.output_weights -= 0.035 * gradient
        self.readout_bias -= 0.035 * residual
        self.graph._refresh_archive_ledgers()

        observed_nodes = [node for node in self.graph.active_nodes if node.role != "input"]
        event = {
            "step": self.graph.tick_count,
            "task": task_at_start + 1,
            "input_class": label,
            "predicted_class": prediction,
            "loss": loss,
            "active_nodes": len(self.graph.active_nodes),
            "merges": self.graph.merge_count,
            "splits": self.graph.split_count,
            "energy": self.graph.potential_energy(),
            "max_error_variance": max((node.error_variance for node in observed_nodes), default=0.0),
            "max_gradient_conflict": max(
                (self.graph.gradient_conflict(node.id) for node in observed_nodes),
                default=0.0,
            ),
        }
        self.graph.record_training_event(event)
        return event

    def pulse(self, features: list[float] | np.ndarray | None = None) -> dict[str, Any]:
        if features is None:
            sample = self.task_train_x[min(self.cursor, len(self.task_train_x) - 1)]
            label: int | None = int(self.task_train_y[min(self.cursor, len(self.task_train_y) - 1)])
        else:
            sample = np.asarray(features, dtype=np.float64)
            if sample.shape != (INPUT_SIZE,) or not np.all(np.isfinite(sample)):
                raise ValueError(f"features must be a finite vector of length {INPUT_SIZE}")
            sample = np.clip(sample, 0.0, 1.0)
            label = None
        self._reset_hidden_activations()
        trace = self.graph.activate(self._clamped(sample))
        _, probabilities = self._readout()
        event = {
            "step": self.graph.tick_count,
            "task": self.task_index + 1,
            "input_class": label,
            "predicted_class": int(np.argmax(probabilities)),
            "loss": None,
            "active_nodes": len(self.graph.active_nodes),
            "merges": self.graph.merge_count,
            "splits": self.graph.split_count,
            "energy": self.graph.potential_energy(),
            "kind": "pulse",
        }
        self.graph.record_training_event(event)
        return {"event": event, "propagation_trace": trace}

    def evaluate(self, task_id: int) -> float:
        features, labels = self.task_test[task_id]
        correct = 0
        for sample, label in zip(features, labels, strict=True):
            self._reset_hidden_activations()
            self.graph.activate(self._clamped(sample))
            _, probabilities = self._readout()
            correct += int(np.argmax(probabilities) == int(label))
        return correct / len(labels) if len(labels) else 0.0

    def snapshot(self) -> dict[str, Any]:
        snapshot = self.graph.export_snapshot()
        snapshot["dataset"] = {
            "name": "scikit-learn packaged handwritten digits",
            "classes": [list(classes) for classes in TASK_CLASSES],
            "current_task": self.task_index + 1,
            "task_cursor": self.cursor,
            "completed": self.completed,
            "raw_training_replay": False,
        }
        return snapshot


def run(seed: int = 7, quick: bool = False) -> dict[str, Any]:
    trainer = DigitContinualTrainer(seed=seed, quick=quick)
    boundaries: list[dict[str, Any]] = []
    for task_id in range(len(TASK_CLASSES)):
        if task_id:
            trainer._load_training_task(task_id)
        while trainer.cursor < len(trainer.task_train_y):
            trainer.train_one()
        accuracies = {
            f"T{seen + 1}": trainer.evaluate(seen)
            for seen in range(task_id + 1)
        }
        boundaries.append({
            "task": task_id + 1,
            "classes": list(TASK_CLASSES[task_id]),
            "accuracy_on_seen_tasks": accuracies,
            "active_nodes": len(trainer.graph.active_nodes),
            "merges": trainer.graph.merge_count,
            "splits": trainer.graph.split_count,
        })
    trainer.completed = True
    initial_t1 = boundaries[0]["accuracy_on_seen_tasks"]["T1"]
    final_t1 = boundaries[-1]["accuracy_on_seen_tasks"]["T1"]
    return {
        "dataset": "scikit-learn packaged handwritten digits (classes 0-5)",
        "task_boundaries": boundaries,
        "t1_accuracy_after_t1": initial_t1,
        "t1_accuracy_after_t3": final_t1,
        "t1_retention_change": final_t1 - initial_t1,
        "training_examples": sum(trainer.task_sample_counts.values()),
        "test_examples_per_task": {
            f"T{task_id + 1}": len(data[1])
            for task_id, data in trainer.task_test.items()
        },
        "quick": quick,
        "seed": seed,
        "snapshot": trainer.snapshot(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--seeds", type=int, default=5, help="Number of consecutive seeds to summarize (minimum 3)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    try:
        seeds = seed_values(args.seed, args.seeds)
    except ValueError as error:
        parser.error(str(error))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    runs = [run(seed=seed, quick=args.quick) for seed in seeds]
    result = copy.deepcopy(runs[0])
    snapshot = result.pop("snapshot")
    result["seeds"] = seeds
    result["seed_count"] = len(seeds)
    result["snapshot_seed"] = seeds[0]
    result["environment"] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor() or "unspecified CPU",
        "logical_cpu_count": os.cpu_count(),
        "device": "CPU",
    }
    result["per_seed"] = [
        {
            "seed": seed,
            "task_boundaries": run_result["task_boundaries"],
            "t1_accuracy_after_t1": run_result["t1_accuracy_after_t1"],
            "t1_accuracy_after_t3": run_result["t1_accuracy_after_t3"],
            "t1_retention_change": run_result["t1_retention_change"],
        }
        for seed, run_result in zip(seeds, runs, strict=True)
    ]
    for boundary_index, boundary in enumerate(result["task_boundaries"]):
        for task_key in boundary["accuracy_on_seen_tasks"]:
            values = [
                float(run_result["task_boundaries"][boundary_index]["accuracy_on_seen_tasks"][task_key])
                for run_result in runs
            ]
            boundary.setdefault("accuracy_std", {})[task_key] = mean_std(values)[1]
            boundary["accuracy_on_seen_tasks"][task_key] = mean_std(values)[0]
        for counter in ("active_nodes", "merges", "splits"):
            values = [float(run_result["task_boundaries"][boundary_index][counter]) for run_result in runs]
            boundary.setdefault("std", {})[counter] = mean_std(values)[1]
            boundary[counter] = mean_std(values)[0]
    for metric in ("t1_accuracy_after_t1", "t1_accuracy_after_t3", "t1_retention_change"):
        values = [float(run_result[metric]) for run_result in runs]
        result[f"{metric}_std"] = mean_std(values)[1]
        result[metric] = mean_std(values)[0]
    result["runtime_seconds"] = time.perf_counter() - started
    snapshot["run_metadata"] = {"seeds": seeds, "snapshot_seed": seeds[0], "aggregate_summary": True}
    metrics_path = args.output_dir / "phase4_real_data.json"
    snapshot_path = args.output_dir / "phase4_demo_snapshot.json"
    metrics_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    snapshot_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    print(f"Phase 4 ({'quick' if args.quick else 'full'}; seeds={seeds}):")
    for boundary in result["task_boundaries"]:
        print(
            f"T{boundary['task']} classes={boundary['classes']} "
            f"accuracy_mean={boundary['accuracy_on_seen_tasks']} "
            f"accuracy_std={boundary['accuracy_std']} "
            f"active_nodes={boundary['active_nodes']:.2f}±{boundary['std']['active_nodes']:.2f} "
            f"merges={boundary['merges']:.2f}±{boundary['std']['merges']:.2f} "
            f"splits={boundary['splits']:.2f}±{boundary['std']['splits']:.2f}"
        )
    print(
        f"T1 retention change: {result['t1_retention_change']:.3f} "
        f"± {result['t1_retention_change_std']:.3f} (sample SD)"
    )
    print(f"Metrics: {metrics_path}")
    print(f"Snapshot: {snapshot_path}")


if __name__ == "__main__":
    main()
