"""Phase 1: symbolic clustering and graph compression."""

from __future__ import annotations

import argparse

import numpy as np

from _common import mean_std, seed_everything, seed_values, normalized_mutual_information
from mnm import MNMGraph


def run(seed: int = 7, quick: bool = False) -> dict[str, object]:
    rng = seed_everything(seed)
    initial_count = 60 if quick else 250
    ticks = 20 if quick else 65
    cluster_count = 5
    centers = np.array([[-1.0, -0.7], [0.0, 1.0], [1.0, -0.6], [-1.2, 0.9], [1.1, 0.9]])
    labels = np.arange(initial_count) % cluster_count
    rng.shuffle(labels)
    positions = centers[labels] + rng.normal(0, 0.09, (initial_count, 2))
    graph = MNMGraph(
        distance_scale=0.8,
        growth_radius=0.42,
        merge_radius=0.17 if not quick else 0.19,
        growth_threshold=0.15,
        persistence_threshold=0.28,
        similarity_threshold=0.7,
        split_displacement=0.2,
        attraction=0.008,
        repulsion=0.0002,
        learning_decay=0.0004,
    )
    label_by_node = {index: int(label) for index, label in enumerate(labels)}
    for point in positions:
        graph.add_node(point)
    for node in graph.active_nodes:
        node.activation = 0.92
    # Same-cluster nodes share an outgoing signature, giving the compatibility
    # gate a real functional signal instead of bypassing it in the experiment.
    anchors: dict[int, int] = {}
    for label in range(cluster_count):
        anchor = int(np.flatnonzero(labels == label)[0])
        anchors[label] = anchor
    for node_id, label in label_by_node.items():
        anchor = anchors[label]
        if node_id != anchor:
            graph.connect(node_id, anchor, 0.85)
            graph.connect(anchor, node_id, 0.75)
    records: list[dict[str, float | int]] = []
    for tick in range(ticks + 1):
        active = graph.active_nodes
        truth: list[int] = []
        pred: list[int] = []
        for node in active:
            leaves = [leaf for leaf in _leaves(graph, node.id)]
            truth.extend(label_by_node[leaf] for leaf in leaves)
            pred.extend([node.id] * len(leaves))
        nmi = normalized_mutual_information(truth, pred)
        records.append({
            "tick": tick,
            "active_nodes": len(active),
            "compression_ratio": len(active) / initial_count,
            "active_edges": len(graph.active_edges),
            "nmi": nmi,
            "energy": graph.potential_energy(),
            "merges": graph.merge_count,
            "splits": graph.split_count,
        })
        if tick < ticks:
            graph.step(stimuli={node.id: 0.92 for node in active}, learning_rate=0.6)
    return {
        "initial_nodes": initial_count,
        "ticks": ticks,
        "records": records,
        "snapshot": graph.export_snapshot(),
    }


def _leaves(graph: MNMGraph, node_id: int) -> list[int]:
    children = graph.nodes[node_id].constituents
    return [node_id] if not children else [leaf for child in children for leaf in _leaves(graph, child)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--seeds", type=int, default=5, help="Number of consecutive seeds to summarize (minimum 3)")
    args = parser.parse_args()
    try:
        seeds = seed_values(args.seed, args.seeds)
    except ValueError as error:
        parser.error(str(error))
    runs = [run(seed=seed, quick=args.quick) for seed in seeds]
    final = [result["records"][-1] for result in runs]
    print(f"Phase 1 ({'quick' if args.quick else 'full'}; seeds={seeds}):")
    for key, label in (
        ("active_nodes", "active nodes"), ("compression_ratio", "compression"),
        ("active_edges", "active edges"), ("nmi", "NMI"), ("energy", "U"),
    ):
        mean, std = mean_std([float(row[key]) for row in final])
        print(f"  {label}: {mean:.3f} ± {std:.3f}")
