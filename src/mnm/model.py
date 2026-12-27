"""Dynamic graph primitives and operators for the Metis Neural Model."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any
import math

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass
class Node:
    """A node keeps its identity and children even when coalesced."""

    id: int
    position: FloatArray
    mass: float = 1.0
    constituents: set[int] = field(default_factory=set)
    activation: float = 0.0
    active: bool = True
    role: str = "hidden"
    output_weights: FloatArray | None = None
    error_variance: float = 0.0
    gradient_history: list[tuple[int, FloatArray]] = field(default_factory=list)
    error_mean: float = 0.0
    observations: int = 0


@dataclass
class Edge:
    """Directed sparse connection with a signed synaptic weight."""

    source: int
    target: int
    connected: int = 1
    weight: float = 0.0


class MNMGraph:
    """A small spatial dynamic graph with merge and fission operators.

    The model intentionally exposes its thresholds and graph state so that
    experiments can inspect and ablate the mechanisms.
    """

    def __init__(
        self,
        dimension: int = 2,
        *,
        distance_scale: float = 1.0,
        growth_radius: float = 0.7,
        merge_radius: float = 0.12,
        growth_threshold: float = 0.2,
        persistence_threshold: float = 0.35,
        similarity_threshold: float = 0.5,
        split_variance_threshold: float = 0.25,
        gradient_conflict_threshold: float = 0.55,
        split_displacement: float = 0.2,
        attraction: float = 0.06,
        repulsion: float = 0.02,
        threshold_base: float = 0.35,
        threshold_mass_scale: float = 0.04,
        learning_decay: float = 0.002,
        hebbian_rate: float = 0.02,
        prune_threshold: float = 1e-4,
        cooldown_ticks: int = 32,
        gradient_history_size: int = 32,
        gradient_decay: float = 0.9,
        coalescence: bool = True,
        fission: bool = True,
        distance_decay: bool = True,
    ) -> None:
        if dimension < 1:
            raise ValueError("dimension must be positive")
        if distance_scale <= 0 or merge_radius <= 0 or split_displacement <= merge_radius:
            raise ValueError("distance_scale and merge_radius must be positive; split_displacement must exceed merge_radius")
        if gradient_history_size < 1 or not 0 < gradient_decay <= 1 or cooldown_ticks < 0:
            raise ValueError("gradient history settings and cooldown must be valid")
        self.dimension = dimension
        self.distance_scale = distance_scale
        self.growth_radius = growth_radius
        self.merge_radius = merge_radius
        self.growth_threshold = growth_threshold
        self.persistence_threshold = persistence_threshold
        self.similarity_threshold = similarity_threshold
        self.split_variance_threshold = split_variance_threshold
        self.gradient_conflict_threshold = gradient_conflict_threshold
        self.split_displacement = split_displacement
        self.attraction = attraction
        self.repulsion = repulsion
        self.threshold_base = threshold_base
        self.threshold_mass_scale = threshold_mass_scale
        self.learning_decay = learning_decay
        self.hebbian_rate = hebbian_rate
        self.prune_threshold = prune_threshold
        self.cooldown_ticks = cooldown_ticks
        self.gradient_history_size = gradient_history_size
        self.gradient_decay = gradient_decay
        self.coalescence_enabled = coalescence
        self.fission_enabled = fission
        self.distance_decay_enabled = distance_decay
        self.nodes: dict[int, Node] = {}
        self.edges: dict[tuple[int, int], Edge] = {}
        self._next_id = 0
        self._pair_activation: dict[tuple[int, int], float] = {}
        self._pair_history: dict[tuple[int, int], list[float]] = {}
        self.merge_cooldowns: dict[tuple[int, int], int] = {}
        self.merge_archives: dict[int, dict[str, Any]] = {}
        self.energy_history: list[dict[str, Any]] = []
        self.structural_events: list[dict[str, Any]] = []
        self.training_events: list[dict[str, Any]] = []
        self.last_propagation: list[dict[str, float | int]] = []
        self.tick_count = 0
        self.merge_count = 0
        self.split_count = 0
        self.event_count = 0

    @property
    def active_nodes(self) -> list[Node]:
        return [node for node in self.nodes.values() if node.active]

    @property
    def active_edges(self) -> list[Edge]:
        return [
            edge for edge in self.edges.values()
            if edge.connected and self.nodes[edge.source].active and self.nodes[edge.target].active
        ]

    def add_node(
        self,
        position: NDArray[np.floating[Any]] | list[float],
        mass: float = 1.0,
        *,
        role: str = "hidden",
        output_weights: NDArray[np.floating[Any]] | list[float] | None = None,
    ) -> int:
        point = np.asarray(position, dtype=np.float64)
        if point.shape != (self.dimension,):
            raise ValueError(f"position must have shape ({self.dimension},)")
        if not np.all(np.isfinite(point)) or not math.isfinite(mass) or mass < 1:
            raise ValueError("structural mass must be at least 1")
        readout = None if output_weights is None else np.asarray(output_weights, dtype=np.float64)
        if readout is not None and (readout.ndim != 1 or not np.all(np.isfinite(readout))):
            raise ValueError("output_weights must be a finite vector")
        node_id = self._next_id
        self._next_id += 1
        self.nodes[node_id] = Node(
            node_id, point.copy(), float(mass), role=role,
            output_weights=None if readout is None else readout.copy(),
        )
        return node_id

    def set_activation(self, node_id: int, activation: float) -> None:
        self._require_active(node_id)
        self.nodes[node_id].activation = float(np.clip(activation, 0.0, 1.0))

    def connect(self, source: int, target: int, weight: float = 0.1) -> None:
        if source == target:
            return
        self._require_active(source)
        self._require_active(target)
        key = (source, target)
        if key in self.edges:
            edge = self.edges[key]
            edge.connected = 1
            edge.weight = float(weight)
        else:
            self.edges[key] = Edge(source, target, 1, float(weight))

    def disconnect(self, source: int, target: int) -> None:
        edge = self.edges.get((source, target))
        if edge is not None:
            edge.connected = 0

    def distance(self, first: int, second: int) -> float:
        return float(np.linalg.norm(self.nodes[first].position - self.nodes[second].position))

    def signal_decay(self, distance: float) -> float:
        scale = self.distance_scale if self.distance_decay_enabled else math.inf
        return math.exp(-distance / scale)

    def firing_threshold(self, mass: float) -> float:
        return self.threshold_base + self.threshold_mass_scale * math.log1p(max(0.0, mass - 1.0))

    def propagate(self, source: int, target: int, signal: float | None = None) -> float:
        edge = self.edges.get((source, target))
        if edge is None or not edge.connected or not self.nodes[source].active or not self.nodes[target].active:
            return 0.0
        source_node = self.nodes[source]
        amplitude = source_node.activation if signal is None else float(signal)
        return amplitude * edge.weight * self.signal_decay(self.distance(source, target))

    def functional_similarity(self, first: int, second: int) -> float:
        """Cosine similarity over outgoing weights on the shared target basis."""
        first_readout = self.nodes[first].output_weights
        second_readout = self.nodes[second].output_weights
        if first_readout is not None and second_readout is not None:
            if first_readout.shape != second_readout.shape:
                return 0.0
            denom = float(np.linalg.norm(first_readout) * np.linalg.norm(second_readout))
            return float(np.dot(first_readout, second_readout) / denom) if denom > 1e-12 else 0.0
        outgoing: dict[int, dict[int, float]] = {first: {}, second: {}}
        for edge in self.active_edges:
            if edge.source in outgoing and edge.target not in (first, second):
                outgoing[edge.source][edge.target] = edge.weight
        targets = set(outgoing[first]) | set(outgoing[second])
        if not targets:
            return 0.0
        left = np.array([outgoing[first].get(target, 0.0) for target in sorted(targets)])
        right = np.array([outgoing[second].get(target, 0.0) for target in sorted(targets)])
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        return float(np.dot(left, right) / denom) if denom > 1e-12 else 0.0

    def gradient_conflict(self, node_id: int) -> float:
        node = self.nodes[node_id]
        if not node.gradient_history:
            return 0.0
        size = len(node.gradient_history)
        weighted = [
            gradient * self.gradient_decay ** (size - index - 1)
            for index, (_, gradient) in enumerate(node.gradient_history)
        ]
        norm_sum = sum(float(np.linalg.norm(gradient)) for gradient in weighted)
        if norm_sum <= 1e-12:
            return 0.0
        gradient_sum = np.sum(weighted, axis=0)
        return float(np.clip(1.0 - np.linalg.norm(gradient_sum) / norm_sum, 0.0, 1.0))

    def observe_error(self, node_id: int, error: float, gradient: NDArray[np.floating[Any]] | None = None) -> float:
        self._require_active(node_id)
        node = self.nodes[node_id]
        observation = float(error)
        if not math.isfinite(observation):
            raise ValueError("error must be finite")
        rho = 0.1
        node.error_mean = (1.0 - rho) * node.error_mean + rho * observation
        delta = observation - node.error_mean
        node.error_variance = (1.0 - rho) * node.error_variance + rho * delta * delta
        node.observations += 1
        if gradient is not None:
            grad = np.asarray(gradient, dtype=np.float64)
            if grad.ndim != 1 or not np.all(np.isfinite(grad)):
                raise ValueError("gradient must be a finite vector")
            if node.gradient_history and node.gradient_history[-1][1].shape != grad.shape:
                raise ValueError("gradient width must remain constant for each node")
            node.gradient_history.append((self.tick_count, grad.copy()))
            node.gradient_history = node.gradient_history[-self.gradient_history_size:]
        archive = self.merge_archives.get(node_id)
        if archive is not None:
            archive["updates"]["observations"].append(
                {"tick": self.tick_count, "error": observation,
                 "gradient": None if gradient is None else np.asarray(gradient, dtype=np.float64).tolist()}
            )
        return node.error_variance

    @staticmethod
    def _edge_record(edge: Edge) -> dict[str, Any]:
        return {
            "source": edge.source,
            "target": edge.target,
            "connected": edge.connected,
            "weight": edge.weight,
        }

    @staticmethod
    def _node_record(node: Node) -> dict[str, Any]:
        return {
            "id": node.id,
            "position": node.position.tolist(),
            "mass": node.mass,
            "constituents": sorted(node.constituents),
            "activation": node.activation,
            "active": node.active,
            "role": node.role,
            "output_weights": None if node.output_weights is None else node.output_weights.tolist(),
            "error_variance": node.error_variance,
            "error_mean": node.error_mean,
            "observations": node.observations,
            "gradient_history": [
                {"tick": tick, "gradient": gradient.tolist()}
                for tick, gradient in node.gradient_history
            ],
        }

    def try_merge(self, first: int, second: int) -> int | None:
        """Merge only when proximity, persistent activation and compatibility pass."""
        if not self.coalescence_enabled or first == second:
            return None
        self._require_active(first)
        self._require_active(second)
        if self.nodes[first].role == "input" or self.nodes[second].role == "input":
            return None
        pair: tuple[int, int] = (min(first, second), max(first, second))
        if self.tick_count < self.merge_cooldowns.get(pair, 0):
            return None
        if self.distance(first, second) >= self.merge_radius:
            return None
        if self._pair_activation.get(pair, 0.0) <= self.persistence_threshold:
            return None
        if self.functional_similarity(first, second) <= self.similarity_threshold:
            return None
        self.merge_cooldowns.pop(pair, None)
        a, b = self.nodes[first], self.nodes[second]
        total_mass = a.mass + b.mass
        center = (a.position * a.mass + b.position * b.mass) / total_mass
        output_weights = None
        if a.output_weights is not None and b.output_weights is not None:
            if a.output_weights.shape != b.output_weights.shape:
                return None
            output_weights = a.output_weights + b.output_weights
        macro_id = self.add_node(center, total_mass, role="hidden", output_weights=output_weights)
        macro = self.nodes[macro_id]
        macro.constituents = {first, second}
        macro.activation = (a.activation * a.mass + b.activation * b.mass) / total_mass
        macro.error_mean = (a.error_mean * a.mass + b.error_mean * b.mass) / total_mass
        macro.error_variance = (a.error_variance * a.mass + b.error_variance * b.mass) / total_mass
        macro.observations = a.observations + b.observations
        if a.gradient_history and b.gradient_history:
            if a.gradient_history[-1][1].shape == b.gradient_history[-1][1].shape:
                gradients_by_tick: dict[int, FloatArray] = {}
                for tick, gradient in (*a.gradient_history, *b.gradient_history):
                    if tick in gradients_by_tick and gradients_by_tick[tick].shape == gradient.shape:
                        gradients_by_tick[tick] += gradient
                    else:
                        gradients_by_tick[tick] = gradient.copy()
                macro.gradient_history = [
                    (tick, gradients_by_tick[tick])
                    for tick in sorted(gradients_by_tick)
                ][-self.gradient_history_size:]

        children = (first, second)
        child_edges = [
            self._edge_record(edge) for edge in self.edges.values()
            if edge.source in children or edge.target in children
        ]
        combined: dict[tuple[str, int], list[Edge]] = {}
        for edge in self.edges.values():
            if (
                edge.connected and edge.target in children and edge.source not in children
                and self.nodes[edge.source].active
            ):
                combined.setdefault(("in", edge.source), []).append(edge)
            if (
                edge.connected and edge.source in children and edge.target not in children
                and self.nodes[edge.target].active
            ):
                combined.setdefault(("out", edge.target), []).append(edge)
        merged_external_edges: list[dict[str, Any]] = []
        for (direction, other), child_connections in combined.items():
            if not any(edge.connected for edge in child_connections):
                continue
            weight = float(sum(edge.weight for edge in child_connections))
            source, target = (other, macro_id) if direction == "in" else (macro_id, other)
            self.edges[(source, target)] = Edge(source, target, 1, weight)
            merged_external_edges.append({
                "direction": direction, "external_id": other, "weight": weight,
            })

        archive = {
            "schema_version": 1,
            "tick": self.tick_count,
            "macro_id": macro_id,
            "children": [self._node_record(a), self._node_record(b)],
            "child_edges": child_edges,
            "macro_at_merge": self._node_record(macro),
            "merged_external_edges": merged_external_edges,
            "updates": {"edge_deltas": {}, "readout_delta": [], "observations": []},
        }
        self.merge_archives[macro_id] = archive
        a.active = b.active = False
        for edge in self.edges.values():
            if edge.source in children or edge.target in children:
                edge.connected = 0
        for record in merged_external_edges:
            direction, other = record["direction"], record["external_id"]
            source, target = (other, macro_id) if direction == "in" else (macro_id, other)
            self.edges[(source, target)].connected = 1
        self.merge_count += 1
        self.event_count += 1
        self.structural_events.append({
            "tick": self.tick_count, "kind": "merge", "nodes": [first, second],
            "macro_id": macro_id, "energy": self.potential_energy(),
        })
        return macro_id

    def try_split(self, node_id: int, *, force: bool = False) -> tuple[int, int] | None:
        if not self.fission_enabled:
            return None
        self._require_active(node_id)
        macro = self.nodes[node_id]
        if not macro.constituents or macro.mass <= 1:
            return None
        conflict = self.gradient_conflict(node_id)
        variance_triggered = macro.error_variance > self.split_variance_threshold
        conflict_triggered = conflict > self.gradient_conflict_threshold
        if not force and not (
            variance_triggered or conflict_triggered
        ):
            return None
        children = sorted(macro.constituents)
        if len(children) != 2:
            return None
        archive = self.merge_archives.get(node_id)
        if archive is None:
            return None
        archived_children = {item["id"]: item for item in archive["children"]}
        left, right = (self.nodes[child] for child in children)
        left_record, right_record = (archived_children[child] for child in children)
        macro_record = archive["macro_at_merge"]
        left_position = np.asarray(left_record["position"], dtype=np.float64)
        right_position = np.asarray(right_record["position"], dtype=np.float64)
        macro_position = np.asarray(macro_record["position"], dtype=np.float64)
        translation = macro.position - macro_position
        direction = left_position - right_position
        norm = float(np.linalg.norm(direction))
        if norm < 1e-12:
            direction = np.zeros(self.dimension)
            direction[0] = 1.0
        else:
            direction /= norm
        left_share, right_share = left.mass / macro.mass, right.mass / macro.mass
        left.position = left_position + translation + direction * (self.split_displacement / 2)
        right.position = right_position + translation - direction * (self.split_displacement / 2)
        macro_activation_delta = macro.activation - float(macro_record["activation"])
        left.activation = float(left_record["activation"]) + left_share * macro_activation_delta
        right.activation = float(right_record["activation"]) + right_share * macro_activation_delta
        macro_weights_at_merge = macro_record["output_weights"]
        if macro.output_weights is not None and macro_weights_at_merge is not None:
            delta = macro.output_weights - np.asarray(macro_weights_at_merge, dtype=np.float64)
            left.output_weights = np.asarray(left_record["output_weights"], dtype=np.float64) + left_share * delta
            right.output_weights = np.asarray(right_record["output_weights"], dtype=np.float64) + right_share * delta

        for node, record, share in (
            (left, left_record, left_share), (right, right_record, right_share),
        ):
            node.mass = float(record["mass"])
            node.role = str(record["role"])
            node.constituents = set(record["constituents"])
            node.error_mean = float(record["error_mean"])
            node.error_variance = float(record["error_variance"])
            node.observations = int(record["observations"])
            node.gradient_history = [
                (int(item["tick"]), np.asarray(item["gradient"], dtype=np.float64))
                for item in record["gradient_history"]
            ][-self.gradient_history_size:]
            for update in archive["updates"]["observations"]:
                if update["gradient"] is not None:
                    gradient = np.asarray(update["gradient"], dtype=np.float64) * share
                    node.gradient_history.append((int(update["tick"]), gradient))
                    node.gradient_history = node.gradient_history[-self.gradient_history_size:]
                error = float(update["error"]) * share
                node.error_mean = 0.9 * node.error_mean + 0.1 * error
                delta_error = error - node.error_mean
                node.error_variance = 0.9 * node.error_variance + 0.1 * delta_error * delta_error
                node.observations += 1

        for edge in self.edges.values():
            if edge.source in children or edge.target in children:
                edge.connected = 0
        archived_edges = archive["child_edges"]
        for record in archived_edges:
            self.edges[(record["source"], record["target"])] = Edge(
                record["source"], record["target"], record["connected"], record["weight"],
            )

        current_macro_edges: dict[tuple[str, int], tuple[float, bool]] = {}
        for edge in self.edges.values():
            if edge.source == node_id and edge.target != node_id:
                current_macro_edges[("out", edge.target)] = (edge.weight, bool(edge.connected))
            elif edge.target == node_id and edge.source != node_id:
                current_macro_edges[("in", edge.source)] = (edge.weight, bool(edge.connected))
        original_by_direction: dict[tuple[str, int], dict[int, dict[str, Any]]] = {}
        for record in archived_edges:
            source, target = record["source"], record["target"]
            if source in children and target not in children:
                original_by_direction.setdefault(("out", target), {})[source] = record
            elif target in children and source not in children:
                original_by_direction.setdefault(("in", source), {})[target] = record
        for direction_key in set(current_macro_edges) | set(original_by_direction):
            direction, external_id = direction_key
            original = original_by_direction.get(direction_key, {})
            represented_at_merge = any(
                edge["direction"] == direction and edge["external_id"] == external_id
                for edge in archive["merged_external_edges"]
            )
            if direction_key not in current_macro_edges and not represented_at_merge:
                continue
            baseline_left = float(original.get(children[0], {}).get("weight", 0.0))
            baseline_right = float(original.get(children[1], {}).get("weight", 0.0))
            current, macro_connected = current_macro_edges.get(direction_key, (0.0, False))
            delta = current - baseline_left - baseline_right
            for child_id, baseline, share in (
                (children[0], baseline_left, left_share),
                (children[1], baseline_right, right_share),
            ):
                weight = baseline + share * delta
                source, target = (child_id, external_id) if direction == "out" else (external_id, child_id)
                connected = macro_connected and abs(weight) >= self.prune_threshold
                self.edges[(source, target)] = Edge(source, target, int(connected), weight)

        left.active = right.active = True
        macro.active = False
        for edge in self.edges.values():
            if edge.source == node_id or edge.target == node_id:
                edge.connected = 0
        self.merge_cooldowns[(children[0], children[1])] = self.tick_count + self.cooldown_ticks
        self.split_count += 1
        self.event_count += 1
        self.structural_events.append({
            "tick": self.tick_count, "kind": "split", "macro_id": node_id,
            "nodes": children, "energy": self.potential_energy(),
            "trigger": {
                "forced": force,
                "error_variance": macro.error_variance,
                "gradient_conflict": conflict,
                "variance_triggered": variance_triggered,
                "gradient_conflict_triggered": conflict_triggered,
            },
            "error_statistics": {
                str(child_id): {
                    "mean": self.nodes[child_id].error_mean,
                    "variance": self.nodes[child_id].error_variance,
                }
                for child_id in children
            },
        })
        return children[0], children[1]

    def _require_active(self, node_id: int) -> None:
        if node_id not in self.nodes or not self.nodes[node_id].active:
            raise ValueError(f"node {node_id} is not active")

    def _grow_edges(self) -> None:
        nodes = self.active_nodes
        for index, first in enumerate(nodes):
            if first.activation <= self.growth_threshold:
                continue
            for second in nodes[index + 1:]:
                if first.role == second.role == "input":
                    continue
                if second.activation <= self.growth_threshold or first.activation * second.activation <= self.growth_threshold:
                    continue
                if np.linalg.norm(first.position - second.position) < self.growth_radius:
                    if (first.id, second.id) not in self.edges or not self.edges[(first.id, second.id)].connected:
                        self.connect(first.id, second.id, 0.1)
                    if (second.id, first.id) not in self.edges or not self.edges[(second.id, first.id)].connected:
                        self.connect(second.id, first.id, 0.1)

    def _prune_edges(self, distances: dict[tuple[int, int], float] | None = None) -> None:
        for edge in self.edges.values():
            if not edge.connected or not self.nodes[edge.source].active or not self.nodes[edge.target].active:
                continue
            key = (edge.source, edge.target)
            d = self.distance(edge.source, edge.target) if distances is None else distances[key]
            pre = self.nodes[edge.source].activation
            post = self.nodes[edge.target].activation
            decay = self.learning_decay * (1.0 + d / self.distance_scale) * float(np.sign(edge.weight))
            edge.weight = float(np.clip(
                edge.weight + self.hebbian_rate * pre * post - decay,
                -1.5, 1.5,
            ))
        self._refresh_archive_ledgers()
        self._record_energy("learning")
        pruned: list[tuple[int, int]] = []
        for edge in self.edges.values():
            if (
                edge.connected
                and self.nodes[edge.source].active
                and self.nodes[edge.target].active
                and abs(edge.weight) < self.prune_threshold
            ):
                edge.connected = 0
                pruned.append((edge.source, edge.target))
        self._record_energy("pruning")
        if pruned:
            self.structural_events.append({
                "tick": self.tick_count, "kind": "prune", "edges": [list(edge) for edge in pruned],
                "energy": self.potential_energy(),
            })

    def potential_energy(self) -> float:
        """Return a force-consistent, Lyapunov-like instantaneous diagnostic."""
        nodes = self.active_nodes
        energy = 0.0
        for edge in self.active_edges:
            d = self.distance(edge.source, edge.target)
            source, target = self.nodes[edge.source], self.nodes[edge.target]
            coefficient = self.attraction * source.activation * target.activation * max(0.0, edge.weight)
            softening = 1e-6
            energy += coefficient * (d - softening * math.log1p(d / softening))
        for index, first in enumerate(nodes):
            for second in nodes[index + 1:]:
                d = self.distance(first.id, second.id)
                softening = 1e-6
                energy -= self.repulsion * (
                    math.log1p(d / softening) + softening / (d + softening) - 1.0
                )
        return float(energy)

    def _record_energy(self, stage: str) -> None:
        energy = self.potential_energy()
        previous = self.energy_history[-1]["energy"] if self.energy_history else energy
        self.energy_history.append({
            "tick": self.tick_count,
            "stage": stage,
            "energy": energy,
            "delta": energy - float(previous),
        })
        self.energy_history = self.energy_history[-1000:]

    def _refresh_archive_ledgers(self) -> None:
        active_macro_ids = {
            macro_id for macro_id in self.merge_archives if self.nodes[macro_id].active
        }
        edge_deltas: dict[int, dict[str, float]] = {macro_id: {} for macro_id in active_macro_ids}
        for edge in self.edges.values():
            if edge.source in active_macro_ids:
                edge_deltas[edge.source][f"out:{edge.target}"] = edge.weight
            if edge.target in active_macro_ids:
                edge_deltas[edge.target][f"in:{edge.source}"] = edge.weight
        for macro_id in active_macro_ids:
            archive = self.merge_archives[macro_id]
            macro = self.nodes[macro_id]
            base_edges = {
                (item["direction"], item["external_id"]): float(item["weight"])
                for item in archive["merged_external_edges"]
            }
            archive["updates"]["edge_deltas"] = {
                key: weight - base_edges.get((key.split(":", 1)[0], int(key.split(":", 1)[1])), 0.0)
                for key, weight in edge_deltas[macro_id].items()
            }
            base_readout = archive["macro_at_merge"]["output_weights"]
            if macro.output_weights is not None and base_readout is not None:
                archive["updates"]["readout_delta"] = (
                    macro.output_weights - np.asarray(base_readout, dtype=np.float64)
                ).tolist()

    def activate(
        self,
        clamped_activations: dict[int, float],
        *,
        stimuli: dict[int, float] | None = None,
    ) -> list[dict[str, float | int]]:
        """Run one synchronous signal-propagation sweep without learning."""
        stimuli = stimuli or {}
        for node_id, activation in clamped_activations.items():
            self._require_active(node_id)
            if self.nodes[node_id].role != "input":
                raise ValueError(f"node {node_id} is not an input node")
            if not math.isfinite(activation):
                raise ValueError("clamped activations must be finite")
        previous_activation = {node.id: node.activation for node in self.active_nodes}
        next_activation: dict[int, float] = {}
        active_edges = self.active_edges
        for node in self.active_nodes:
            if node.id in clamped_activations:
                next_activation[node.id] = float(np.clip(clamped_activations[node.id], 0.0, 1.0))
                continue
            if node.role == "input":
                next_activation[node.id] = 0.0
                continue
            incoming = 0.0
            for edge in active_edges:
                if edge.target == node.id:
                    amplitude = clamped_activations.get(edge.source, previous_activation[edge.source])
                    incoming += amplitude * edge.weight * self.signal_decay(self.distance(edge.source, node.id))
            z = incoming + stimuli.get(node.id, 0.0) - self.firing_threshold(node.mass)
            next_activation[node.id] = 1.0 / (1.0 + math.exp(-float(np.clip(z, -60.0, 60.0))))
        for node in self.active_nodes:
            node.activation = next_activation[node.id]
        self.last_propagation = [
            {
                "node_id": node.id,
                "incoming": sum(
                    clamped_activations.get(edge.source, previous_activation[edge.source])
                    * edge.weight * self.signal_decay(self.distance(edge.source, node.id))
                    for edge in active_edges if edge.target == node.id
                ),
                "activation": node.activation,
            }
            for node in self.active_nodes if node.role != "input"
        ]
        return self.last_propagation

    def step(
        self,
        *,
        stimuli: dict[int, float] | None = None,
        clamped_activations: dict[int, float] | None = None,
        learning_rate: float = 0.2,
    ) -> float:
        """Advance activation, EWMA gates, kinematics, growth and metabolism."""
        stimuli = stimuli or {}
        clamped_activations = clamped_activations or {}
        self._record_energy("before")
        self.activate(clamped_activations, stimuli=stimuli)
        current = self.active_nodes
        for index, first in enumerate(current):
            for second in current[index + 1:]:
                if first.role == "input" or second.role == "input":
                    continue
                key: tuple[int, int] = (min(first.id, second.id), max(first.id, second.id))
                product = first.activation * second.activation
                history = self._pair_history.setdefault(key, [])
                history.append(product)
                if len(history) > 32:
                    del history[:-32]
                average = 0.0
                for observation in history:
                    average = 0.9 * average + 0.1 * observation
                self._pair_activation[key] = average
        self._grow_edges()
        edge_distances = {
            (edge.source, edge.target): self.distance(edge.source, edge.target)
            for edge in self.active_edges
        }
        forces = {node.id: np.zeros(self.dimension) for node in self.active_nodes}
        active = self.active_nodes
        for index, first in enumerate(active):
            for second in active[index + 1:]:
                delta = second.position - first.position
                distance = max(float(np.linalg.norm(delta)), 1e-6)
                repulsive = self.repulsion * delta / ((distance + 1e-6) ** 2)
                forces[first.id] -= repulsive
                forces[second.id] += repulsive
        for edge in self.active_edges:
            source, target = self.nodes[edge.source], self.nodes[edge.target]
            delta = target.position - source.position
            distance = max(float(np.linalg.norm(delta)), 1e-6)
            force = (
                self.attraction * source.activation * target.activation
                * max(0.0, edge.weight) * delta / (distance + 1e-6)
            )
            forces[source.id] += force
            forces[target.id] -= force
        for node in self.active_nodes:
            if node.role != "input":
                node.position += learning_rate * forces[node.id] / node.mass
        self._record_energy("position")
        self._prune_edges(edge_distances)
        if self.coalescence_enabled:
            ids = [node.id for node in self.active_nodes]
            merged: set[int] = set()
            for index, first in enumerate(ids):
                if first in merged or first not in self.nodes or not self.nodes[first].active:
                    continue
                for second in ids[index + 1:]:
                    if second in merged or not self.nodes[second].active:
                        continue
                    if self.try_merge(first, second) is not None:
                        merged.update((first, second))
                        self._record_energy("merge")
                        break
        if self.fission_enabled:
            for node in list(self.active_nodes):
                if node.constituents and node.id not in merged:
                    if self.try_split(node.id) is not None:
                        self._record_energy("fission")
        self.tick_count += 1
        self.merge_cooldowns = {
            pair: eligible_tick
            for pair, eligible_tick in self.merge_cooldowns.items()
            if eligible_tick > self.tick_count
        }
        return self.potential_energy()

    def record_training_event(self, event: dict[str, Any]) -> None:
        """Append a JSON-compatible training summary without retaining examples."""
        self.training_events.append(dict(event))

    def export_snapshot(self) -> dict[str, Any]:
        """Return JSON-compatible state for the browser visualizer."""
        node_list = list(self.nodes.values())
        positions = np.stack([node.position for node in node_list]) if node_list else np.empty((0, self.dimension))
        if self.dimension <= 2:
            projected = np.pad(positions, ((0, 0), (0, max(0, 2 - self.dimension))))[:, :2]
        elif len(node_list) < 2:
            projected = np.zeros((len(node_list), 2), dtype=np.float64)
        else:
            centered = positions - positions.mean(axis=0, keepdims=True)
            _, _, components = np.linalg.svd(centered, full_matrices=False)
            projected = centered @ components[:2].T
            for column in range(projected.shape[1]):
                pivot = int(np.argmax(np.abs(projected[:, column])))
                if projected[pivot, column] < 0:
                    projected[:, column] *= -1
            if projected.shape[1] < 2:
                projected = np.pad(projected, ((0, 0), (0, 2 - projected.shape[1])))
        nodes = []
        for index, node in enumerate(node_list):
            record = self._node_record(node)
            record["display_position"] = projected[index].tolist()
            nodes.append(record)
        edges = [
            {"source": edge.source, "target": edge.target, "connected": edge.connected, "weight": edge.weight}
            for edge in self.active_edges
        ]
        active_mass = sum(node.mass for node in self.active_nodes)
        initial_count = max(1, sum(not node.constituents for node in self.nodes.values()))
        hierarchy = {
            "active_nodes": len(self.active_nodes),
            "total_nodes": len(self.nodes),
            "active_edges": len(edges),
            "merges": self.merge_count,
            "splits": self.split_count,
            "compression_ratio": len(self.active_nodes) / initial_count,
            "hierarchy_depth": max((self._depth(n.id) for n in self.active_nodes), default=0),
            "active_mass": active_mass,
        }
        return {
            "dimension": self.dimension,
            "tick": self.tick_count,
            "parameters": {
                "attraction": self.attraction,
                "repulsion": self.repulsion,
                "merge_radius": self.merge_radius,
                "distance_scale": self.distance_scale,
            },
            "nodes": nodes,
            "edges": edges,
            "energy": self.potential_energy(),
            "hierarchy": hierarchy,
            "archives": copy.deepcopy(list(self.merge_archives.values())),
            "cooldowns": [
                {"nodes": list(pair), "eligible_tick": eligible}
                for pair, eligible in sorted(self.merge_cooldowns.items())
            ],
            "energy_trace": copy.deepcopy(self.energy_history),
            "structural_events": copy.deepcopy(self.structural_events),
            "training_events": copy.deepcopy(self.training_events),
            "propagation_trace": copy.deepcopy(self.last_propagation),
        }

    def _depth(self, node_id: int) -> int:
        children = self.nodes[node_id].constituents
        return 0 if not children else 1 + max(self._depth(child) for child in children)
