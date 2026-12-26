"""Dynamic graph primitives and operators for the Metis Neural Model."""

from __future__ import annotations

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
    error_variance: float = 0.0
    gradient_sum: FloatArray | None = None
    gradient_norm_sum: float = 0.0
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
        coalescence: bool = True,
        fission: bool = True,
        distance_decay: bool = True,
    ) -> None:
        if dimension not in (2, 3):
            raise ValueError("dimension must be 2 or 3")
        if distance_scale <= 0 or merge_radius <= 0 or split_displacement <= merge_radius:
            raise ValueError("distance_scale and merge_radius must be positive; split_displacement must exceed merge_radius")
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
        self.coalescence_enabled = coalescence
        self.fission_enabled = fission
        self.distance_decay_enabled = distance_decay
        self.nodes: dict[int, Node] = {}
        self.edges: dict[tuple[int, int], Edge] = {}
        self._next_id = 0
        self._pair_activation: dict[tuple[int, int], float] = {}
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

    def add_node(self, position: NDArray[np.floating[Any]] | list[float], mass: float = 1.0) -> int:
        point = np.asarray(position, dtype=np.float64)
        if point.shape != (self.dimension,):
            raise ValueError(f"position must have shape ({self.dimension},)")
        if mass < 1:
            raise ValueError("structural mass must be at least 1")
        node_id = self._next_id
        self._next_id += 1
        self.nodes[node_id] = Node(node_id, point.copy(), float(mass), gradient_sum=np.zeros(self.dimension))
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
        source_node, target_node = self.nodes[source], self.nodes[target]
        amplitude = source_node.activation if signal is None else float(signal)
        received = amplitude * edge.weight * self.signal_decay(self.distance(source, target))
        return received if abs(received) >= self.firing_threshold(target_node.mass) else 0.0

    def functional_similarity(self, first: int, second: int) -> float:
        """Cosine similarity over outgoing weights on the shared target basis."""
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
        if node.gradient_norm_sum <= 1e-12 or node.gradient_sum is None:
            return 0.0
        return float(np.clip(1.0 - np.linalg.norm(node.gradient_sum) / node.gradient_norm_sum, 0.0, 1.0))

    def observe_error(self, node_id: int, error: float, gradient: NDArray[np.floating[Any]] | None = None) -> float:
        self._require_active(node_id)
        node = self.nodes[node_id]
        node.observations += 1
        delta = float(error) - node.error_mean
        node.error_mean += delta / node.observations
        node.error_variance += (delta * (float(error) - node.error_mean) - node.error_variance) / node.observations
        if gradient is not None:
            grad = np.asarray(gradient, dtype=np.float64)
            if grad.shape != (self.dimension,):
                raise ValueError(f"gradient must have shape ({self.dimension},)")
            assert node.gradient_sum is not None
            node.gradient_sum += grad
            node.gradient_norm_sum += float(np.linalg.norm(grad))
        return node.error_variance

    def try_merge(self, first: int, second: int) -> int | None:
        """Merge only when proximity, persistent activation and compatibility pass."""
        if not self.coalescence_enabled or first == second:
            return None
        self._require_active(first)
        self._require_active(second)
        pair = tuple(sorted((first, second)))
        if self.distance(first, second) >= self.merge_radius:
            return None
        if self._pair_activation.get(pair, 0.0) <= self.persistence_threshold:
            return None
        if self.functional_similarity(first, second) <= self.similarity_threshold:
            return None
        a, b = self.nodes[first], self.nodes[second]
        total_mass = a.mass + b.mass
        center = (a.position * a.mass + b.position * b.mass) / total_mass
        macro_id = self.add_node(center, total_mass)
        macro = self.nodes[macro_id]
        macro.constituents = {first, second}
        macro.activation = (a.activation * a.mass + b.activation * b.mass) / total_mass
        a.active = b.active = False
        for edge in self.edges.values():
            if edge.source in (first, second) or edge.target in (first, second):
                edge.connected = 0
        # Retain a macro-level version of all external directed connections.
        combined: dict[tuple[int, str], list[float]] = {}
        for edge in list(self.edges.values()):
            if edge.source in (first, second) and self.nodes[edge.target].active:
                combined.setdefault((edge.target, "in"), []).append(edge.weight)
            if edge.target in (first, second) and self.nodes[edge.source].active:
                combined.setdefault((edge.source, "out"), []).append(edge.weight)
        for (other, direction), weights in combined.items():
            if direction == "in":
                self.edges[(macro_id, other)] = Edge(macro_id, other, 1, float(np.mean(weights)))
            else:
                self.edges[(other, macro_id)] = Edge(other, macro_id, 1, float(np.mean(weights)))
        self.merge_count += 1
        self.event_count += 1
        return macro_id

    def try_split(self, node_id: int, *, force: bool = False) -> tuple[int, int] | None:
        if not self.fission_enabled:
            return None
        self._require_active(node_id)
        macro = self.nodes[node_id]
        if not macro.constituents or macro.mass <= 1:
            return None
        if not force and not (
            macro.error_variance > self.split_variance_threshold
            or self.gradient_conflict(node_id) > self.gradient_conflict_threshold
        ):
            return None
        children = sorted(macro.constituents)
        if len(children) != 2:
            return None
        left, right = (self.nodes[child] for child in children)
        direction = left.position - right.position
        norm = float(np.linalg.norm(direction))
        if norm < 1e-12:
            direction = np.zeros(self.dimension)
            direction[0] = 1.0
        else:
            direction /= norm
        midpoint = macro.position.copy()
        left.position = midpoint + direction * (self.split_displacement / 2)
        right.position = midpoint - direction * (self.split_displacement / 2)
        left.active = right.active = True
        macro.active = False
        self.split_count += 1
        self.event_count += 1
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
                if second.activation <= self.growth_threshold or first.activation * second.activation <= self.growth_threshold:
                    continue
                if np.linalg.norm(first.position - second.position) < self.growth_radius:
                    if (first.id, second.id) not in self.edges or not self.edges[(first.id, second.id)].connected:
                        self.connect(first.id, second.id, 0.1)
                    if (second.id, first.id) not in self.edges or not self.edges[(second.id, first.id)].connected:
                        self.connect(second.id, first.id, 0.1)

    def _prune_edges(self) -> None:
        for edge in self.edges.values():
            if not edge.connected or not self.nodes[edge.source].active or not self.nodes[edge.target].active:
                continue
            d = self.distance(edge.source, edge.target)
            edge.weight *= max(0.0, 1.0 - self.learning_decay * (1.0 + d / self.distance_scale))
            if abs(edge.weight) < 1e-4:
                edge.connected = 0

    def potential_energy(self) -> float:
        nodes = self.active_nodes
        energy = 0.0
        for edge in self.active_edges:
            d = self.distance(edge.source, edge.target)
            energy += 0.5 * abs(edge.weight) * d * d
        for index, first in enumerate(nodes):
            for second in nodes[index + 1:]:
                d = max(self.distance(first.id, second.id), 1e-6)
                energy += self.repulsion / (d + 0.08)
        return float(energy)

    def step(self, *, stimuli: dict[int, float] | None = None, learning_rate: float = 0.2) -> float:
        """Advance activation, EWMA gates, kinematics, growth and metabolism."""
        stimuli = stimuli or {}
        nodes = self.active_nodes
        previous = {node.id: node.position.copy() for node in nodes}
        next_activation: dict[int, float] = {}
        for node in nodes:
            incoming = sum(self.propagate(edge.source, node.id) for edge in self.active_edges if edge.target == node.id)
            drive = max(0.0, incoming + stimuli.get(node.id, 0.0))
            next_activation[node.id] = float(np.clip(0.72 * node.activation + 0.28 * drive, 0, 1))
        for node in nodes:
            node.activation = next_activation[node.id]
        current = self.active_nodes
        for index, first in enumerate(current):
            for second in current[index + 1:]:
                key = tuple(sorted((first.id, second.id)))
                product = first.activation * second.activation
                self._pair_activation[key] = 0.9 * self._pair_activation.get(key, 0.0) + 0.1 * product
        self._grow_edges()
        forces = {node.id: np.zeros(self.dimension) for node in self.active_nodes}
        active = self.active_nodes
        for index, first in enumerate(active):
            for second in active[index + 1:]:
                delta = second.position - first.position
                distance = max(float(np.linalg.norm(delta)), 1e-6)
                unit = delta / distance
                # Softening prevents near-coincident nodes from receiving an
                # unbounded impulse while preserving short-range repulsion.
                repulsive = self.repulsion / ((distance + 0.08) ** 2)
                forces[first.id] -= repulsive * unit
                forces[second.id] += repulsive * unit
        for edge in self.active_edges:
            source, target = self.nodes[edge.source], self.nodes[edge.target]
            delta = target.position - source.position
            distance = max(float(np.linalg.norm(delta)), 1e-6)
            force = self.attraction * edge.weight * self.signal_decay(distance) * delta
            forces[source.id] += force
            forces[target.id] -= force
        for node in self.active_nodes:
            node.position += learning_rate * forces[node.id] / node.mass
        self._prune_edges()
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
                        break
        if self.fission_enabled:
            for node in list(self.active_nodes):
                if node.constituents:
                    self.try_split(node.id)
        self.tick_count += 1
        return self.potential_energy()

    def export_snapshot(self) -> dict[str, Any]:
        """Return JSON-compatible state for the browser visualizer."""
        nodes = [
            {
                "id": node.id,
                "position": node.position.tolist(),
                "mass": node.mass,
                "constituents": sorted(node.constituents),
                "activation": node.activation,
                "active": node.active,
                "error_variance": node.error_variance,
            }
            for node in self.nodes.values()
        ]
        edges = [
            {"source": edge.source, "target": edge.target, "connected": edge.connected, "weight": edge.weight}
            for edge in self.edges.values()
            if edge.connected and self.nodes[edge.source].active and self.nodes[edge.target].active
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
            "nodes": nodes,
            "edges": edges,
            "energy": self.potential_energy(),
            "hierarchy": hierarchy,
        }

    def _depth(self, node_id: int) -> int:
        children = self.nodes[node_id].constituents
        return 0 if not children else 1 + max(self._depth(child) for child in children)
