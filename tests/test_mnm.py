import numpy as np

from mnm import MNMGraph


def _compatible_pair() -> tuple[MNMGraph, int, int]:
    graph = MNMGraph(
        merge_radius=0.2,
        persistence_threshold=0.1,
        similarity_threshold=0.8,
        split_displacement=0.35,
        attraction=0,
        repulsion=0,
    )
    first = graph.add_node([0.0, 0.0])
    second = graph.add_node([0.05, 0.0])
    target = graph.add_node([1.0, 1.0])
    graph.connect(first, target, 0.8)
    graph.connect(second, target, 0.8)
    graph._pair_activation[tuple(sorted((first, second)))] = 0.9
    graph.set_activation(first, 0.8)
    graph.set_activation(second, 0.8)
    return graph, first, second


def test_distance_modulated_signal_decay() -> None:
    graph = MNMGraph(distance_scale=2.0, threshold_base=0.0, threshold_mass_scale=0.0)
    source, target = graph.add_node([0, 0]), graph.add_node([2, 0])
    graph.set_activation(source, 1.0)
    graph.connect(source, target, 1.0)
    assert np.isclose(graph.signal_decay(2.0), np.exp(-1.0))
    assert np.isclose(graph.propagate(source, target), np.exp(-1.0))


def test_inhibitory_edges_preserve_signed_signal() -> None:
    graph = MNMGraph(distance_scale=1.0, threshold_base=0.1, threshold_mass_scale=0.0)
    source, target = graph.add_node([0, 0]), graph.add_node([0.1, 0])
    graph.set_activation(source, 1.0)
    graph.connect(source, target, -1.0)
    assert graph.propagate(source, target) < 0


def test_attraction_repulsion_and_mass_inertia() -> None:
    graph = MNMGraph(attraction=0.1, repulsion=0.0, learning_decay=0.0)
    first = graph.add_node([0.0, 0.0], mass=1)
    second = graph.add_node([1.0, 0.0], mass=2)
    graph.connect(first, second, 1.0)
    graph.step(learning_rate=1.0)
    assert graph.nodes[first].position[0] > 0
    assert np.isclose(graph.nodes[second].position[0], 1.0 - graph.nodes[first].position[0] / 2)
    repulsive = MNMGraph(attraction=0, repulsion=0.1, learning_decay=0)
    left, right = repulsive.add_node([0, 0]), repulsive.add_node([1, 0])
    repulsive.step(learning_rate=1)
    assert repulsive.nodes[left].position[0] < 0 < repulsive.nodes[right].position[0]


def test_proximity_alone_does_not_merge_incompatible_nodes() -> None:
    graph, first, second = _compatible_pair()
    graph.nodes[second].position[0] = 0.04
    target = next(edge.target for edge in graph.active_edges if edge.source == second)
    graph.disconnect(second, target)
    graph._pair_activation[tuple(sorted((first, second)))] = 0.9
    assert graph.functional_similarity(first, second) == 0.0
    assert graph.try_merge(first, second) is None


def test_merge_preserves_child_pointers_and_mass() -> None:
    graph, first, second = _compatible_pair()
    macro_id = graph.try_merge(first, second)
    assert macro_id is not None
    macro = graph.nodes[macro_id]
    assert macro.constituents == {first, second}
    assert macro.mass == 2.0
    assert np.allclose(macro.position, [0.025, 0.0])
    assert not graph.nodes[first].active and not graph.nodes[second].active


def test_fission_displacement_prevents_immediate_remerge() -> None:
    graph, first, second = _compatible_pair()
    macro_id = graph.try_merge(first, second)
    assert macro_id is not None
    children = graph.try_split(macro_id, force=True)
    assert children == (first, second)
    assert graph.distance(first, second) > graph.merge_radius
    assert graph.try_merge(first, second) is None
