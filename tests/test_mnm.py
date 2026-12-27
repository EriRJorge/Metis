import numpy as np
import pytest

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


@pytest.mark.parametrize("failed_gate", ["proximity", "persistence", "compatibility"])
def test_merge_rejects_each_failed_compound_gate(failed_gate: str) -> None:
    graph, first, second = _compatible_pair()
    pair = tuple(sorted((first, second)))
    if failed_gate == "proximity":
        graph.nodes[second].position[0] = 0.25
    elif failed_gate == "persistence":
        graph._pair_activation[pair] = graph.persistence_threshold
    else:
        graph.disconnect(second, next(edge.target for edge in graph.active_edges if edge.source == second))
    assert graph.try_merge(first, second) is None
    assert graph.nodes[first].active and graph.nodes[second].active


def test_merge_preserves_child_pointers_and_mass() -> None:
    graph, first, second = _compatible_pair()
    macro_id = graph.try_merge(first, second)
    assert macro_id is not None
    macro = graph.nodes[macro_id]
    assert macro.constituents == {first, second}
    assert macro.mass == 2.0
    assert np.allclose(macro.position, [0.025, 0.0])
    assert not graph.nodes[first].active and not graph.nodes[second].active


def test_merge_conserves_unequal_child_mass_and_center_of_mass() -> None:
    graph, first, second = _compatible_pair()
    graph.nodes[first].mass = 1.5
    graph.nodes[second].mass = 2.5
    graph.nodes[first].position = np.array([0.0, 0.0])
    graph.nodes[second].position = np.array([0.08, 0.0])
    macro_id = graph.try_merge(first, second)
    assert macro_id is not None
    assert graph.nodes[macro_id].mass == 4.0
    assert np.allclose(graph.nodes[macro_id].position, [0.05, 0.0])


def test_merge_archives_full_child_state_and_sums_directed_edges() -> None:
    graph, first, second = _compatible_pair()
    external = graph.add_node([-1.0, 0.5])
    graph.connect(external, first, 0.25)
    graph.connect(external, second, -0.1)
    macro_id = graph.try_merge(first, second)
    assert macro_id is not None
    assert np.isclose(graph.edges[(macro_id, 2)].weight, 1.6)
    assert np.isclose(graph.edges[(3, macro_id)].weight, 0.15)
    archive = graph.merge_archives[macro_id]
    assert archive["schema_version"] == 1
    assert [node["id"] for node in archive["children"]] == [first, second]
    assert [node["position"] for node in archive["children"]] == [[0.0, 0.0], [0.05, 0.0]]
    assert {(edge["source"], edge["target"]) for edge in archive["child_edges"]} == {
        (first, 2), (second, 2), (3, first), (3, second),
    }
    exported = graph.export_snapshot()
    exported["archives"][0]["children"][0]["position"][0] = 99
    assert graph.merge_archives[macro_id]["children"][0]["position"][0] == 0.0


def test_merge_sums_only_connected_child_edges_but_archives_disconnected_edges() -> None:
    graph, first, second = _compatible_pair()
    external = graph.add_node([-1.0, 0.5])
    graph.connect(external, first, 0.25)
    graph.connect(external, second, -0.1)
    graph.disconnect(external, second)
    macro_id = graph.try_merge(first, second)
    assert macro_id is not None
    assert np.isclose(graph.edges[(macro_id, 2)].weight, 1.6)
    assert np.isclose(graph.edges[(external, macro_id)].weight, 0.25)
    archive = graph.merge_archives[macro_id]
    assert any(
        edge["source"] == external and edge["target"] == second and not edge["connected"]
        for edge in archive["child_edges"]
    )


def test_fission_does_not_resurrect_a_pruned_macro_connection() -> None:
    graph, first, second = _compatible_pair()
    macro_id = graph.try_merge(first, second)
    assert macro_id is not None
    graph.disconnect(macro_id, 2)
    assert graph.try_split(macro_id, force=True) == (first, second)
    assert not graph.edges[(first, 2)].connected
    assert not graph.edges[(second, 2)].connected
    archive = graph.merge_archives[macro_id]
    assert all(edge["connected"] for edge in archive["child_edges"])


def test_potential_energy_matches_documented_force_consistent_pair_term() -> None:
    graph = MNMGraph(attraction=0.5, repulsion=0.0)
    source = graph.add_node([0.0, 0.0])
    target = graph.add_node([0.3, 0.0])
    graph.set_activation(source, 0.5)
    graph.set_activation(target, 0.4)
    graph.connect(source, target, 2.0)
    distance = graph.distance(source, target)
    epsilon = 1e-6
    expected = (
        graph.attraction * 0.5 * 0.4 * 2.0
        * (distance - epsilon * np.log1p(distance / epsilon))
    )
    assert np.isclose(graph.potential_energy(), expected)


def test_potential_energy_includes_documented_repulsive_pair_term() -> None:
    graph = MNMGraph(attraction=0.0, repulsion=0.2)
    first, second = graph.add_node([0.0, 0.0]), graph.add_node([0.3, 0.0])
    distance = graph.distance(first, second)
    epsilon = 1e-6
    expected = -graph.repulsion * (
        np.log1p(distance / epsilon) + epsilon / (distance + epsilon) - 1.0
    )
    assert np.isclose(graph.potential_energy(), expected)


def test_post_merge_updates_are_divided_by_mass_on_fission() -> None:
    graph, first, second = _compatible_pair()
    graph.nodes[second].mass = 3.0
    graph.nodes[first].output_weights = np.array([1.0, 0.0])
    graph.nodes[second].output_weights = np.array([2.0, 0.0])
    macro_id = graph.try_merge(first, second)
    assert macro_id is not None
    graph.edges[(macro_id, 2)].weight += 0.6
    graph.nodes[macro_id].output_weights += np.array([3.0, 0.0])
    graph.nodes[macro_id].position += np.array([0.1, 0.0])
    graph.observe_error(macro_id, 1.0, np.array([0.0, 1.0]))

    assert graph.try_split(macro_id, force=True) == (first, second)
    assert np.isclose(graph.edges[(first, 2)].weight, 0.95)
    assert np.isclose(graph.edges[(second, 2)].weight, 1.25)
    assert np.allclose(graph.nodes[first].output_weights, [1.75, 0.0])
    assert np.allclose(graph.nodes[second].output_weights, [4.25, 0.0])
    restored_center = (
        graph.nodes[first].position * graph.nodes[first].mass
        + graph.nodes[second].position * graph.nodes[second].mass
    ) / graph.nodes[macro_id].mass
    assert np.allclose(restored_center, [0.225, 0.0])
    assert np.allclose(graph.nodes[first].gradient_history[-1][1], [0.0, 0.25])
    assert np.allclose(graph.nodes[second].gradient_history[-1][1], [0.0, 0.75])


def test_fission_displacement_prevents_immediate_remerge() -> None:
    graph, first, second = _compatible_pair()
    macro_id = graph.try_merge(first, second)
    assert macro_id is not None
    children = graph.try_split(macro_id, force=True)
    assert children == (first, second)
    assert graph.distance(first, second) > graph.merge_radius
    graph.nodes[second].position = graph.nodes[first].position + np.array([0.05, 0.0])
    graph._pair_activation[tuple(sorted((first, second)))] = 0.9
    assert graph.try_merge(first, second) is None
    graph.tick_count = graph.merge_cooldowns[(first, second)]
    assert graph.try_merge(first, second) is not None


def test_arbitrary_embedding_dimension_and_classifier_gradient_width() -> None:
    graph = MNMGraph(dimension=8, merge_radius=0.2, split_displacement=0.3)
    node = graph.add_node(np.arange(8, dtype=float))
    graph.observe_error(node, 1.0, np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    graph.observe_error(node, 2.0, np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    snapshot = graph.export_snapshot()
    assert len(snapshot["nodes"][0]["position"]) == 8
    assert len(snapshot["nodes"][0]["display_position"]) == 2
    assert graph.gradient_conflict(node) > 0


def test_hebbian_update_uses_signed_distance_penalty() -> None:
    graph = MNMGraph(
        distance_scale=1.0, attraction=0, repulsion=0, learning_decay=0.2,
        hebbian_rate=0.5, threshold_base=0, threshold_mass_scale=0,
    )
    source, target = graph.add_node([0, 0]), graph.add_node([1, 0])
    graph.set_activation(source, 0.5)
    graph.set_activation(target, 0.4)
    graph.connect(source, target, 1.0)
    graph.step(learning_rate=0.0)
    expected = (
        1.0 + graph.hebbian_rate * graph.nodes[source].activation * graph.nodes[target].activation
        - graph.learning_decay * (1.0 + graph.distance(source, target) / graph.distance_scale)
    )
    assert np.isclose(graph.edges[(source, target)].weight, expected)


def test_step_records_energy_stages_and_edge_pruning_jump() -> None:
    graph = MNMGraph(
        attraction=0, repulsion=0, learning_decay=0, hebbian_rate=0,
        prune_threshold=0.1,
    )
    source, target = graph.add_node([0, 0]), graph.add_node([1, 0])
    graph.connect(source, target, 0.05)
    graph.step(learning_rate=0.0)
    assert [entry["stage"] for entry in graph.energy_history] == [
        "before", "position", "learning", "pruning",
    ]
    assert not graph.edges[(source, target)].connected
    assert any(event["kind"] == "prune" for event in graph.structural_events)
