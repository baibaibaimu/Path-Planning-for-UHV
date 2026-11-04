"""Decision representation changes must preserve geometry, area and targets."""
import importlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from valve_rl.physics import BeamEdge, BeamGraph, CoverageState, ExecutionConfig, transition
from valve_rl.tasks import build_tasks
from valve_rl.topology import compress_grid, grid_graph

MAP = Path(__file__).resolve().parents[1] / "maps" / "valve_hall.yaml"


def node_actions(graph, mode="local"):
    assert importlib.util.find_spec("valve_rl.actions") is not None, "local/global action mapping is missing"
    return importlib.import_module("valve_rl.actions").NodeActions(graph, mode=mode)


def cross_graph():
    nodes = {"hub": (1, 1), "north": (0, 1), "east": (1, 2), "south": (2, 1), "west": (1, 0)}
    return BeamGraph(nodes, {eid: BeamEdge(eid, "hub", endpoint, 1., ())
                             for eid, endpoint in (("z_north", "north"), ("a_east", "east"),
                                                   ("m_south", "south"), ("b_west", "west"))}, {})


def test_local_slots_are_north_east_south_west_independent_of_edge_id_order():
    graph = cross_graph()
    actions = node_actions(graph)
    assert actions.size == 4
    assert actions.edge_ids == tuple(sorted(graph.edges))
    np.testing.assert_array_equal(actions.mask("hub"), [True, True, True, True])
    assert actions.mask("hub").dtype == np.bool_
    for action, edge_id in enumerate(("z_north", "a_east", "m_south", "b_west")):
        assert actions.edge_for_action("hub", action) == edge_id
        assert actions.action_for_edge("hub", edge_id) == action
    assert actions.action_for_edge("north", "z_north") == 2
    assert actions.action_for_edge("east", "a_east") == 3
    assert actions.action_for_edge("south", "m_south") == 0
    assert actions.action_for_edge("west", "b_west") == 1
    mask = actions.mask("hub")
    mask[:] = False
    assert actions.mask("hub").all()


def test_polyline_first_nonzero_tangent_defines_departure_at_both_endpoints():
    graph = BeamGraph({"a": (1, 1), "b": (0, 2)},
                      {"bent": BeamEdge("bent", "a", "b", 2., (),
                                        ((1, 1), (1, 1), (0, 1), (0, 2), (0, 2)))}, {})
    actions = node_actions(graph)
    assert actions.action_for_edge("a", "bent") == 0
    assert actions.action_for_edge("b", "bent") == 3
    assert actions.edge_for_action("a", 0) == "bent"


def test_global_actions_keep_sorted_edges_and_support_parallel_connections():
    graph = BeamGraph({"a": (0, 0), "b": (0, 1)},
                      {"upper": BeamEdge("upper", "a", "b", 1., ()),
                       "lower": BeamEdge("lower", "a", "b", 1., ())}, {})
    actions = node_actions(graph, "global")
    assert actions.size == 2 and actions.edge_ids == ("lower", "upper")
    np.testing.assert_array_equal(actions.mask("a"), [True, True])
    assert actions.edge_for_action("a", 0) == "lower"
    assert actions.action_for_edge("b", "upper") == 1
    with pytest.raises(ValueError, match="conflict"):
        node_actions(graph)


def test_same_departure_tangent_on_different_paths_is_an_explicit_conflict():
    graph = BeamGraph({"a": (0, 0), "b": (0, 2), "c": (1, 1)},
                      {"ab": BeamEdge("ab", "a", "b", 2., (), ((0, 0), (0, 2))),
                       "ac": BeamEdge("ac", "a", "c", 2., (), ((0, 0), (0, 1), (1, 1)))}, {})
    with pytest.raises(ValueError, match="conflict"):
        node_actions(graph)


@pytest.mark.parametrize("position,message", [((1, 1), "diagonal"), ((0, 0), "zero")])
def test_unrepresentable_departures_are_rejected_only_in_local_mode(position, message):
    graph = BeamGraph({"a": (0, 0), "b": position}, {"ab": BeamEdge("ab", "a", "b", 1., ())}, {})
    with pytest.raises(ValueError, match=message):
        node_actions(graph)
    assert node_actions(graph, "global").edge_for_action("a", 0) == "ab"


@pytest.mark.parametrize("action", [-1, 4, .2, True])
def test_illegal_local_actions_and_nonincident_edges_rejected(action):
    actions = node_actions(cross_graph())
    with pytest.raises(ValueError):
        actions.edge_for_action("hub", action)
    with pytest.raises(ValueError, match="legal"):
        actions.edge_for_action("north", 0)
    with pytest.raises(ValueError):
        actions.action_for_edge("north", "a_east")
    with pytest.raises(ValueError):
        actions.action_for_edge("hub", "missing")
    with pytest.raises(ValueError):
        actions.mask("missing")


def test_invalid_mapping_and_decision_modes_fail_explicitly():
    with pytest.raises(ValueError):
        node_actions(cross_graph(), "ambiguous")
    with pytest.raises(ValueError):
        build_tasks(MAP, decision_mode="ambiguous")


def test_node_and_grid_tasks_use_identical_area_targets_starts_and_shared_scales():
    node_tasks = build_tasks(MAP, decision_mode="node")
    grid_tasks = build_tasks(MAP, decision_mode="grid")
    assert len(node_tasks) == len(grid_tasks) == 20
    assert set(node_tasks) == set(grid_tasks)
    for task_id in node_tasks:
        node, grid = node_tasks[task_id], grid_tasks[task_id]
        assert len(node.graph.nodes) == 60 and len(node.graph.edges) == 87
        assert len(grid.graph.nodes) == 354 and len(grid.graph.edges) == 381
        assert node.graph.surfaces == grid.graph.surfaces
        assert node.start == grid.start
        np.testing.assert_array_equal(node.grid, grid.grid)
        assert node.metadata["decision_mode"] == "node" and grid.metadata["decision_mode"] == "grid"
        assert node.metadata["raw_cell_nodes"] == grid.metadata["raw_cell_nodes"] == 354
        assert node.metadata["compressed_nodes"] == grid.metadata["compressed_nodes"] == 60
        assert node.metadata["observation_area_scale"] == grid.metadata["observation_area_scale"]
        assert node_actions(node.graph).size == node_actions(grid.graph).size == 4
    assert sum(surface.area for surface in node_tasks["weighted_r0_c49"].graph.surfaces.values()) == pytest.approx(424.2)


def test_every_map_departure_roundtrips_in_both_representations_and_all_twenty_tasks():
    for decision_mode in ("node", "grid"):
        tasks = build_tasks(MAP, decision_mode=decision_mode)
        reference = None
        for task in tasks.values():
            actions = node_actions(task.graph)
            masks = {node: tuple(actions.mask(node)) for node in task.graph.nodes}
            if reference is None:
                reference = masks
            else:
                assert masks == reference
            for node in task.graph.nodes:
                assert np.count_nonzero(actions.mask(node)) == len(task.graph.neighbors(node))
                for other, edge_id in task.graph.neighbors(node):
                    action = actions.action_for_edge(node, edge_id)
                    assert actions.mask(node)[action]
                    assert actions.edge_for_action(node, action) == edge_id


def test_one_compressed_edge_executes_a_whole_beam_without_internal_decisions():
    grid = np.zeros((1, 7), dtype=np.uint8)
    graph = compress_grid(grid)
    raw_graph = grid_graph(grid)
    actions = node_actions(graph)
    assert len(graph.nodes) == 2 and len(graph.edges) == 1
    assert len(raw_graph.nodes) == 7 and len(raw_graph.edges) == 6
    edge_id = actions.edge_for_action("n:0:0", 1)
    event = transition(graph, CoverageState("n:0:0", frozenset()), edge_id, ExecutionConfig())
    assert event.distance == 6 and event.state.node == "n:0:6"
    assert event.state.covered == frozenset(raw_graph.surfaces)
    assert len(graph.edges[edge_id].polyline) == 7
    with pytest.raises(ValueError):
        actions.mask("n:0:3")
