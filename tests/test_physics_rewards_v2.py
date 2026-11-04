from dataclasses import replace

import numpy as np
import pytest

from valve_rl.physics import (
    BeamEdge, BeamGraph, CoverageState, ExecutionConfig, StepResult, Surface,
    replay_route, transition,
)
from valve_rl.topology import compress_grid, grid_graph


def line_graph(*, compressed=True, areas=(.1, .1, 10., .1)):
    graph = (compress_grid if compressed else grid_graph)(np.zeros((1, len(areas)), dtype=np.uint8))
    return replace(graph, surfaces={f"cell:0:{i}": Surface(f"cell:0:{i}", a)
                                    for i, a in enumerate(areas)})


def follow_cells(graph, cells, config):
    state = CoverageState(f"n:{cells[0][0]}:{cells[0][1]}", frozenset())
    events = []
    for cell in cells[1:]:
        destination = f"n:{cell[0]}:{cell[1]}"
        edge = next(eid for other, eid in graph.neighbors(state.node) if other == destination)
        event = transition(graph, state, edge, config)
        events.append(event)
        state = event.state
    return events


def event_for_reward(**changes):
    event = StepResult(CoverageState("b", frozenset()), elapsed=15., moving=10.,
                       cleaning=4., overlap=2., node_time=3., distance=1.,
                       work_area=4., new_area=3., repeated_area=1., newly_covered=())
    return replace(event, **changes)


def test_continuous_service_is_enabled_by_default():
    assert ExecutionConfig().continuous_service is True


def test_first_grid_traversal_services_origin_and_return_excludes_only_departure():
    graph = line_graph(areas=(1., 2., 3., 4.))
    cfg = ExecutionConfig(speed=1., clean_rate=1., turn_time=3., repeat_clean=True)
    edge_id = next(iter(graph.edges))
    first, returning = replay_route(graph, CoverageState("n:0:0", frozenset()), (edge_id, edge_id), cfg)
    assert first.new_area == 10.
    assert first.repeated_area == 0.
    assert first.state.covered == frozenset(graph.surfaces)
    assert returning.new_area == 0.
    assert returning.repeated_area == 6.
    assert returning.cleaning == 6.
    assert returning.node_time == 3.
    assert returning.elapsed == pytest.approx(returning.moving + returning.cleaning - returning.overlap + 3.)


def test_adjacent_grid_edges_do_not_repeat_the_shared_junction():
    graph = grid_graph(np.zeros((1, 3), dtype=np.uint8))
    cfg = ExecutionConfig(speed=1., clean_rate=1., turn_time=3., repeat_clean=True)
    first, second = follow_cells(graph, [(0, 0), (0, 1), (0, 2)], cfg)
    assert first.new_area == 2.
    assert second.new_area == 1.
    assert second.repeated_area == 0.
    assert second.node_time == 0.


@pytest.mark.parametrize("repeat_clean", [False, True])
@pytest.mark.parametrize("fraction", [0., .5, 1.])
def test_compressed_and_cellwise_same_route_have_identical_physics(repeat_clean, fraction):
    cfg = ExecutionConfig(speed=1., clean_rate=1., turn_time=3.,
                          repeat_clean=repeat_clean, overlap_fraction=fraction)
    compressed, grid = line_graph(), line_graph(compressed=False)
    edge = next(iter(compressed.edges))
    long_events = replay_route(compressed, CoverageState("n:0:0", frozenset()), (edge, edge), cfg)
    short_events = follow_cells(grid, [(0, 0), (0, 1), (0, 2), (0, 3), (0, 2), (0, 1), (0, 0)], cfg)
    for field in ("elapsed", "moving", "cleaning", "overlap", "node_time", "distance", "new_area", "repeated_area"):
        assert sum(getattr(e, field) for e in long_events) == pytest.approx(sum(getattr(e, field) for e in short_events))
    assert long_events[-1].state.covered == short_events[-1].state.covered


def test_continuous_grid_overlap_is_sum_of_segment_minima():
    graph = line_graph()
    event = transition(graph, CoverageState("n:0:0", frozenset()), next(iter(graph.edges)),
                       ExecutionConfig(speed=1., clean_rate=1., repeat_clean=True))
    assert event.cleaning == pytest.approx(10.3)
    assert event.overlap == pytest.approx(.2 + 1. + .1)
    assert event.elapsed == pytest.approx(12.)


def test_disabling_continuous_overlap_preserves_grid_departure_ownership():
    graph = grid_graph(np.zeros((1, 3), dtype=np.uint8))
    cfg = ExecutionConfig(speed=1., clean_rate=1., repeat_clean=True, continuous_service=False)
    first, second = follow_cells(graph, [(0, 0), (0, 1), (0, 2)], cfg)
    assert second.repeated_area == 0.
    assert first.overlap == min(first.moving, first.cleaning)


def test_repeat_clean_false_moves_without_repeat_work():
    graph = line_graph(areas=(1., 1., 1., 1.))
    edge = next(iter(graph.edges))
    cfg = ExecutionConfig(speed=1., clean_rate=1., turn_time=3., repeat_clean=False)
    first = transition(graph, CoverageState("n:0:0", frozenset()), edge, cfg)
    returning = transition(graph, first.state, edge, cfg)
    assert returning.repeated_area == returning.cleaning == returning.overlap == 0.
    assert returning.moving == 3.
    assert returning.elapsed == 6.


def test_extra_node_time_is_serial_and_charged_once():
    graph = line_graph()
    edge = next(iter(graph.edges))
    cfg = ExecutionConfig(speed=1., clean_rate=1., turn_time=3., repeat_clean=True)
    first = transition(graph, CoverageState("n:0:0", frozenset()), edge, cfg)
    ordinary = transition(graph, first.state, edge, cfg)
    obstacle = transition(graph, first.state, edge, cfg, node_extra_time=5.)
    assert obstacle.node_time == ordinary.node_time + 5.
    assert obstacle.elapsed == ordinary.elapsed + 5.
    assert obstacle.moving == ordinary.moving
    assert obstacle.cleaning == ordinary.cleaning
    assert obstacle.overlap == ordinary.overlap


@pytest.mark.parametrize("extra", [-1., float("nan"), float("inf")])
def test_invalid_extra_node_time_is_rejected(extra):
    graph = line_graph()
    with pytest.raises(ValueError, match="node_extra_time"):
        transition(graph, CoverageState("n:0:0", frozenset()), next(iter(graph.edges)),
                   ExecutionConfig(), node_extra_time=extra)


def test_cell_surface_ids_are_unique_even_if_polyline_revisits_them():
    surfaces = {f"cell:0:{i}": Surface(f"cell:0:{i}", 1.) for i in range(3)}
    edge = BeamEdge("loop", "a", "a", 4., tuple(surfaces), ((0, 0), (0, 1), (0, 2), (0, 1), (0, 0)))
    graph = BeamGraph({"a": (0, 0)}, {"loop": edge}, surfaces)
    event = transition(graph, CoverageState("a", frozenset()), "loop",
                       ExecutionConfig(speed=1., clean_rate=1., repeat_clean=True))
    assert event.new_area == event.cleaning == 3.
    assert event.repeated_area == 0.
    assert event.overlap == 2.


def test_noncell_graph_keeps_aggregate_service_and_overlap():
    edge = BeamEdge("e", "a", "b", 3., ("s",), ((0, 0), (0, 1), (0, 2), (0, 3)))
    graph = BeamGraph({"a": (0, 0), "b": (0, 3)}, {"e": edge}, {"s": Surface("s", 10.)})
    cfg = ExecutionConfig(speed=1., clean_rate=1., turn_time=0., repeat_clean=True)
    first, returning = replay_route(graph, CoverageState("a", frozenset()), ("e", "e"), cfg)
    assert first.new_area == returning.repeated_area == 10.
    assert first.overlap == returning.overlap == 3.


def test_tool_off_grid_traversal_earns_no_work_or_coverage():
    graph = line_graph()
    event = transition(graph, CoverageState("n:0:0", frozenset()), next(iter(graph.edges)),
                       ExecutionConfig(repeat_clean=True), clean=False)
    assert event.work_area == event.new_area == event.repeated_area == event.cleaning == event.overlap == 0.
    assert not event.state.covered


def test_reward_retains_seven_base_terms_and_defaults_to_zero_guidance():
    from valve_rl.rewards import RewardConfig, calculate_reward
    total, terms, paid = calculate_reward(event_for_reward(), .1, .2, False, False, RewardConfig())
    assert set(terms) == {"travel_time", "first_clean", "repeat_clean", "node_time", "milestone", "completion", "failure", "frontier_progress"}
    assert terms['frontier_progress']==0.
    assert terms == {"travel_time": -.24, "first_clean": 3., "repeat_clean": -.5,
                     "node_time": -.06, "milestone": 0., "completion": 0., "failure": 0.,
                     "frontier_progress": 0.}
    assert total == pytest.approx(2.2)
    assert total == sum(terms.values())
    assert paid == frozenset()


def test_milestones_pay_multiple_crossed_thresholds_exactly_once():
    from valve_rl.rewards import RewardConfig, calculate_reward
    cfg = RewardConfig()
    _, first, ledger = calculate_reward(event_for_reward(), .1, .8, False, False, cfg)
    assert first["milestone"] == 12.
    assert ledger == frozenset((.25, .5, .75))
    _, second, ledger2 = calculate_reward(event_for_reward(), .8, .95, False, False, cfg, ledger)
    assert second["milestone"] == 8.
    assert ledger2 == frozenset((.25, .5, .75, .9))
    _, repeated, ledger3 = calculate_reward(event_for_reward(), .1, .95, False, False, cfg, ledger2)
    assert repeated["milestone"] == 0.
    assert ledger3 == ledger2


def test_completion_and_failure_are_distinct_and_failure_preserves_other_terms():
    from valve_rl.rewards import RewardConfig, calculate_reward
    event = event_for_reward(new_area=0., repeated_area=2.)
    total, terms, _ = calculate_reward(event, .4, .4, False, True, RewardConfig())
    assert terms["failure"] == -20.
    assert terms["completion"] == 0.
    assert terms["repeat_clean"] == -1.
    assert total == sum(terms.values())
    _, successful, _ = calculate_reward(event_for_reward(), .95, 1., True, True, RewardConfig())
    assert successful["completion"] == 20.
    assert successful["failure"] == 0.


@pytest.mark.parametrize("changes", [
    {"time_weight": -1.}, {"node_time_weight": float("inf")},
    {"first_clean_weight": float("nan")}, {"repeat_clean_weight": -1.},
    {"completion_bonus": -1.}, {"failure_penalty": -1.},
    {"milestone_thresholds": (.5, .25)}, {"milestone_thresholds": (.25, .25)},
    {"milestone_thresholds": (0., .5)}, {"milestone_thresholds": (.5, 1.)},
    {"milestone_thresholds": (.5, float("nan"))}, {"milestone_bonuses": (2.,)},
    {"milestone_bonuses": (2., 4., -6., 8.)},
])
def test_reward_config_rejects_invalid_scales_and_thresholds(changes):
    from valve_rl.rewards import RewardConfig
    with pytest.raises(ValueError):
        RewardConfig(**changes)
