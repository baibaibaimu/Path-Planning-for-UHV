from dataclasses import replace
from math import isfinite

import pytest

from valve_rl.physics import BeamEdge, BeamGraph, CoverageState, StepResult, Surface
from valve_rl.rewards import RewardConfig, calculate_reward


def chain_graph():
    nodes = {node: (0, index) for index, node in enumerate("abcdefz")}
    pairs = (("a", "b", 2.), ("b", "c", 3.), ("c", "d", 4.),
             ("d", "e", 5.), ("e", "f", 6.), ("a", "e", 100.))
    edges = {a + b: BeamEdge(a + b, a, b, length, (a + b,)) for a, b, length in pairs}
    surfaces = {sid: Surface(sid, 1.) for sid in edges}
    return BeamGraph(nodes, edges, surfaces)


def state_with_remaining(graph, node, *remaining):
    return CoverageState(node, frozenset(graph.surfaces) - frozenset(remaining))


def event():
    return StepResult(CoverageState("a", frozenset()), elapsed=15., moving=10.,
                      cleaning=4., overlap=2., node_time=3., distance=1.,
                      work_area=4., new_area=3., repeated_area=1., newly_covered=())


def test_distance_uses_real_edge_lengths_and_both_uncovered_edge_endpoints():
    from valve_rl.guidance import FrontierPotential
    graph = chain_graph()
    potential = FrontierPotential(graph, distance_cap=100.)
    assert potential.distance(state_with_remaining(graph, "a", "ef")) == 14.
    assert potential.distance(state_with_remaining(graph, "c", "ef")) == 9.
    assert potential.distance(state_with_remaining(graph, "e", "ef")) == 0.
    assert potential.distance(state_with_remaining(graph, "f", "ef")) == 0.


def test_multisource_distance_uses_the_nearest_remaining_frontier():
    from valve_rl.guidance import FrontierPotential
    graph = chain_graph()
    potential = FrontierPotential(graph, distance_cap=100.)
    assert potential.distance(state_with_remaining(graph, "c", "ab", "ef")) == 3.
    assert potential.distance(state_with_remaining(graph, "d", "ab", "ef")) == 5.


def test_distance_cap_and_unreachable_frontier_return_finite_cap():
    from valve_rl.guidance import FrontierPotential
    graph = chain_graph()
    potential = FrontierPotential(graph, weight=.15, distance_cap=10.)
    assert potential.distance(state_with_remaining(graph, "a", "ef")) == 10.
    assert potential.distance(state_with_remaining(graph, "z", "ef")) == 10.
    assert potential.potential(state_with_remaining(graph, "z", "ef")) == -1.5
    assert isfinite(potential.potential(state_with_remaining(graph, "z", "ef")))


def test_all_covered_and_zero_coverage_initial_states_have_zero_distance():
    from valve_rl.guidance import FrontierPotential
    graph = chain_graph()
    potential = FrontierPotential(graph)
    assert potential.distance(CoverageState("a", frozenset())) == 0.
    assert potential.distance(CoverageState("z", frozenset(graph.surfaces))) == 0.
    assert potential.potential(CoverageState("a", frozenset())) == 0.


def test_cache_reuses_covered_set_across_nodes_and_rebuilds_when_coverage_changes(monkeypatch):
    from valve_rl.guidance import FrontierPotential
    graph = chain_graph()
    potential = FrontierPotential(graph, distance_cap=100.)
    original = potential._compute_distances
    calls = []

    def counted(covered):
        calls.append(covered)
        return original(covered)

    monkeypatch.setattr(potential, "_compute_distances", counted)
    assert potential.distance(state_with_remaining(graph, "c", "ef")) == 9.
    assert potential.distance(state_with_remaining(graph, "a", "ef")) == 14.
    assert len(calls) == 1
    assert isinstance(calls[0], frozenset)
    assert potential.distance(state_with_remaining(graph, "c", "ab", "ef")) == 3.
    assert len(calls) == 2
    assert potential.distance(state_with_remaining(graph, "c", "ef")) == 9.
    assert len(calls) == 2


def test_coverage_cache_is_bounded_and_recomputes_evicted_entry(monkeypatch):
    from valve_rl.guidance import FrontierPotential
    graph = chain_graph()
    potential = FrontierPotential(graph, distance_cap=100.)
    monkeypatch.setattr(potential, "_cache_limit", 2)
    original = potential._compute_distances
    calls = []

    def counted(covered):
        calls.append(covered)
        return original(covered)

    monkeypatch.setattr(potential, "_compute_distances", counted)
    for remaining in (("ef",), ("ab",), ("cd",), ("ef",)):
        potential.distance(state_with_remaining(graph, "a", *remaining))
    assert len(calls) == 4
    assert len(potential._distance_cache) == 2


def test_closed_route_shaping_telescopes_to_zero_without_positive_reward_cycle():
    from valve_rl.guidance import FrontierPotential
    graph = chain_graph()
    potential = FrontierPotential(graph, weight=.15)
    states = [state_with_remaining(graph, node, "ef") for node in "abcba"]
    values = [potential.potential(state) for state in states]
    changes = [after - before for before, after in zip(values, values[1:])]
    assert max(changes) > 0.
    assert min(changes) < 0.
    assert sum(changes) == pytest.approx(0., abs=1e-12)


@pytest.mark.parametrize("success,truncated", [(True, False), (False, True)])
def test_terminal_potential_is_zero_and_full_episode_net_shaping_is_zero(success, truncated):
    from valve_rl.guidance import FrontierPotential
    graph = chain_graph()
    potential = FrontierPotential(graph)
    start = CoverageState("a", frozenset())
    middle = state_with_remaining(graph, "c", "ef")
    final = CoverageState("f", frozenset(graph.surfaces)) if success else middle
    values = [potential.potential(start), potential.potential(middle),
              potential.potential(final, terminal=success or truncated)]
    total = 0.
    for before, after in zip(values, values[1:]):
        reward, terms, _ = calculate_reward(event(), .2, .2, False, False,
                                            RewardConfig(), potential_before=before, potential_after=after)
        total += terms["frontier_progress"]
        assert reward == sum(terms.values())
    assert values[0] == values[-1] == 0.
    assert total == pytest.approx(0., abs=1e-12)


def test_new_potential_term_preserves_every_original_reward_and_threshold_ledger():
    config = RewardConfig()
    baseline, base_terms, ledger = calculate_reward(event(), .1, .8, False, False, config)
    shaped, terms, shaped_ledger = calculate_reward(event(), .1, .8, False, False, config,
                                                   potential_before=-1.5, potential_after=-.3)
    assert {key: value for key, value in terms.items() if key != "frontier_progress"} == {
        "travel_time": -.24, "first_clean": 3., "repeat_clean": -.5,
        "node_time": -.06, "milestone": 12., "completion": 0., "failure": 0.}
    assert terms["frontier_progress"] == pytest.approx(1.2)
    assert shaped == pytest.approx(baseline + 1.2)
    assert shaped == sum(terms.values())
    assert ledger == shaped_ledger == frozenset((.25, .5, .75))
    assert base_terms["frontier_progress"] == 0.


def test_zero_weight_gives_zero_potential_and_unchanged_rewards():
    from valve_rl.guidance import FrontierPotential
    graph = chain_graph()
    potential = FrontierPotential(graph, weight=0.)
    old = state_with_remaining(graph, "a", "ef")
    new = state_with_remaining(graph, "b", "ef")
    assert potential.potential(old) == potential.potential(new) == 0.
    config = RewardConfig(frontier_weight=0.)
    base = calculate_reward(event(), .1, .8, False, False, config)
    assert calculate_reward(event(), .1, .8, False, False, config,
                            potential_before=potential.potential(old), potential_after=potential.potential(new)) == base


def test_reward_config_accepts_list_milestones_and_preserves_tuple_normalization():
    config = RewardConfig(milestone_thresholds=[.25, .5], milestone_bonuses=[2., 4.],
                          frontier_weight=.15, frontier_distance_cap=10.)
    assert config.milestone_thresholds == (.25, .5)
    assert config.milestone_bonuses == (2., 4.)
    _, terms, _ = calculate_reward(event(), 0., .6, False, False, config)
    assert terms["milestone"] == 6.


@pytest.mark.parametrize("kwargs", [{"weight": -1.}, {"weight": float("nan")},
    {"weight": float("inf")}, {"distance_cap": 0.}, {"distance_cap": -1.},
    {"distance_cap": float("nan")}, {"distance_cap": float("inf")}])
def test_potential_rejects_invalid_parameters(kwargs):
    from valve_rl.guidance import FrontierPotential
    with pytest.raises(ValueError):
        FrontierPotential(chain_graph(), **kwargs)


@pytest.mark.parametrize("kwargs", [{"frontier_weight": -1.}, {"frontier_weight": float("nan")},
    {"frontier_weight": float("inf")}, {"frontier_distance_cap": 0.},
    {"frontier_distance_cap": -1.}, {"frontier_distance_cap": float("nan")},
    {"frontier_distance_cap": float("inf")}])
def test_reward_config_rejects_invalid_frontier_parameters(kwargs):
    with pytest.raises(ValueError):
        RewardConfig(**kwargs)


def test_distance_rejects_unknown_node_and_unknown_surface():
    from valve_rl.guidance import FrontierPotential
    potential = FrontierPotential(chain_graph())
    with pytest.raises(ValueError, match="node"):
        potential.distance(CoverageState("unknown", frozenset()))
    with pytest.raises(ValueError, match="surface"):
        potential.distance(CoverageState("a", frozenset(("unknown",))))


def test_surface_lists_and_covered_iterables_are_compatible_with_cache_key():
    from valve_rl.guidance import FrontierPotential
    graph = chain_graph()
    graph = replace(graph, edges={eid: replace(edge, surface_ids=list(edge.surface_ids))
                                  for eid, edge in graph.edges.items()})
    potential = FrontierPotential(graph, distance_cap=100.)
    covered = sorted(frozenset(graph.surfaces) - {"ef"})
    assert potential.distance(CoverageState("c", covered)) == 9.
