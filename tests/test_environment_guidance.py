"""Potential shaping is additional feedback, never an action-selection policy."""
import copy
from pathlib import Path

import numpy as np
import pytest

from valve_rl.environment import CoverageEnv
from valve_rl.physics import BeamEdge,BeamGraph,ExecutionConfig,Surface
from valve_rl.tasks import TaskSpec,build_tasks

BASE_TERMS=("travel_time","first_clean","repeat_clean","node_time","milestone","completion","failure")
PHYSICAL=("success","coverage","elapsed","steps","route","final_node","distance","moving",
          "cleaning","overlap","node_time","work_area","repeated_area","covered","milestones_paid",
          "cell_steps","decision_mode","action_mode")


def fork_task():
    graph=BeamGraph(dict(A=(0,0),B=(0,1),C=(0,2),D=(1,1)),
                    dict(ab=BeamEdge("ab","A","B",1,("s_ab",)),
                         bc=BeamEdge("bc","B","C",1,("s_bc",)),
                         bd=BeamEdge("bd","B","D",1,("s_bd",))),
                    {sid:Surface(sid,1) for sid in ("s_ab","s_bc","s_bd")})
    return TaskSpec("fork",graph,np.zeros((2,3),np.uint8),"A",{"decision_mode":"node"})


def make_env(weight=.15,max_steps=50,kind="structured",task=None,cap=10):
    return CoverageEnv(task or fork_task(),
                       ExecutionConfig(speed=1,clean_rate=1,turn_time=3,overlap_fraction=.5,repeat_clean=True),
                       max_steps=max_steps,reward_kind=kind,
                       reward_config={"frontier_weight":weight,"frontier_distance_cap":cap})


def step_edge(env,eid):
    action=env.action_for_edge(eid)
    result=env.step(action)
    assert result[-1]["edge_id"] == eid
    return result


def test_guidance_reports_real_potentials_without_replacing_manual_actions():
    env=make_env()
    step_edge(env,"ab")
    _,reward,_,_,info=step_edge(env,"bd")
    assert env.state.node == "D" and env.route == ["ab","bd"]
    assert info["potential_before"] == 0
    assert info["potential_after"] < 0
    assert info["frontier_progress"] == info["reward_terms"]["frontier_progress"]
    assert reward == pytest.approx(sum(info["reward_terms"].values()))
    assert env.summary()["guidance_nonzero_steps"] == 1


def test_closed_loop_cannot_mint_shaping_reward():
    env=make_env()
    for eid in ("ab","bd","bd"):
        step_edge(env,eid)
    covered=env.state.covered
    loop=[]
    for eid in ("bd","bd"):
        loop.append(step_edge(env,eid)[-1]["frontier_progress"])
    assert env.state.node == "B" and env.state.covered == covered
    assert loop[0] < 0 and loop[1] > 0
    assert sum(loop) == pytest.approx(0,abs=1e-12)


def test_complete_episode_has_zero_net_shaping_and_signed_diagnostics():
    env=make_env()
    values=[]
    for eid in ("ab","bd","bd","bd","bd","bc"):
        values.append(step_edge(env,eid)[-1]["frontier_progress"])
    summary=env.summary()
    assert summary["success"]
    assert sum(values) == pytest.approx(0,abs=1e-12)
    assert summary["guidance_positive_return"] > 0
    assert summary["guidance_negative_return"] < 0
    assert summary["guidance_positive_return"]+summary["guidance_negative_return"] == pytest.approx(0,abs=1e-12)
    assert summary["guidance_nonzero_steps"] == sum(value!=0 for value in values)
    assert summary["reward_terms"]["frontier_progress"] == pytest.approx(0,abs=1e-12)


@pytest.mark.parametrize("route",[("ab","bd"),("ab","bd","bd","bd")])
def test_failed_terminal_forces_potential_zero_even_when_frontier_is_distant(route):
    env=make_env(max_steps=len(route))
    for eid in route:
        _,_,terminated,truncated,info=step_edge(env,eid)
    assert not terminated and truncated and not info["success"]
    assert env.guidance.potential(env.state,terminal=False) < 0
    assert info["potential_after"] == 0
    assert env.summary()["reward_terms"]["frontier_progress"] == pytest.approx(0,abs=1e-12)
    assert info["reward_terms"]["failure"] == -20


def test_reset_clears_signal_totals_and_starts_without_implicit_coverage():
    env=make_env()
    for eid in ("ab","bd","bd"):
        step_edge(env,eid)
    assert env.summary()["guidance_positive_return"] > 0
    assert env.summary()["guidance_negative_return"] < 0
    env.reset()
    assert env.summary()["guidance_positive_return"] == env.summary()["guidance_negative_return"] == 0
    assert env.summary()["guidance_nonzero_steps"] == 0
    assert not env.state.covered and not env.route
    assert env.guidance.potential(env.state) == 0


def test_zero_weight_and_active_guidance_preserve_observations_physics_and_all_seven_base_rewards():
    baseline=make_env(weight=0);guided=make_env(weight=.15)
    for eid in ("ab","bd","bd","bc"):
        old=step_edge(baseline,eid);new=step_edge(guided,eid)
        np.testing.assert_array_equal(old[0],new[0])
        np.testing.assert_array_equal(baseline.action_mask(),guided.action_mask())
        assert old[2:4] == new[2:4]
        assert old[4]["event"] == new[4]["event"]
        assert {k:old[4]["reward_terms"][k] for k in BASE_TERMS} == {k:new[4]["reward_terms"][k] for k in BASE_TERMS}
        assert {k:baseline.summary()[k] for k in PHYSICAL} == {k:guided.summary()[k] for k in PHYSICAL}
        assert old[4]["frontier_progress"] == 0
        assert new[1]-old[1] == pytest.approx(new[4]["frontier_progress"],abs=1e-12)
    assert baseline.summary()["guidance_nonzero_steps"] == 0
    assert baseline.summary()["guidance_positive_return"] == baseline.summary()["guidance_negative_return"] == 0


@pytest.mark.parametrize("kind",["legacy","proxy"])
def test_other_reward_kinds_have_no_auxiliary_signal_even_with_positive_weight(kind):
    env=make_env(kind=kind)
    for eid in ("ab","bd","bd","bc"):
        info=step_edge(env,eid)[-1]
        assert info["potential_before"] == info["potential_after"] == info["frontier_progress"] == 0
        assert info["reward_terms"]["frontier_progress"] == 0
    assert env.summary()["guidance_positive_return"] == env.summary()["guidance_negative_return"] == 0
    assert env.summary()["guidance_nonzero_steps"] == 0


def test_snapshot_restores_signal_counters_and_rebuilds_cache_by_replay():
    env=make_env()
    step_edge(env,"ab");step_edge(env,"bd")
    saved=env.state_dict()
    assert saved["schema_version"] == 3
    assert saved["guidance_negative_return"] < 0
    assert not any("cache" in key for key in saved)
    restored=make_env()
    restored.load_state_dict(saved)
    assert restored.state_dict() == saved
    assert restored.guidance is not env.guidance
    for eid in ("bd","bd","bd","bc"):
        left=step_edge(env,eid);right=step_edge(restored,eid)
        np.testing.assert_array_equal(left[0],right[0])
        assert left[1:] == right[1:]
        assert env.state_dict() == restored.state_dict()


def test_restore_rejects_old_schema_changed_potential_and_tampered_signal_totals():
    env=make_env();step_edge(env,"ab");step_edge(env,"bd")
    saved=env.state_dict()
    old=copy.deepcopy(saved);old["schema_version"]=2
    with pytest.raises(ValueError,match="snapshot|schema"):
        make_env().load_state_dict(old)
    for changed in (make_env(weight=.3),make_env(cap=20)):
        with pytest.raises(ValueError,match="config|snapshot"):
            changed.load_state_dict(saved)
    bad=copy.deepcopy(saved);bad["guidance_positive_return"]=9
    with pytest.raises(ValueError,match="statistics|state|trajectory"):
        make_env().load_state_dict(bad)


def _physical_dfs_route(graph,start):
    route=[];seen=set();stack=[(start,None)]
    while stack:
        node,incoming=stack[-1]
        available=[(other,eid) for other,eid in graph.neighbors(node) if eid not in seen]
        if available:
            other,eid=available[0];seen.add(eid);route.append(eid);stack.append((other,eid))
        else:
            stack.pop()
            if stack:route.append(incoming)
    return route


def test_real_full_map_route_replays_without_observation_physics_or_base_reward_changes():
    tasks=build_tasks(Path(__file__).resolve().parents[1]/"maps"/"valve_hall.yaml",decision_mode="node")
    task=tasks["weighted_r0_c49"]
    route=_physical_dfs_route(task.graph,task.start)
    baseline=make_env(weight=0,max_steps=600,task=task)
    guided=make_env(weight=.15,max_steps=600,task=task)
    for eid in route:
        a=step_edge(baseline,eid);b=step_edge(guided,eid)
        np.testing.assert_array_equal(a[0],b[0])
        assert a[4]["event"] == b[4]["event"]
        assert {k:a[4]["reward_terms"][k] for k in BASE_TERMS} == {k:b[4]["reward_terms"][k] for k in BASE_TERMS}
        if baseline.done:break
    assert guided.summary()["success"]
    assert guided.route == baseline.route
    assert guided.summary()["reward_terms"]["frontier_progress"] == pytest.approx(0,abs=1e-12)
