"""Physical controls for a fixed-route decision-granularity experiment."""
import copy
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from valve_rl.config import BASE_DEFAULTS,load_config
from valve_rl.physics import ExecutionConfig,Surface
from valve_rl.tasks import TaskSpec
from valve_rl.topology import compress_grid,grid_graph
from valve_rl.runner import make_tasks


def module():
    path=Path(__file__).with_name('replay.py')
    assert path.is_file(),'fixed-route replay module has not been implemented'
    spec=importlib.util.spec_from_file_location('granularity_replay_under_test',path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def tasks(grid,start=(0,0)):
    node=TaskSpec('toy',compress_grid(grid,forced_nodes=(start,)),grid,f'n:{start[0]}:{start[1]}',{'decision_mode':'node'})
    fine=TaskSpec('toy',grid_graph(grid),grid,f'n:{start[0]}:{start[1]}',{'decision_mode':'grid'})
    return node,fine


def line():
    node,fine=tasks(np.zeros((1,4),dtype=np.uint8))
    return node,fine,[next(iter(node.graph.edges))]


def test_reverse_expansion_follows_the_current_endpoint():
    replay=module();node,fine,route=line()
    original=node.start;other=node.graph.edges[route[0]].v
    reverse_node=replace(node,start=other);reverse_fine=replace(fine,start=other)
    expanded=replay.expand_route(reverse_node,reverse_fine,route)
    row=replay.physical_replay(reverse_fine,expanded,ExecutionConfig())
    assert len(expanded)==3 and row['final_node']==original
    assert row['covered']==sorted(node.graph.surfaces)


def test_first_cell_and_return_work_match_the_same_physical_route():
    replay=module();node,fine,forward=line();route=forward*2
    cfg=ExecutionConfig(speed=1.,clean_rate=1.,turn_time=3.,overlap_fraction=.5,repeat_clean=True)
    a=replay.physical_replay(node,route,cfg)
    b=replay.physical_replay(fine,replay.expand_route(node,fine,route),cfg)
    assert a['steps']==2 and b['steps']==6
    assert a['work_area']==b['work_area']==7.
    assert a['repeated_area']==b['repeated_area']==3.
    assert a['node_time']==b['node_time']==3.
    assert a['elapsed']==b['elapsed']==13.
    for key in ('moving','cleaning','overlap','distance'):
        assert a[key]==b[key]


def test_turns_and_physical_node_surcharges_are_preserved():
    replay=module();grid=np.array([[0,0,0],[1,1,0]],dtype=np.uint8)
    node,fine=tasks(grid);route=list(node.graph.edges)
    cfg=ExecutionConfig(speed=1.,clean_rate=1.,turn_time=3.,overlap_fraction=.5,repeat_clean=True)
    extras={'n:0:0':5.,'n:0:2':7.}
    a=replay.physical_replay(node,route,cfg,extras)
    b=replay.physical_replay(fine,replay.expand_route(node,fine,route),cfg,extras)
    assert a['success'] and b['success']
    assert a['node_time']==b['node_time']==15.
    assert a['elapsed']==pytest.approx(b['elapsed'])
    assert a['covered']==b['covered']==sorted(node.graph.surfaces)


def test_disconnected_or_unknown_routes_are_rejected():
    replay=module();grid=np.array([[0,0,0],[1,1,0]],dtype=np.uint8)
    node,fine=tasks(grid);wrong=list(node.graph.edges)[1]
    for route in ([wrong],['does-not-exist']):
        with pytest.raises(ValueError):replay.expand_route(node,fine,route)
        with pytest.raises(ValueError):replay.physical_replay(node,route,ExecutionConfig())


def test_expansion_rejects_different_workload_or_start():
    replay=module();node,fine,route=line();sid=next(iter(fine.graph.surfaces))
    surfaces=dict(fine.graph.surfaces);surfaces[sid]=Surface(sid,2.)
    changed=replace(fine,graph=replace(fine.graph,surfaces=surfaces))
    with pytest.raises(ValueError,match='surface|area|workload'):
        replay.expand_route(node,changed,route)
    with pytest.raises(ValueError,match='start'):
        replay.expand_route(node,replace(fine,start='n:0:3'),route)


@pytest.mark.parametrize('field',['length','surface_ids'])
def test_expansion_rejects_a_compressed_edge_with_different_physical_service(field):
    replay=module();node,fine,route=line();eid=route[0];edge=node.graph.edges[eid]
    changed=replace(edge,**({'length':edge.length+1} if field=='length' else {'surface_ids':edge.surface_ids[:-1]}))
    bad=replace(node,graph=replace(node.graph,edges={eid:changed}))
    with pytest.raises(ValueError,match='length|service|workload'):
        replay.expand_route(bad,fine,route)


def test_frames_use_real_observations_and_leave_config_unchanged():
    replay=module();node,_,route=line();cfg=copy.deepcopy(BASE_DEFAULTS);before=copy.deepcopy(cfg)
    frames,summary=replay.frames_for_route(cfg,node,route,max_steps=2048)
    assert cfg==before and len(frames)==1 and summary['success']
    observation,mask=frames[0]
    assert observation.dtype==np.uint8 and observation.shape==(9,1,4)
    assert mask.dtype==np.bool_ and mask.shape==(4,) and mask.sum()==1
    assert observation[5,0,0]==255
    assert np.all(observation[7]==0) and np.all(observation[8]==8)


def test_frames_reject_coverage_before_the_fixed_route_end():
    replay=module();node,_,route=line();cfg=copy.deepcopy(BASE_DEFAULTS)
    with pytest.raises(ValueError,match='before|early|terminal'):
        replay.frames_for_route(cfg,node,route*2)


def test_frames_reject_incomplete_routes_and_insufficient_budget():
    replay=module();grid=np.array([[0,0,0],[1,1,0]],dtype=np.uint8)
    node,fine=tasks(grid);route=list(node.graph.edges);cfg=copy.deepcopy(BASE_DEFAULTS)
    with pytest.raises(ValueError,match='complete|coverage'):
        replay.frames_for_route(cfg,node,route[:1])
    expanded=replay.expand_route(node,fine,route)
    with pytest.raises(ValueError,match='budget|truncat|terminal'):
        replay.frames_for_route(cfg,fine,expanded,max_steps=2)


@pytest.mark.parametrize('task_id,elapsed',[('uniform_r0_c49',1058.5),('weighted_r0_c49',1180.3)])
def test_saved_main_routes_have_135_node_and_603_grid_decisions(task_id,elapsed):
    replay=module();cfg=load_config(ROOT/'configs/quick.yaml');node_tasks=make_tasks(cfg)
    gcfg=copy.deepcopy(cfg);gcfg['decision_mode']='grid';fine_tasks=make_tasks(gcfg)
    records=[json.loads(s) for s in (ROOT/'results/evaluations/refinement_final.jsonl').read_text(encoding='utf-8').splitlines()]
    recorded=next(r for r in records if r['method']=='full' and r['task_id']==task_id)
    node,fine=node_tasks[task_id],fine_tasks[task_id]
    expanded=replay.expand_route(node,fine,recorded['route'])
    assert len(recorded['route'])==135 and len(expanded)==603
    execution=ExecutionConfig(**cfg['execution'])
    a=replay.physical_replay(node,recorded['route'],execution)
    b=replay.physical_replay(fine,expanded,execution)
    assert a['success'] and b['success'] and a['coverage']==b['coverage']==1.
    assert a['elapsed']==pytest.approx(elapsed) and b['elapsed']==pytest.approx(elapsed)
    for key in ('distance','moving','cleaning','overlap','node_time','work_area','repeated_area'):
        assert a[key]==pytest.approx(b[key]),key
    for task,path,count in ((node,recorded['route'],135),(fine,expanded,603)):
        frames,summary=replay.frames_for_route(cfg,task,path,max_steps=2048)
        assert len(frames)==count and summary['success'] and summary['elapsed']==pytest.approx(elapsed)
