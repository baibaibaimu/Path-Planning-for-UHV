import copy,json
from pathlib import Path
import numpy as np
import pytest
from valve_rl.config import BASE_DEFAULTS
from valve_rl.physics import BeamGraph,BeamEdge,Surface
from valve_rl.tasks import TaskSpec

def fixture():
    graph=BeamGraph({'A':(0,0),'B':(0,1),'C':(0,2),'D':(1,1)},
        {'ab':BeamEdge('ab','A','B',1.,('a',)),
         'bc':BeamEdge('bc','B','C',1.,('b',)),
         'bd':BeamEdge('bd','B','D',1.,('c',))},
        {x:Surface(x,1.) for x in 'abc'})
    task=TaskSpec('toy',graph,np.zeros((2,3),np.uint8),'A',{'decision_mode':'node'})
    cfg=copy.deepcopy(BASE_DEFAULTS)
    cfg['warm_start']={'model_sha256':'0'*64}
    cfg['trajectory_refinement']=dict(enabled=True,candidate_limit=32,iterations=3,cache=None)
    return cfg,task,['ab','bc','bc','ab','ab','bd']

def test_refinement_shortens_a_redundant_complete_walk_and_preserves_targets():
    from valve_rl.trajectory_refinement import execute_route,refine_route
    cfg,task,route=fixture();old=execute_route(cfg,task,route)
    new,stats=refine_route(cfg,task,route,32,3)
    assert old['success'] and new['success'] and new['coverage']==1.
    assert set(new['covered'])==set(old['covered'])==set(task.graph.surfaces)
    assert new['steps']<old['steps'] and new['elapsed']<old['elapsed']
    assert new['episode_return']>old['episode_return']
    assert stats['candidate_evaluations']<=32*3
    assert all(r['new_elapsed']<r['old_elapsed'] and r['new_return']>r['old_return'] for r in stats['trace'])
    assert route==['ab','bc','bc','ab','ab','bd']

def test_cycle_candidates_are_connected_and_do_not_discard_any_target():
    from valve_rl.trajectory_refinement import candidate_routes,nodes_of
    cfg,task,route=fixture();paths=list(candidate_routes(task.graph,task.start,route,100))
    assert paths
    assert len({tuple(p) for _,p in paths})==len(paths)
    for _,path in paths:
        assert len(nodes_of(task.graph,task.start,path))==len(path)+1
        assert set().union(*(task.graph.edges[e].surface_ids for e in path))==set(task.graph.surfaces)

def test_incomplete_or_disconnected_sources_are_rejected():
    from valve_rl.trajectory_refinement import refine_route,execute_route
    cfg,task,_=fixture()
    with pytest.raises(ValueError,match='complete'):refine_route(cfg,task,['ab'],32,3)
    with pytest.raises(ValueError):execute_route(cfg,task,['bc'])
    with pytest.raises(ValueError):execute_route(cfg,task,['missing'])

@pytest.mark.parametrize('limit,iterations',[(0,3),(32,0),(True,3),(32,False)])
def test_search_budget_must_be_positive_integer(limit,iterations):
    from valve_rl.trajectory_refinement import refine_route
    cfg,task,route=fixture()
    with pytest.raises(ValueError):refine_route(cfg,task,route,limit,iterations)

def test_generation_signature_binds_source_physics_and_budget():
    from valve_rl.trajectory_refinement import generation_key
    cfg,task,_=fixture();tasks={'toy':task}
    key=generation_key(cfg,tasks,['toy'])
    for section,field,value in [('execution','turn_time',5.),('environment','max_steps',500),
        ('rewards','repeat_clean_weight',.1),('trajectory_refinement','iterations',4),
        ('warm_start','model_sha256','1'*64)]:
        other=copy.deepcopy(cfg);other[section][field]=value
        assert generation_key(other,tasks,['toy'])!=key


def test_generation_signature_invalidates_cache_when_reward_kind_changes():
    from valve_rl.trajectory_refinement import generation_key
    cfg,task,_=fixture();tasks={'toy':task}
    other=copy.deepcopy(cfg)
    other['reward_kind']='legacy' if cfg['reward_kind']!='legacy' else 'structured'
    assert generation_key(other,tasks,['toy'])!=generation_key(cfg,tasks,['toy'])

def test_cache_replays_and_binds_source_route_without_rewriting_it(tmp_path):
    from valve_rl.trajectory_refinement import execute_route,refine_training_routes,generation_key
    cfg,task,route=fixture();tasks={'toy':task};source={'toy':execute_route(cfg,task,route)}
    result,report=refine_training_routes(cfg,tasks,['toy'],source)
    cache=dict(schema='trajectory_refinement_cache_v1',generation_key=generation_key(cfg,tasks,['toy']),
        source_routes={'toy':route},refined_routes=result,generation_stats=report['generation_stats'])
    path=tmp_path/'cache.json';path.write_text(json.dumps(cache),encoding='utf-8');before=path.read_bytes()
    cfg['refinement_cache_path']=path
    actual,reused=refine_training_routes(cfg,tasks,['toy'],source)
    assert reused['cache_used'] and actual['toy']['route']==result['toy']['route']
    assert path.read_bytes()==before
    cache['refined_routes']['toy']['elapsed']=0
    path.write_text(json.dumps(cache),encoding='utf-8')
    with pytest.raises(ValueError,match='cache'):refine_training_routes(cfg,tasks,['toy'],source)

def test_disabled_refinement_retains_original_complete_route():
    from valve_rl.trajectory_refinement import execute_route,refine_training_routes
    cfg,task,route=fixture();cfg['trajectory_refinement']['enabled']=False
    actual,report=refine_training_routes(cfg,{'toy':task},['toy'],{'toy':execute_route(cfg,task,route)})
    assert actual['toy']['route']==route and not report['enabled']
