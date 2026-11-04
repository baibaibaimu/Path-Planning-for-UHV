"""Initial demonstration policies retain an honest zero-online-step identity."""
import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch

from valve_rl.best_checkpoint import BestCheckpointTracker
from valve_rl.storage import read_checkpoint,write_json,checkpoint


def tracker(path,**options):
    return BestCheckpointTracker(path,'fp','full',101,['a','b'],**options)


def put(store,step,coverage=(1.,1.),success=(True,True),elapsed=(100.,120.)):
    rows=[dict(task_id=task,coverage=c,success=s,elapsed=t)
          for task,c,s,t in zip(['a','b'],coverage,success,elapsed)]
    return store.record_validation(step,rows,{}, {'weight':torch.tensor([float(step)])},'smoke','cpu')


def test_zero_is_opt_in_and_initial_snapshot_is_preserved(tmp_path):
    with pytest.raises(ValueError):put(tracker(tmp_path/'legacy'),0)
    store=tracker(tmp_path/'new',allow_zero=True,rank_full_elapsed=True)
    item=put(store,0)
    assert item['training_interactions']==0
    assert item['mean_complete_elapsed']==110.
    assert item['snapshot']=='validation_models/step_000000000.pt'
    assert read_checkpoint(tmp_path/'new'/item['snapshot'])['metadata']['mean_complete_elapsed']==110.


def test_initial_best_survives_failed_finetuning_and_resume_rolls_back_future(tmp_path):
    store=tracker(tmp_path,allow_zero=True,rank_full_elapsed=True)
    put(store,0);authority=store.state_dict();initial=(tmp_path/'best_model.pt').read_bytes()
    put(store,5,(.9,.9),(False,False),(1.,1.))
    assert store.best['training_interactions']==0
    put(store,10,elapsed=(90.,100.));assert store.best['training_interactions']==10
    restored=tracker(tmp_path,allow_zero=True,rank_full_elapsed=True)
    restored.load_state_dict(authority,0)
    assert restored.state_dict()==authority
    assert (tmp_path/'best_model.pt').read_bytes()==initial


def test_only_complete_task_set_uses_elapsed_after_coverage(tmp_path):
    store=tracker(tmp_path,allow_zero=True,rank_full_elapsed=True)
    put(store,0,(1.,.8),(True,False),(100.,100.))
    put(store,1,(1.,.8),(True,False),(1.,1.))
    assert store.best['training_interactions']==0
    assert store.best['mean_complete_elapsed'] is None
    put(store,2,(1.,.9),(True,False),(300.,300.))
    assert store.best['training_interactions']==2
    put(store,3,elapsed=(200.,200.))
    put(store,4,elapsed=(100.,150.))
    put(store,5,elapsed=(100.,150.))
    assert store.best['training_interactions']==4
    put(store,6,(1.,.99),(True,False),(1.,1.))
    assert store.best['training_interactions']==4


@pytest.mark.parametrize('bad',[None,0.,-1.,True,'100',float('nan'),float('inf')])
def test_complete_validation_requires_positive_finite_elapsed(tmp_path,bad):
    store=tracker(tmp_path,allow_zero=True,rank_full_elapsed=True)
    with pytest.raises(ValueError,match='elapsed'):put(store,0,elapsed=(bad,100.))
    assert not (tmp_path/'best_model.pt').exists()


def test_elapsed_is_bound_to_snapshot_and_restore_score(tmp_path):
    store=tracker(tmp_path,allow_zero=True,rank_full_elapsed=True);put(store,0)
    state=store.state_dict()
    state['best_validation_record']['mean_complete_elapsed']=90.
    state['validation_model_records'][0]['mean_complete_elapsed']=90.
    with pytest.raises(ValueError,match='metadata'):
        tracker(tmp_path,allow_zero=True,rank_full_elapsed=True).load_state_dict(state,0)


def fixture_models(path,warm=True):
    from valve_rl.config import load_config,fingerprint
    from valve_rl.runner import make_tasks,make_env,agent_configuration
    from valve_rl.agent import DQNAgent
    root=Path(__file__).resolve().parents[1]
    cfg=load_config(root/'configs/smoke.yaml')
    cfg.pop('warm_start',None);cfg.pop('initial_model_path',None)
    cfg['training']['steps']=128
    origin=None
    if warm:
        declared=load_config(root/'configs/smoke_demonstration.yaml')
        cfg['warm_start']=declared['warm_start']
        cfg['initial_model_path']=declared['initial_model_path']
        origin=dict(source_model_sha256=cfg['warm_start']['model_sha256'],
                    source_online_interactions=80000,behavior_updates=300)
    tasks=make_tasks(cfg);env=make_env(cfg,tasks['uniform_r0_c49'])
    agent=DQNAgent(agent_configuration(cfg,env,'full'),101,'cpu')
    run=path/'runs/full/seed_101';run.mkdir(parents=True)
    payload=dict(schema='evaluation_model_v1',fingerprint=fingerprint(cfg),method='full',seed=101,
        agent_config=copy.deepcopy(agent.state_dict()['config']),online_state_dict=agent.online.state_dict(),
        training_interactions=128,metadata={'initialization_record':origin})
    if warm:write_json(run/'initialization.json',origin)
    checkpoint(run/'final_model.pt',payload)
    record=dict(fingerprint=fingerprint(cfg),method='full',seed=101,training_interactions=0,
        validation_task_ids=['uniform_r0_c49','weighted_r0_c49'],success_count=2,task_count=2,
        mean_coverage=1.,mean_complete_elapsed=110.,selection_rule='complete time after coverage',
        snapshot='validation_models/step_000000000.pt')
    initial=copy.deepcopy(payload);initial['training_interactions']=0
    initial['metadata']={k:record[k] for k in ('validation_task_ids','success_count','task_count',
        'mean_coverage','mean_complete_elapsed','selection_rule')}
    checkpoint(run/record['snapshot'],initial)
    (run/'best_model.pt').write_bytes((run/record['snapshot']).read_bytes())
    record['model_sha256']=hashlib.sha256((run/'best_model.pt').read_bytes()).hexdigest()
    write_json(run/'best_model.json',record)
    write_json(run/'complete.json',dict(complete=True,method='full',seed=101,fingerprint=fingerprint(cfg),
        training_interactions=128,model_sha256=hashlib.sha256((run/'final_model.pt').read_bytes()).hexdigest(),
        best_model_sha256=record['model_sha256'],best_training_interactions=0,initialization_record=origin))
    return cfg,run,record


def test_zero_best_requires_warm_start_and_payload_elapsed_binding(tmp_path):
    from valve_rl.selection_evaluation import validate_best_model
    cfg,run,record=fixture_models(tmp_path/'warm')
    saved,actual=validate_best_model(cfg,tmp_path/'warm','full',101)
    assert saved['training_interactions']==actual['training_interactions']==0
    record['mean_complete_elapsed']=1.
    write_json(run/'best_model.json',record)
    with pytest.raises(ValueError,match='metadata'):
        validate_best_model(cfg,tmp_path/'warm','full',101)
    cfg,_,_=fixture_models(tmp_path/'legacy',False)
    with pytest.raises(ValueError,match='interactions'):
        validate_best_model(cfg,tmp_path/'legacy','full',101)


def test_zero_best_evaluation_reproduces_elapsed_and_separates_training_counts(tmp_path,monkeypatch):
    import valve_rl.selection_evaluation as module
    cfg,_,_=fixture_models(tmp_path)
    from valve_rl.runner import make_tasks
    rows=[dict(task_id=tid,success=True,coverage=1.,elapsed=110.) for tid in make_tasks(cfg)]
    monkeypatch.setattr(module,'evaluate_agent',lambda *args:copy.deepcopy(rows))
    result=module.evaluate_best_runs(cfg,tmp_path,device='cpu')
    best=result['summary'][0]
    assert best['training_interactions']==0
    assert best['source_online_interactions']==80000
    assert best['warm_start_behavior_updates']==300
    assert best['total_online_interactions']==80000
    assert best['primary_mean_complete_elapsed']==110.
    saved=[json.loads(s) for s in (tmp_path/'best_evaluations.jsonl').read_text(encoding='utf-8').splitlines()]
    assert all(r['training_interactions']==0 and r['total_online_interactions']==80000 for r in saved)
    next(r for r in rows if r['task_id']=='uniform_r0_c49')['elapsed']=111.
    with pytest.raises(ValueError,match='elapsed'):
        module.evaluate_best_runs(cfg,tmp_path,device='cpu')
