import json
from pathlib import Path
import pytest
from valve_rl.config import load_config
from valve_rl.storage import read_checkpoint
import valve_rl.runner as runner

ROOT=Path(__file__).resolve().parents[1]

def test_initial_validation_is_saved_and_resume_never_repeats_initialization(tmp_path,monkeypatch):
    cfg=load_config(ROOT/'configs/smoke_warm_control.yaml')
    cfg['training'].update(steps=4,validate_every=2,checkpoint_every=2,log_every=2)
    cfg['agent']['learning_starts']=100
    calls=[]
    def initialize(config,agent,tasks,ids,variant,path):
        calls.append('init')
        return dict(source_model_sha256=cfg['warm_start']['model_sha256'],
            source_online_interactions=80000,behavior_updates=0)
    def evaluate(agent,config,tasks,ids,variant):
        return [dict(task_id=tid,success=True,coverage=1.,elapsed=100.,
            terminal_q_abs_error=0.) for tid in ids]
    monkeypatch.setattr(runner,'initialize_agent',initialize,raising=False)
    monkeypatch.setattr(runner,'evaluate_agent',evaluate)
    runner.train_run(cfg,tmp_path,'full',101,'cpu',stop_after=2)
    saved=read_checkpoint(tmp_path/'runs/full/seed_101/last.pt')
    assert calls==['init']
    assert [r['training_interactions'] for r in saved['trainer']['validation_model_records']]==[0,2]
    assert saved['trainer']['initialization_record']['source_online_interactions']==80000
    assert json.loads((tmp_path/'runs/full/seed_101/initial_validation.json').read_text(encoding='utf-8'))[0]['success']
    runner.train_run(cfg,tmp_path,'full',101,'cpu',resume=True)
    assert calls==['init']
    final,_=runner.validate_completed_run(cfg,tmp_path,'full',101)
    assert final['metadata']['initialization_record']['behavior_updates']==0
    done=json.loads((tmp_path/'runs/full/seed_101/complete.json').read_text(encoding='utf-8'))
    assert done['total_online_interactions']==80004
    assert done['best_training_interactions']==0

def test_tampered_initialization_alias_is_rejected_for_completed_evaluation(tmp_path,monkeypatch):
    cfg=load_config(ROOT/'configs/smoke_warm_control.yaml')
    cfg['training'].update(steps=2,validate_every=2,checkpoint_every=2,log_every=2)
    runner.train_run(cfg,tmp_path,'full',101,'cpu')
    path=tmp_path/'runs/full/seed_101/initialization.json'
    data=json.loads(path.read_text(encoding='utf-8'));data['behavior_updates']=300
    path.write_text(json.dumps(data),encoding='utf-8')
    with pytest.raises(ValueError,match='initialization'):
        runner.validate_completed_run(cfg,tmp_path,'full',101)
