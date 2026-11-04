import copy
import json
from pathlib import Path

import pytest
import torch


def fixture_models(tmp_path):
    from valve_rl.config import load_config, fingerprint
    from valve_rl.runner import make_tasks, make_env, agent_configuration
    from valve_rl.agent import DQNAgent
    from valve_rl.storage import checkpoint, write_json
    import hashlib
    root=Path(__file__).resolve().parents[1]
    cfg=load_config(root/'configs/smoke.yaml')
    tasks=make_tasks(cfg);env=make_env(cfg,tasks['uniform_r0_c49'])
    agent=DQNAgent(agent_configuration(cfg,env,'full'),101,'cpu')
    run=tmp_path/'runs/full/seed_101';run.mkdir(parents=True)
    payload=dict(schema='evaluation_model_v1',fingerprint=fingerprint(cfg),method='full',seed=101,
        agent_config=copy.deepcopy(agent.state_dict()['config']),
        online_state_dict=agent.online.state_dict(),training_interactions=128,metadata={})
    checkpoint(run/'final_model.pt',payload)
    final_sha=hashlib.sha256((run/'final_model.pt').read_bytes()).hexdigest()
    record=dict(fingerprint=fingerprint(cfg),method='full',seed=101,training_interactions=64,
        validation_task_ids=['uniform_r0_c49','weighted_r0_c49'],success_count=0,
        task_count=2,mean_coverage=.4,selection_rule='success_count_then_mean_coverage',
        snapshot='validation_models/step_000000064.pt')
    best=copy.deepcopy(payload);best['training_interactions']=64
    best['metadata']={k:record[k] for k in ('validation_task_ids','success_count','task_count','mean_coverage','selection_rule')}
    checkpoint(run/record['snapshot'],best)
    (run/'best_model.pt').write_bytes((run/record['snapshot']).read_bytes())
    record['model_sha256']=hashlib.sha256((run/'best_model.pt').read_bytes()).hexdigest()
    write_json(run/'best_model.json',record)
    write_json(run/'complete.json',dict(complete=True,method='full',seed=101,
        fingerprint=fingerprint(cfg),training_interactions=128,model_sha256=final_sha,
        best_model_sha256=record['model_sha256'],best_training_interactions=64))
    return cfg,run,record


def test_best_verifier_preserves_selected_step_and_checks_binding(tmp_path):
    from valve_rl.selection_evaluation import validate_best_model
    cfg,run,record=fixture_models(tmp_path)
    payload,actual=validate_best_model(cfg,tmp_path,'full',101)
    assert payload['training_interactions']==64
    assert actual['model_sha256']==record['model_sha256']
    complete=json.loads((run/'complete.json').read_text(encoding='utf-8'))
    complete['best_training_interactions']=32
    (run/'complete.json').write_text(json.dumps(complete),encoding='utf-8')
    with pytest.raises(ValueError,match='best'):
        validate_best_model(cfg,tmp_path,'full',101)


@pytest.mark.parametrize('field,value',[('mean_coverage',.9),('validation_task_ids',['other']),('training_interactions',129)])
def test_best_verifier_rejects_tampered_selection_metadata(tmp_path,field,value):
    from valve_rl.selection_evaluation import validate_best_model
    cfg,run,record=fixture_models(tmp_path)
    record[field]=value
    (run/'best_model.json').write_text(json.dumps(record),encoding='utf-8')
    with pytest.raises(ValueError):validate_best_model(cfg,tmp_path,'full',101)


def test_best_cli_is_explicit_and_default_config_exists():
    from valve_rl.cli import parser
    args=parser().parse_args(['evaluate-best'])
    assert args.command=='evaluate-best'
    assert args.config.is_file()


def test_suite_status_reports_missing_validation_model(tmp_path,capsys):
    import yaml
    from valve_rl.cli import main
    root=Path(__file__).resolve().parents[1]
    config=yaml.safe_load((root/'configs/smoke.yaml').read_text(encoding='utf-8'))
    config['map']=str(root/'maps/valve_hall.yaml')
    config['environment']['max_steps']=2
    config['training'].update(steps=1,log_every=1,checkpoint_every=1)
    path=tmp_path/'one_step.yaml'
    path.write_text(yaml.safe_dump(config),encoding='utf-8')
    exit_code=main(['suite','--config',str(path),'--out',str(tmp_path/'out'),'--device','cpu'])
    output=capsys.readouterr().out
    status=json.loads('{'+output.rsplit('\n{',1)[-1])
    assert exit_code==2
    assert status['complete'] is False
    assert status['best_evaluation_count']==0 and status['missing_best_count']==1
