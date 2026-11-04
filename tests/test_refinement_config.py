from pathlib import Path
import pytest
from valve_rl.config import load_config,validate_config

ROOT=Path(__file__).resolve().parents[1]

def test_refinement_pair_changes_only_training_path_refinement():
    a=load_config(ROOT/'configs/quick.yaml');b=load_config(ROOT/'configs/control.yaml')
    assert a['warm_start']['demonstrator']==b['warm_start']['demonstrator']=='source_policy'
    assert a['warm_start']['source_interactions']==100000
    assert a['initial_model_path']==ROOT/'assets/source_100000.pt'
    assert a['refinement_cache_path']==ROOT/'assets/refinement_cache.json'
    assert a['trajectory_refinement']['enabled'] and not b['trajectory_refinement']['enabled']
    a['trajectory_refinement']['enabled']=False;a.pop('config_path');b.pop('config_path');assert a==b

@pytest.mark.parametrize('key,value',[('enabled',1),('iterations',0),('iterations',True),
    ('candidate_limit',-1),('candidate_limit',False),('cache',12)])
def test_invalid_refinement_options_rejected(key,value):
    cfg=load_config(ROOT/'configs/quick.yaml');cfg['trajectory_refinement'][key]=value
    with pytest.raises(ValueError,match='refinement'):validate_config(cfg)

def test_refinement_requires_a_source_policy_not_a_silently_replaced_teacher():
    cfg=load_config(ROOT/'configs/quick.yaml');cfg['warm_start']['demonstrator']='time_greedy'
    with pytest.raises(ValueError,match='source_policy'):validate_config(cfg)
