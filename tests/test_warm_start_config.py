import copy
from pathlib import Path
import pytest
import yaml
from valve_rl.config import load_config,validate_config,fingerprint

ROOT=Path(__file__).resolve().parents[1]

def test_control_changes_only_continual_weight_and_records_source_budget():
    a=load_config(ROOT/'configs/quick.yaml');b=load_config(ROOT/'configs/control.yaml')
    assert a['initial_model_path']==ROOT/'assets/source_100000.pt'
    assert a['warm_start']['behavior_updates']==300
    assert b['warm_start']['behavior_updates']==300
    assert a['training']['steps']==20000
    assert a['warm_start']['source_interactions']==100000
    assert a['agent']['budget_encoding']=='bytes'
    assert a['agent']['demonstration_weight']==b['agent']['demonstration_weight']==10.
    a['trajectory_refinement']['enabled']=False
    a.pop('config_path');b.pop('config_path');assert a==b

@pytest.mark.parametrize('key,value',[
    ('behavior_updates',-1),('behavior_updates',True),('batch_size',0),
    ('source_interactions',0),('source_interactions',True),('batch_seed',-1),
    ('learning_rate',0),('learning_rate',float('nan')),('demonstrator','unknown'),
    ('model_sha256','oops')])
def test_warm_start_invalid_parameters_rejected(key,value):
    cfg=load_config(ROOT/'configs/quick.yaml')
    cfg['warm_start'][key]=value
    with pytest.raises(ValueError,match='warm_start'):
        validate_config(cfg)

def test_initial_model_content_and_relative_location_are_bound(tmp_path):
    raw=yaml.safe_load((ROOT/'configs/quick.yaml').read_text(encoding='utf-8'))
    raw['map']=str(ROOT/'maps/valve_hall.yaml')
    raw['warm_start']['model']=str(ROOT/'assets/source_80000.pt')
    raw['warm_start']['model_sha256']='0'*64
    path=tmp_path/'bad.yaml';path.write_text(yaml.safe_dump(raw),encoding='utf-8')
    with pytest.raises(ValueError,match='checksum'):
        load_config(path)

def test_warm_start_unknown_keys_rejected():
    cfg=load_config(ROOT/'configs/quick.yaml');cfg['warm_start']['typo']=1
    with pytest.raises(ValueError,match='warm_start'):
        validate_config(cfg)

def test_legacy_configuration_remains_usable():
    cfg=load_config(ROOT/'configs/smoke.yaml')
    assert not cfg.get('warm_start')

def test_source_step_and_pretraining_counts_affect_fingerprint():
    cfg=load_config(ROOT/'configs/quick.yaml');other=copy.deepcopy(cfg)
    other['warm_start']['behavior_updates']=0
    assert fingerprint(cfg)!=fingerprint(other)
