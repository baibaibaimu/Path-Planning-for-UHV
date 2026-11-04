from pathlib import Path
import copy
import pytest

ROOT=Path(__file__).resolve().parents[1]


def test_demonstration_configuration_declares_one_controlled_change():
    from valve_rl.config import load_config
    guide=load_config(ROOT/'configs/quick.yaml')
    control=load_config(ROOT/'configs/control.yaml')
    assert guide['rewards']['frontier_weight']==0
    assert control['rewards']['frontier_weight']==0
    assert guide['rewards']['repeat_clean_weight']==.1
    assert guide['agent']['capacity']==100000
    assert guide['training']['steps']==20000
    assert guide['agent']['importance_normalization']=='batch_mean'
    assert control['agent']['importance_normalization']=='batch_mean'
    assert guide['agent']['lr']==control['agent']['lr']==.0003
    assert guide['agent']['budget_encoding']=='bytes'
    assert control['agent']['budget_encoding']=='bytes'
    comparable=copy.deepcopy(guide)
    assert guide['warm_start']['behavior_updates']==300
    assert control['warm_start']['behavior_updates']==300
    assert guide['agent']['demonstration_weight']==control['agent']['demonstration_weight']==10.
    assert guide['trajectory_refinement']['enabled'] and not control['trajectory_refinement']['enabled']
    comparable['trajectory_refinement']['enabled']=False
    comparable.pop('config_path');control.pop('config_path')
    assert comparable==control


def test_guidance_rejects_incompatible_discount():
    from valve_rl.config import load_config,validate_config
    cfg=load_config(ROOT/'configs/quick.yaml');cfg['agent']['gamma']=.99
    cfg['rewards']['frontier_weight']=.15
    with pytest.raises(ValueError,match='gamma'):
        validate_config(cfg)
