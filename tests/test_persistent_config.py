from pathlib import Path
import pytest
from valve_rl.config import load_config,validate_config

ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('key,value',[('demonstration_weight',-1.),('demonstration_weight',True),
    ('demonstration_weight',float('nan')),('demonstration_batch_size',0),('demonstration_batch_size',True)])
def test_bad_persistent_config_rejected(key,value):
    cfg=load_config(ROOT/'configs/smoke.yaml');cfg['agent'][key]=value
    with pytest.raises(ValueError,match='demonstration'):validate_config(cfg)

def test_persistent_demonstrations_require_declared_training_initialization():
    cfg=load_config(ROOT/'configs/smoke.yaml');cfg['agent']['demonstration_weight']=10.
    with pytest.raises(ValueError,match='warm_start'):validate_config(cfg)
