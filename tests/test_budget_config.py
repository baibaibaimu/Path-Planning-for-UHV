"""Budget representation is explicit, environment-bound, and checkpointed."""
import copy
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from valve_rl.agent import AgentConfig,DQNAgent
from valve_rl.config import BASE_DEFAULTS,load_config,validate_config,fingerprint
from valve_rl.runner import agent_configuration,make_env,make_tasks

ROOT=Path(__file__).resolve().parents[1]


def agent_config(**overrides):
    options=dict(observation_shape=(9,3,4),num_actions=4,hidden=16,capacity=8,batch_size=2)
    options.update(overrides)
    return AgentConfig(**options)


def test_default_bytes_metadata_preserves_old_interface():
    cfg=agent_config()
    assert cfg.budget_encoding=='bytes' and cfg.budget_scale==600
    assert BASE_DEFAULTS['agent']['budget_encoding']=='bytes'
    assert 'budget_scale' not in BASE_DEFAULTS['agent']
    assert asdict(cfg)['budget_encoding']=='bytes' and asdict(cfg)['budget_scale']==600


@pytest.mark.parametrize('bad',[None,'raw','continuous',1,True,[]])
def test_agent_rejects_unknown_budget_encoding(bad):
    with pytest.raises(ValueError,match='budget_encoding'):
        agent_config(budget_encoding=bad)


@pytest.mark.parametrize('bad',[0,-1,65536,600.,True,False,'600',None])
def test_agent_budget_scale_is_positive_uint16_integer(bad):
    with pytest.raises(ValueError,match='budget_scale'):
        agent_config(budget_scale=bad)


@pytest.mark.parametrize('channels',[8,9])
def test_bytes_supports_legacy_eight_and_current_nine_channels(channels):
    cfg=agent_config(observation_shape=(channels,3,4),budget_encoding='bytes',budget_scale=65535)
    assert cfg.budget_encoding=='bytes' and cfg.observation_shape[0]==channels


def test_decoded_requires_exact_nine_channel_observation():
    with pytest.raises(ValueError,match='nine|9|budget_encoding'):
        agent_config(observation_shape=(8,3,4),budget_encoding='decoded')


@pytest.mark.parametrize('mode',['bytes','decoded'])
def test_agent_passes_representation_and_scale_to_both_networks(mode):
    cfg=agent_config(budget_encoding=mode,budget_scale=64)
    agent=DQNAgent(cfg,101,'cpu')
    assert agent.online.budget_encoding==agent.target.budget_encoding==mode
    assert agent.online.budget_scale==agent.target.budget_scale==64
    assert agent.state_dict()['config']['budget_encoding']==mode
    assert agent.state_dict()['config']['budget_scale']==64


@pytest.mark.parametrize('max_steps',[64,600])
@pytest.mark.parametrize('mode',['bytes','decoded'])
def test_runner_derives_authoritative_budget_scale_from_real_environment(max_steps,mode):
    cfg=load_config(ROOT/'configs/smoke.yaml')
    cfg['environment']['max_steps']=max_steps
    cfg['agent']['budget_encoding']=mode
    task=make_tasks(cfg)['uniform_r0_c49']
    env=make_env(cfg,task)
    # Even a manually assembled mapping cannot override the environment scale.
    cfg['agent']['budget_scale']=7
    actual=agent_configuration(cfg,env,'full')
    assert actual.budget_scale==max_steps and actual.budget_encoding==mode


@pytest.mark.parametrize('bad',[None,'raw',1,True,[]])
def test_config_validator_rejects_bad_budget_encoding(bad):
    cfg=copy.deepcopy(BASE_DEFAULTS)
    cfg['agent']['budget_encoding']=bad
    with pytest.raises(ValueError,match='budget_encoding'):
        validate_config(cfg)


def test_yaml_accepts_mode_but_cannot_override_derived_scale(tmp_path):
    cfg=yaml.safe_load((ROOT/'configs/smoke.yaml').read_text(encoding='utf-8'))
    cfg['map']=str(ROOT/'maps/valve_hall.yaml')
    cfg['agent']['budget_encoding']='decoded'
    path=tmp_path/'mode.yaml'
    path.write_text(yaml.safe_dump(cfg),encoding='utf-8')
    loaded=load_config(path)
    assert loaded['agent']['budget_encoding']=='decoded'
    changed=copy.deepcopy(loaded);changed['agent']['budget_encoding']='bytes'
    assert fingerprint(loaded)!=fingerprint(changed)
    cfg['agent']['budget_scale']=99
    path.write_text(yaml.safe_dump(cfg),encoding='utf-8')
    with pytest.raises(ValueError,match='budget_scale'):
        load_config(path)


@pytest.mark.parametrize('field,value',[('budget_encoding','decoded'),('budget_scale',64)])
def test_incompatible_budget_metadata_rejects_checkpoint_restore(field,value):
    original=DQNAgent(agent_config(),101,'cpu')
    state=original.state_dict()
    modified=asdict(original.config);modified[field]=value
    other=DQNAgent(AgentConfig(**modified),101,'cpu')
    with pytest.raises(ValueError,match='config'):
        other.load_state_dict(state)
