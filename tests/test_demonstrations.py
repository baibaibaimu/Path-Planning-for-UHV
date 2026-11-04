"""Warm start is explicit; demonstration fitting never impersonates online RL."""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from valve_rl.agent import AgentConfig,DQNAgent
from valve_rl.storage import checkpoint,read_checkpoint

ROOT=Path(__file__).resolve().parents[1]


def small_agent(seed=101,**overrides):
    options=dict(observation_shape=(9,5,6),num_actions=4,hidden=16,capacity=16,batch_size=4)
    options.update(overrides)
    return DQNAgent(AgentConfig(**options),seed,'cpu')


def source_fixture(tmp_path,agent,updates=0,**changes):
    source=small_agent()
    source.online.load_state_dict(agent.online.state_dict())
    # A conspicuous source value makes accidental retention of random weights visible.
    with torch.no_grad():
        next(source.online.parameters()).fill_(.03125)
    payload=dict(schema='evaluation_model_v1',method='full',seed=101,training_interactions=80000,
        agent_config=asdict(source.config),online_state_dict=source.online.state_dict(),metadata={})
    payload.update(changes)
    path=tmp_path/'source.pt';checkpoint(path,payload)
    cfg={'warm_start':dict(model='source.pt',model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_interactions=80000,behavior_updates=updates,batch_size=4,learning_rate=.0003,
        batch_seed=2301,demonstrator='time_greedy'),'initial_model_path':path}
    return cfg,payload


def test_without_warm_start_is_exact_noop(tmp_path):
    from valve_rl.demonstrations import initialize_agent
    agent=small_agent();before=copy.deepcopy(agent.online.state_dict());optimizer=agent.optimizer
    assert initialize_agent({},agent,{},[], 'full',tmp_path/'out') is None
    assert agent.optimizer is optimizer
    assert all(torch.equal(v,before[k]) for k,v in agent.online.state_dict().items())
    assert not (tmp_path/'out').exists()


def test_source_online_lineage_can_exceed_the_source_stage_counter(tmp_path):
    from valve_rl.demonstrations import initialize_agent
    agent=small_agent()
    cfg,payload=source_fixture(tmp_path,agent,metadata=dict(source_online_interactions=20000,total_online_interactions=100000))
    cfg['warm_start']['source_interactions']=100000
    result=initialize_agent(cfg,agent,{},[],'full',tmp_path/'out')
    assert result['source_online_interactions']==100000
    assert result['source_checkpoint_interactions']==80000

def test_contradictory_source_online_lineage_is_rejected(tmp_path):
    from valve_rl.demonstrations import initialize_agent
    agent=small_agent()
    cfg,_=source_fixture(tmp_path,agent,metadata=dict(source_online_interactions=20000,total_online_interactions=100001))
    cfg['warm_start']['source_interactions']=100001
    with pytest.raises(ValueError,match='source|lineage'):
        initialize_agent(cfg,agent,{},[],'full',tmp_path/'out')


def test_active_initialization_installs_persistent_training_demonstrations(tmp_path):
    from dataclasses import replace
    from valve_rl.demonstrations import initialize_agent
    cfg,old,tasks,ids=real_config_and_agent()
    agent=DQNAgent(replace(old.config,demonstration_weight=10.),101,'cpu')
    path=tmp_path/'source.pt'
    checkpoint(path,dict(schema='evaluation_model_v1',method='full',seed=101,training_interactions=80000,
        agent_config=asdict(old.config),online_state_dict=old.online.state_dict(),metadata={}))
    cfg['initial_model_path']=path
    cfg['warm_start']=dict(model='source.pt',model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_interactions=80000,behavior_updates=0,batch_size=8,learning_rate=.0003,
        batch_seed=2301,demonstrator='time_greedy')
    record=initialize_agent(cfg,agent,tasks,ids,'full',tmp_path/'out')
    assert agent.demonstrations is not None and len(agent.demonstrations.actions)==290
    assert agent.demonstrations.task_ids==ids
    assert agent.demonstrations.sample_calls==0 and agent.update_count==0 and len(agent.replay)==0
    assert record['continual_demonstration_weight']==10.
    assert record['continual_dataset_sha256']==agent.demonstrations.dataset_sha256


def test_zero_updates_loads_source_synchronizes_target_and_resets_optimizer(tmp_path):
    from valve_rl.demonstrations import initialize_agent
    agent=small_agent(capacity=32,batch_size=8)
    cfg,payload=source_fixture(tmp_path,agent)
    old_optimizer=agent.optimizer
    exploration=copy.deepcopy(agent.exploration_rng.bit_generator.state)
    replay_rng=copy.deepcopy(agent.replay.rng.bit_generator.state)
    record=initialize_agent(cfg,agent,{},[],'full',tmp_path/'out')
    assert all(torch.equal(v,payload['online_state_dict'][k]) for k,v in agent.online.state_dict().items())
    assert all(torch.equal(v,agent.online.state_dict()[k]) for k,v in agent.target.state_dict().items())
    assert agent.optimizer is not old_optimizer and len(agent.optimizer.state)==0
    assert len(agent.replay)==agent.observe_count==agent.update_count==0
    assert agent.exploration_rng.bit_generator.state==exploration
    assert agent.replay.rng.bit_generator.state==replay_rng
    assert record['source_online_interactions']==80000 and record['behavior_updates']==0
    assert record['additional_online_interactions']==0
    assert json.loads((tmp_path/'out/initialization.json').read_text(encoding='utf-8'))==record


@pytest.mark.parametrize('damage',['sha','schema','method','seed','step','shape','mode','dueling','variant'])
def test_invalid_source_is_rejected_before_agent_mutation(tmp_path,damage):
    from valve_rl.demonstrations import initialize_agent
    agent=small_agent();cfg,payload=source_fixture(tmp_path,agent)
    if damage=='sha':cfg['warm_start']['model_sha256']='0'*64
    elif damage in ('schema','method','seed'):
        payload[damage]='invalid'
    elif damage=='step':payload['training_interactions']=80001
    elif damage=='shape':payload['agent_config']['observation_shape']=(9,4,6)
    elif damage=='mode':payload['agent_config']['budget_encoding']='decoded'
    elif damage=='dueling':payload['agent_config']['dueling']=False
    if damage not in ('sha','variant'):
        checkpoint(cfg['initial_model_path'],payload)
        cfg['warm_start']['model_sha256']=hashlib.sha256(cfg['initial_model_path'].read_bytes()).hexdigest()
    before=copy.deepcopy(agent.online.state_dict())
    with pytest.raises(ValueError):
        initialize_agent(cfg,agent,{},[],'no_per' if damage=='variant' else 'full',tmp_path/'out')
    assert all(torch.equal(v,before[k]) for k,v in agent.online.state_dict().items())
    assert not (tmp_path/'out/initialization.json').exists()


def test_used_agent_cannot_be_initialized_twice(tmp_path):
    from valve_rl.demonstrations import initialize_agent
    agent=small_agent();cfg,_=source_fixture(tmp_path,agent)
    agent.observe_count=1
    with pytest.raises(ValueError,match='fresh|empty|used'):
        initialize_agent(cfg,agent,{},[],'full',tmp_path/'out')


def real_config_and_agent():
    from valve_rl.config import load_config
    from valve_rl.runner import agent_configuration,make_tasks,make_env
    from valve_rl.tasks import default_splits
    cfg=load_config(ROOT/'configs/test_teacher.yaml')
    cfg['agent'].update(hidden=16,capacity=64,batch_size=8,learning_starts=16)
    tasks=make_tasks(cfg);train_ids,_,_=default_splits(tasks)
    agent=DQNAgent(agent_configuration(cfg,make_env(cfg,tasks[train_ids[0]]),'full'),101,'cpu')
    return cfg,agent,tasks,train_ids


def test_demonstrations_use_only_declared_training_tasks_and_legal_actions():
    from valve_rl.demonstrations import collect_demonstrations
    cfg,agent,tasks,train_ids=real_config_and_agent()
    data=collect_demonstrations(cfg,tasks,train_ids,'full')
    assert data['observations'].dtype==np.uint8
    assert data['masks'].dtype==np.bool_ and data['actions'].dtype==np.int64
    assert data['masks'][np.arange(len(data['actions'])),data['actions']].all()
    assert [r['task_id'] for r in data['records']]==train_ids
    assert len(data['actions'])==290
    assert all(r['success'] and r['coverage']==1 and r['steps']==145 for r in data['records'])
    assert data['label_consistency']['exact_observation_conflict_groups']==0
    # Even an otherwise reachable extension task must not silently join fitting.
    with pytest.raises(ValueError,match='training|declared'):
        collect_demonstrations(cfg,tasks,train_ids+[next(k for k in tasks if k not in train_ids)],'full')


def test_positive_fitting_updates_weights_but_leaves_rl_state_fresh(tmp_path):
    from valve_rl.demonstrations import initialize_agent
    cfg,agent,tasks,train_ids=real_config_and_agent()
    path=tmp_path/'source.pt'
    original=copy.deepcopy(agent.online.state_dict())
    checkpoint(path,dict(schema='evaluation_model_v1',method='full',seed=101,training_interactions=80000,
        agent_config=asdict(agent.config),online_state_dict=original,metadata={}))
    cfg['initial_model_path']=path
    cfg['warm_start']=dict(model='source.pt',model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_interactions=80000,behavior_updates=3,batch_size=8,learning_rate=.0003,
        batch_seed=2301,demonstrator='time_greedy')
    exploration=copy.deepcopy(agent.exploration_rng.bit_generator.state)
    replay_rng=copy.deepcopy(agent.replay.rng.bit_generator.state)
    before_torch=torch.get_rng_state().clone()
    record=initialize_agent(cfg,agent,tasks,train_ids,'full',tmp_path/'out')
    assert any(not torch.equal(v,original[k]) for k,v in agent.online.state_dict().items())
    assert record['behavior_updates']==3 and record['demonstration_observations']==290
    assert record['additional_online_interactions']==0
    assert all(torch.equal(v,agent.online.state_dict()[k]) for k,v in agent.target.state_dict().items())
    assert not agent.optimizer.state and len(agent.replay)==0
    assert agent.observe_count==agent.update_count==0
    assert agent.exploration_rng.bit_generator.state==exploration
    assert agent.replay.rng.bit_generator.state==replay_rng
    assert torch.equal(torch.get_rng_state(),before_torch)
    saved=json.loads((tmp_path/'out/demonstrations.json').read_text(encoding='utf-8'))
    assert saved['task_ids']==train_ids and saved['observations']==290
    assert not list((tmp_path/'out').glob('*.pt'))
