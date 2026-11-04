"""Explicit offline imitation initialization for a fresh fine-tuning stage.

Only declared training tasks supply demonstrations. An initialization imports
online weights, not replay, optimizer, target lag, exploration, or old counters.
The caller owns step-zero evaluation and the resumable online-training state.
"""
from collections import defaultdict
import copy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .agent import AgentConfig
from .baselines import run_baseline
from .storage import read_checkpoint,write_json
from .tasks import default_splits


SOURCE_COMPATIBILITY_FIELDS=(
    'observation_shape','num_actions','hidden','dueling','pool_shape',
    'budget_encoding','budget_scale','n_step','prioritized','double',
)


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _integer(value,label,minimum):
    if type(value) is not int or value<minimum:
        raise ValueError(f'{label} must be an integer >= {minimum}')
    return value


def _settings(config):
    warm=config['warm_start']
    if not isinstance(warm,dict):raise ValueError('warm_start must be a mapping')
    for name,minimum in [('source_interactions',1),('behavior_updates',0),('batch_size',1),('batch_seed',0)]:
        _integer(warm.get(name),f'warm_start.{name}',minimum)
    lr=warm.get('learning_rate')
    if isinstance(lr,bool) or not isinstance(lr,(int,float)) or not math.isfinite(lr) or lr<=0:
        raise ValueError('warm_start.learning_rate must be positive and finite')
    if warm.get('demonstrator') not in ('time_greedy','source_policy'):
        raise ValueError('warm_start.demonstrator must be time_greedy or source_policy')
    sha=warm.get('model_sha256')
    if (not isinstance(sha,str) or len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha)):
        raise ValueError('warm_start.model_sha256 must be a lowercase SHA-256 checksum')
    return warm


def collect_demonstrations(config,tasks,train_ids,variant='full',network=None):
    """Return physical, legal complete routes and their pre-action observations."""
    # Import lazily: runner calls initialize_agent and owns environment creation.
    from .runner import make_env
    declared,_,_=default_splits(tasks)
    if (not isinstance(train_ids,(list,tuple)) or list(train_ids)!=declared
            or len(set(train_ids))!=len(train_ids)):
        raise ValueError('demonstrations must use exactly the declared training task IDs in order')
    if variant!='full':raise ValueError('demonstration warm start currently supports only full')
    method=config.get('warm_start',{}).get('demonstrator','time_greedy')
    teachers={};source_routes={};refinement=None
    if method=='source_policy':
        if network is None:raise ValueError('source_policy requires the loaded source network')
        device=next(network.parameters()).device;was_training=network.training;network.eval()
        try:
            with torch.inference_mode():
                for task_id in train_ids:
                    env=make_env(config,tasks[task_id],variant);observation=env.reset()
                    while not env.done:
                        mask=torch.as_tensor(env.action_mask(),device=device)
                        logits=network(torch.as_tensor(observation,device=device).unsqueeze(0))[0]
                        action=int(logits.masked_fill(~mask,-torch.inf).argmax().item())
                        observation,_,_,_,_=env.step(action)
                    source_routes[task_id]=env.summary()
                    if not source_routes[task_id]['success']:
                        raise ValueError('source_policy must complete every declared training task')
        finally:network.train(was_training)
        from .trajectory_refinement import refine_training_routes
        teachers,refinement=refine_training_routes(config,tasks,train_ids,source_routes)
    observations=[];masks=[];actions=[];records=[]
    identities=defaultdict(set);geometry=defaultdict(set)
    for task_id in train_ids:
        teacher=teachers[task_id] if method=='source_policy' else run_baseline(make_env(config,tasks[task_id],variant),'time_greedy')
        if not teacher['success'] or teacher['coverage']!=1.:
            raise ValueError(f'demonstrator did not complete training task {task_id}')
        env=make_env(config,tasks[task_id],variant);observation=env.reset();total=0.
        for edge_id in teacher['route']:
            if env.done:raise ValueError('demonstration continues after task termination')
            mask=env.action_mask();action=env.action_for_edge(edge_id)
            if not mask[action] or env.edge_for_action(action)!=edge_id:
                raise ValueError('demonstration contains an illegal physical action')
            observations.append(observation.copy());masks.append(mask.copy());actions.append(action)
            identities[hashlib.sha256(observation.tobytes()+mask.tobytes()).hexdigest()].add(action)
            geometry[hashlib.sha256(observation[:7].tobytes()+mask.tobytes()).hexdigest()].add(action)
            observation,reward,_,_,_=env.step(action);total+=reward
        actual=env.summary()
        if (not env.done or not actual['success'] or actual['coverage']!=1.
                or actual['route']!=teacher['route'] or actual['steps']!=teacher['steps']
                or abs(actual['elapsed']-teacher['elapsed'])>1e-8
                or abs(total-sum(teacher['reward_terms'].values()))>1e-8):
            raise ValueError('demonstration does not reproduce its complete physical route')
        record_method='refined_source_policy' if refinement and refinement['enabled'] else method
        records.append(dict(task_id=task_id,method=record_method,steps=actual['steps'],
            coverage=actual['coverage'],success=actual['success'],elapsed=actual['elapsed'],
            episode_return=total,reward_terms=actual['reward_terms'],route=actual['route'],
            route_sha256=_digest(actual['route'])))
    if not actions:raise ValueError('demonstrations contain no training actions')
    obs=np.stack(observations);mask_array=np.stack(masks);action_array=np.array(actions,dtype=np.int64)
    digest=hashlib.sha256()
    for array in (obs,mask_array,action_array):digest.update(array.tobytes())
    conflicts=dict(exact_observation_conflict_groups=sum(len(v)>1 for v in identities.values()),
        first_seven_channels_conflict_groups=sum(len(v)>1 for v in geometry.values()),
        exact_unique_observation_groups=len(identities),first_seven_unique_groups=len(geometry))
    if conflicts['exact_observation_conflict_groups']:
        raise ValueError('the same demonstration observation has conflicting action labels')
    result=dict(observations=obs,masks=mask_array,actions=action_array,records=records,
                dataset_sha256=digest.hexdigest(),label_consistency=conflicts)
    if refinement is not None:
        result.update(refinement=refinement,source_policy_routes={tid:dict(route=r['route'],steps=r['steps'],
            elapsed=r['elapsed'],episode_return=sum(r['reward_terms'].values())) for tid,r in source_routes.items()})
    return result


@torch.inference_mode()
def _metrics(network,observations,masks,actions):
    network.eval()
    logits=network(observations).masked_fill(~masks,-torch.inf)
    return dict(masked_cross_entropy=float(F.cross_entropy(logits,actions).item()),
        action_accuracy=float((logits.argmax(dim=1)==actions).float().mean().item()))


def initialize_agent(config,agent,tasks,train_ids,variant,run_dir):
    """Initialize a fresh agent, returning an auditable offline/online ledger.

    No-warm-start runs are exact no-ops. A resumed trainer must restore its full
    checkpoint instead of calling this function a second time.
    """
    if not config.get('warm_start'):return None
    warm=_settings(config)
    if variant!='full':raise ValueError('demonstration warm start currently supports only full')
    if (agent.observe_count or agent.update_count or len(agent.replay)
            or agent.accumulator.state_dict()['queue']):
        raise ValueError('warm start requires a fresh agent with empty online learning state')
    path=Path(config['initial_model_path']).resolve()
    source_sha=hashlib.sha256(path.read_bytes()).hexdigest()
    if source_sha!=warm['model_sha256']:raise ValueError('source model checksum differs')
    saved=read_checkpoint(path)
    expected=dict(schema='evaluation_model_v1',method=variant,seed=agent.seed)
    if any(saved.get(k)!=v for k,v in expected.items()):
        raise ValueError('source checkpoint schema, identity, or source interaction count differs')
    source_phase=saved.get('training_interactions');metadata=saved.get('metadata',{})
    if type(source_phase) is not int or source_phase<1:raise ValueError('source checkpoint interaction count is invalid')
    source_total=metadata.get('total_online_interactions',source_phase)
    if 'total_online_interactions' in metadata:
        prior=metadata.get('source_online_interactions')
        if type(prior) is not int or prior<0 or type(source_total) is not int or prior+source_phase!=source_total:
            raise ValueError('source online lineage counters disagree')
    if source_total!=warm['source_interactions']:raise ValueError('source online interaction count differs')
    try:source_config=AgentConfig(**saved['agent_config'])
    except (KeyError,TypeError,ValueError) as exc:
        raise ValueError('source agent configuration is invalid') from exc
    if any(getattr(source_config,k)!=getattr(agent.config,k) for k in SOURCE_COMPATIBILITY_FIELDS):
        raise ValueError('source network, action, or observation configuration differs')
    # Validate/load into a separate network so a malformed source or failed
    # demonstration cannot partly mutate the caller's agent.
    staged=copy.deepcopy(agent.online)
    try:staged.load_state_dict(saved['online_state_dict'],strict=True)
    except (KeyError,RuntimeError,TypeError) as exc:
        raise ValueError('source online weights differ from the configured network') from exc
    updated=int(warm['behavior_updates']);data=None;history=[];batch_sha=None;clipped=0
    if updated or agent.config.demonstration_weight>0 or warm['demonstrator']=='source_policy':
        data=collect_demonstrations(config,tasks,train_ids,variant,network=staged)
    if updated:
        observations=torch.as_tensor(data['observations'],device=agent.device)
        masks=torch.as_tensor(data['masks'],device=agent.device)
        actions=torch.as_tensor(data['actions'],device=agent.device)
        indices_np=np.random.default_rng(warm['batch_seed']).integers(len(data['actions']),
            size=(updated,warm['batch_size']))
        batch_sha=hashlib.sha256(indices_np.tobytes()).hexdigest()
        indices=torch.as_tensor(indices_np,device=agent.device)
        optimizer=torch.optim.Adam(staged.parameters(),lr=warm['learning_rate'])
        history.append(dict(update=0,**_metrics(staged,observations,masks,actions)))
        for update,batch in enumerate(indices,start=1):
            staged.train();optimizer.zero_grad(set_to_none=True)
            logits=staged(observations[batch]).masked_fill(~masks[batch],-torch.inf)
            loss=F.cross_entropy(logits,actions[batch]);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(staged.parameters(),agent.config.grad_clip)
            clipped+=int(float(norm)>agent.config.grad_clip);optimizer.step()
            if update%50==0 or update==updated:
                history.append(dict(update=update,**_metrics(staged,observations,masks,actions)))
    source_options=asdict(source_config);current_options=asdict(agent.config)
    record=dict(schema='offline_initialization_v1',source_model=str(path),source_model_sha256=source_sha,
        source_online_interactions=warm['source_interactions'],source_method=variant,source_seed=agent.seed,
        source_checkpoint_interactions=source_phase,
        source_offline_behavior_updates=metadata.get('initialization_record',{}).get('behavior_updates',0),
        behavior_updates=updated,additional_online_interactions=0,
        demonstrator=warm['demonstrator'] if data else None,
        demonstration_task_ids=list(train_ids) if data else [],
        demonstration_observations=len(data['actions']) if data else 0,
        dataset_sha256=data['dataset_sha256'] if data else None,
        batch_order_sha256=batch_sha,batch_seed=warm['batch_seed'],batch_size=warm['batch_size'],
        behavior_learning_rate=warm['learning_rate'],gradient_clip=agent.config.grad_clip,
        clipped_behavior_updates=clipped,fit_history=history,
        final_masked_cross_entropy=history[-1]['masked_cross_entropy'] if history else None,
        final_action_accuracy=history[-1]['action_accuracy'] if history else None,
        reset_online_optimizer=True,reset_target_to_online=True,restored_source_replay=False,
        restored_source_optimizer=False,
        changed_training_options={k:dict(source=source_options[k],current=v)
            for k,v in current_options.items() if source_options[k]!=v})
    agent.online.load_state_dict(staged.state_dict())
    agent.target.load_state_dict(agent.online.state_dict())
    agent.target.eval().requires_grad_(False)
    agent.optimizer=torch.optim.Adam(agent.online.parameters(),lr=agent.config.lr)
    if agent.config.demonstration_weight>0:
        agent.set_demonstrations(data['observations'],data['masks'],data['actions'],list(train_ids))
        record.update(continual_demonstration_weight=agent.config.demonstration_weight,
            continual_demonstration_batch_size=agent.config.demonstration_batch_size,
            continual_dataset_sha256=agent.demonstrations.dataset_sha256)
    if data:
        write_json(Path(run_dir)/'demonstrations.json',dict(schema='training_demonstrations_v1',
            task_ids=list(train_ids),method=warm['demonstrator'],observations=len(data['actions']),
            dataset_sha256=data['dataset_sha256'],label_consistency=data['label_consistency'],
            routes=data['records']))
        if 'refinement' in data:
            record['trajectory_refinement']=data['refinement']
            record['source_policy_routes']=data['source_policy_routes']
            write_json(Path(run_dir)/'trajectory_refinement.json',dict(
                **data['refinement'],source_routes=data['source_policy_routes'],training_routes=data['records']))
    write_json(Path(run_dir)/'initialization.json',record)
    return record
