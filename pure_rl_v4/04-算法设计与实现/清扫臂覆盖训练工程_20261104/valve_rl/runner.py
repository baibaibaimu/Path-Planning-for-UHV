"""Full-map training, uninterrupted continuation, and shared evaluation."""
from pathlib import Path
from dataclasses import asdict
from datetime import datetime,timezone
import hashlib,json,signal,threading,time
import numpy as np
import torch
from .agent import AgentConfig,DQNAgent
from .config import VARIANTS,fingerprint,plain
from .environment import CoverageEnv
from .physics import ExecutionConfig
from .tasks import build_tasks,default_splits
from .storage import write_json,write_jsonl,append_jsonl,checkpoint,read_checkpoint,rollback_log
from .best_checkpoint import BestCheckpointTracker
from .demonstrations import initialize_agent


def training_accounting(config,step):
    warm=config.get('warm_start')
    if not warm:return {}
    return dict(source_online_interactions=warm['source_interactions'],
                warm_start_behavior_updates=warm['behavior_updates'],
                trajectory_refinement_enabled=bool(config.get('trajectory_refinement',{}).get('enabled',False)),
                continual_demonstration_weight=config['agent'].get('demonstration_weight',0.),
                continual_demonstration_batch_size=config['agent'].get('demonstration_batch_size',64)
                    if config['agent'].get('demonstration_weight',0.)>0 else 0,
                total_online_interactions=warm['source_interactions']+step)


def _check_initialization(config,record):
    warm=config.get('warm_start')
    if not warm:
        if record is not None:raise ValueError('unexpected initialization record')
        return
    expected=dict(source_model_sha256=warm['model_sha256'],
                  source_online_interactions=warm['source_interactions'],
                  behavior_updates=warm['behavior_updates'])
    if not isinstance(record,dict) or any(record.get(k)!=v for k,v in expected.items()):
        raise ValueError('initialization source or behavior update count differs')
    if config.get('trajectory_refinement') is not None:
        report=record.get('trajectory_refinement',{})
        if report.get('enabled')!=config['trajectory_refinement']['enabled']:
            raise ValueError('initialization trajectory refinement mode differs')
    if config['agent'].get('demonstration_weight',0.)>0:
        if (record.get('continual_demonstration_weight')!=config['agent']['demonstration_weight']
                or record.get('continual_demonstration_batch_size')!=config['agent']['demonstration_batch_size']
                or not isinstance(record.get('continual_dataset_sha256'),str)
                or len(record['continual_dataset_sha256'])!=64):
            raise ValueError('initialization continual demonstration provenance differs')


def _validation_row(config,records,variant,seed,step):
    successful=[r for r in records if r['success']]
    errors=[r['terminal_q_abs_error'] for r in records if r['terminal_q_abs_error'] is not None]
    return dict(method=variant,seed=seed,interaction=step,
        success_rate=len(successful)/len(records),mean_coverage=float(np.mean([r['coverage'] for r in records])),
        mean_elapsed=float(np.mean([r['elapsed'] for r in successful])) if successful else None,
        terminal_q_error_count=len(errors),mean_terminal_q_abs_error=float(np.mean(errors)) if errors else None,
        max_terminal_q_abs_error=max(errors) if errors else None,**training_accounting(config,step))

def make_tasks(config):
    return build_tasks(config['map_path'],starts=config.get('task_starts'),area_path=config.get('area_path'),
                       decision_mode=config['decision_mode'])

def make_env(config,task,variant='full'):
    return CoverageEnv(task,ExecutionConfig(**config['execution']),**config['environment'],
                       reward_kind='proxy' if variant=='proxy_full' else config['reward_kind'],
                       action_mode=config['action_mode'],reward_config=config['rewards'])

def setup_protocol(config,out):
    from .baselines import BASELINE_METHODS
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    tasks=make_tasks(config);train,validation,evaluation=default_splits(tasks)
    signature=fingerprint(config)
    path=out/'protocol.json'
    if path.exists():
        previous=json.loads(path.read_text(encoding='utf-8'))
        if previous.get('fingerprint')!=signature:
            raise ValueError('output protocol/configuration fingerprint differs; use a new output folder')
    protocol=dict(schema_version=1,fingerprint=signature,run_type=config['run_type'],
                  decision_mode=config['decision_mode'],action_mode=config['action_mode'],reward_kind=config['reward_kind'],
                  config=plain(config),seeds=config['seeds'],variants=config['variants'],
                  task_ids=evaluation,train_task_ids=train,validation_task_ids=validation,primary_task_ids=train,
                  expected_methods=config['variants']+list(BASELINE_METHODS),
                  map_sha256=hashlib.sha256(config['map_path'].read_bytes()).hexdigest(),
                  area_scope='declared simulation proxy unless user-supplied areas are provided',
                  checkpoint_selection=('success count, coverage, then lower elapsed only when all validation tasks complete; includes additional-interaction zero initialization'
                      if config.get('warm_start') else 'success count then coverage; ties retain earliest')+'; only declared validation tasks select best')
    if not path.exists():write_json(path,protocol)
    first=make_env(config,tasks[train[0]])
    write_json(out/'task_manifest.json',dict(
        task_ids=evaluation,observation_shape=first.observation_shape,num_actions=first.num_actions,
        graph_nodes=len(first.graph.nodes),graph_edges=len(first.graph.edges),surfaces=len(first.graph.surfaces),
        decision_mode=config['decision_mode'],action_mode=config['action_mode'],reward_kind=config['reward_kind'],
        tasks=[dict(task_id=t.task_id,start=t.start,total_area=sum(s.area for s in t.graph.surfaces.values()),metadata=t.metadata) for t in tasks.values()]))
    return tasks,train,validation,evaluation,signature

def agent_configuration(config,env,variant):
    if variant not in VARIANTS or variant not in config['variants']:raise ValueError('unknown or unplanned variant')
    parameters={**config['agent'],**VARIANTS[variant]}
    # A representation's normalization scale follows the actual task horizon;
    # raw YAML does not expose a competing budget_scale setting.
    parameters['budget_scale']=env.max_steps
    return AgentConfig(observation_shape=env.observation_shape,num_actions=env.num_actions,**parameters)

def evaluate_agent(agent,config,tasks,task_ids,variant):
    rows=[]
    for task_id in task_ids:
        env=make_env(config,tasks[task_id],variant);observation=env.reset();reason=None
        terminal_audit=dict(terminal_selected_q=None,terminal_reward=None,
                            terminal_q_abs_error=None,terminal_steps_remaining=None)
        begin=time.perf_counter()
        while not env.done:
            mask=env.action_mask()
            if not mask.any():reason='no_legal_action';break
            action=agent.act(observation,mask,epsilon=0.)
            before_observation=observation
            observation,reward,terminated,truncated,info=env.step(action)
            if terminated or truncated:
                reason=info.get('end_reason')
                with torch.inference_mode():
                    tensor=torch.as_tensor(before_observation,device=agent.device).unsqueeze(0)
                    selected_q=float(agent.online(tensor)[0,action].item())
                terminal_audit=dict(terminal_selected_q=selected_q,terminal_reward=float(reward),
                    terminal_q_abs_error=abs(selected_q-reward),
                    terminal_steps_remaining=env.max_steps-env.steps+1)
        rows.append(dict(task_id=task_id,**env.summary(),end_reason=reason,
                         inference_wall_seconds=time.perf_counter()-begin,**terminal_audit))
    return rows

def train_run(config,out,variant,seed,device='auto',resume=False,stop_after=None):
    out=Path(out);seed=int(seed)
    if seed not in config['seeds']:raise ValueError('seed is not in the configured protocol')
    tasks,train_ids,validation_ids,_,signature=setup_protocol(config,out)
    run_dir=out/'runs'/variant/f'seed_{seed}'
    last_path=run_dir/'last.pt'
    if last_path.exists() and not resume:
        raise FileExistsError(f'{last_path} exists; use --resume to continue it')
    if resume and not last_path.exists():raise FileNotFoundError(f'no resumable checkpoint: {last_path}')
    run_dir.mkdir(parents=True,exist_ok=True)
    task_rng=np.random.default_rng(seed+100000)
    task_id=train_ids[int(task_rng.integers(len(train_ids)))]
    env=make_env(config,tasks[task_id],variant)
    agent=DQNAgent(agent_configuration(config,env,variant),seed,device=device)
    warm=bool(config.get('warm_start'))
    selection=BestCheckpointTracker(run_dir,signature,variant,seed,validation_ids,
                                    allow_zero=warm,rank_full_elapsed=warm)
    initialization_record=None
    global_step=episode_index=0;episode_return=0.;episode_losses=[];wall_before=0.
    if resume:
        saved=read_checkpoint(last_path)
        if saved.get('schema')!='full_training_v1' or saved.get('fingerprint')!=signature:
            raise ValueError('checkpoint protocol/configuration fingerprint differs')
        if saved['method']!=variant or saved['seed']!=seed:raise ValueError('checkpoint method/seed differs')
        trainer=saved['trainer'];global_step=int(trainer['global_step'])
        initialization_record=trainer.get('initialization_record')
        _check_initialization(config,initialization_record)
        if warm:write_json(run_dir/'initialization.json',initialization_record)
        episode_index=int(trainer['episode_index']);episode_return=trainer['episode_return']
        episode_losses=trainer['episode_losses'];wall_before=trainer['wall_seconds']
        task_id=trainer['task_id'];env=make_env(config,tasks[task_id],variant)
        env.load_state_dict(trainer['environment'])
        task_rng.bit_generator.state=trainer['task_rng_state']
        agent.load_state_dict(saved['agent'])
        selection.load_state_dict(dict(best_validation_record=trainer.get('best_validation_record'),
            validation_model_records=trainer.get('validation_model_records',[])),global_step)
        for filename in ['training_episodes.jsonl','training_updates.jsonl','validation.jsonl']:
            rollback_log(run_dir/filename,global_step)
    else:
        selection.load_state_dict(dict(best_validation_record=None,validation_model_records=[]),0)
        for filename in ['training_episodes.jsonl','training_updates.jsonl','validation.jsonl']:
            rollback_log(run_dir/filename,-1)
        initialization_record=initialize_agent(config,agent,tasks,train_ids,variant,run_dir)
        _check_initialization(config,initialization_record)
        if warm:
            write_json(run_dir/'initialization.json',initialization_record)
            records=evaluate_agent(agent,config,tasks,validation_ids,variant)
            write_json(run_dir/'initial_validation.json',records)
            selection.record_validation(0,records,asdict(agent.config),agent.online.state_dict(),
                                        config['run_type'],str(agent.device))
            append_jsonl(run_dir/'validation.jsonl',_validation_row(config,records,variant,seed,0))
    write_json(run_dir/'run_config.json',dict(method=variant,seed=seed,fingerprint=signature,
               run_type=config['run_type'],agent_config=asdict(agent.config),device=str(agent.device),
               planned_interactions=config['training']['steps'],initialization_record=initialization_record,
               **training_accounting(config,0)))
    started=time.perf_counter();requested_stop=[False]
    old_handlers={}
    def request_stop(signum,frame):
        requested_stop[0]=True
        print('\nStop requested; saving after the current complete interaction.',flush=True)
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT,signal.SIGTERM):
            old_handlers[signum]=signal.signal(signum,request_stop)
    def save_last():
        trainer=dict(global_step=global_step,episode_index=episode_index,episode_return=episode_return,
                     episode_losses=episode_losses,task_id=task_id,environment=env.state_dict(),
                     task_rng_state=task_rng.bit_generator.state,wall_seconds=wall_before+time.perf_counter()-started,
                     initialization_record=initialization_record,
                     **selection.state_dict())
        checkpoint(last_path,dict(schema='full_training_v1',fingerprint=signature,method=variant,seed=seed,
                                 agent=agent.state_dict(),trainer=trainer))
    training=config['training'];target=int(training['steps']);stop_requested=False
    try:
        if warm and not resume:save_last()
        while global_step<target:
            observation=env.observation();mask=env.action_mask()
            if not mask.any():raise RuntimeError('training task has no legal action before completion')
            next_step=global_step+1
            fraction=min(1.,next_step/training['epsilon_decay_steps'])
            epsilon=training['epsilon_start']+(training['epsilon_end']-training['epsilon_start'])*fraction
            action=agent.act(observation,mask,epsilon)
            next_obs,reward,terminated,truncated,info=env.step(action)
            terminal=bool(terminated or truncated)
            next_mask=np.zeros(env.num_actions,dtype=bool) if terminal else env.action_mask()
            agent.observe(observation,action,reward,next_obs,terminal,next_mask)
            update=agent.learn();global_step=next_step;episode_return+=reward
            if update is not None:episode_losses.append(float(update['loss']))
            if terminal:
                episode_index+=1
                append_jsonl(run_dir/'training_episodes.jsonl',dict(method=variant,seed=seed,
                    interaction=global_step,episode=episode_index,task_id=task_id,
                    episode_return=episode_return,loss_mean=float(np.mean(episode_losses)) if episode_losses else None,
                    epsilon=epsilon,end_reason=info.get('end_reason'),**env.summary()))
                task_id=train_ids[int(task_rng.integers(len(train_ids)))];env=make_env(config,tasks[task_id],variant)
                episode_return=0.;episode_losses=[]
            if global_step%training['log_every']==0:
                row=dict(method=variant,seed=seed,interaction=global_step,epsilon=epsilon,
                         updates=agent.update_count,buffer_size=len(agent.replay),task_id=task_id,
                         current_coverage=env.summary()['coverage'],**(update or {}),**training_accounting(config,global_step))
                append_jsonl(run_dir/'training_updates.jsonl',row)
                elapsed=wall_before+time.perf_counter()-started
                write_json(run_dir/'progress.json',dict(**row,planned_interactions=target,wall_seconds=elapsed,
                           steps_per_second=global_step/max(elapsed,1e-9)))
                print(f'{variant} seed={seed} {global_step:,}/{target:,} steps | episodes={episode_index} updates={agent.update_count} | elapsed={elapsed:.1f}s',flush=True)
            if global_step%training['validate_every']==0:
                records=evaluate_agent(agent,config,tasks,validation_ids,variant)
                selection.record_validation(global_step,records,asdict(agent.config),
                    agent.online.state_dict(),config['run_type'],str(agent.device))
                append_jsonl(run_dir/'validation.jsonl',_validation_row(config,records,variant,seed,global_step))
            if global_step%training['checkpoint_every']==0:save_last()
            if requested_stop[0] or (stop_after is not None and global_step>=int(stop_after)):
                stop_requested=True;break
        save_last()
        complete=global_step>=target
        if complete:
            checkpoint(run_dir/'final_model.pt',dict(schema='evaluation_model_v1',fingerprint=signature,
                method=variant,seed=seed,agent_config=asdict(agent.config),online_state_dict={k:v.detach().cpu().clone() for k,v in agent.online.state_dict().items()},
                training_interactions=global_step,metadata=dict(device=str(agent.device),run_type=config['run_type'],
                    initialization_record=initialization_record,**training_accounting(config,global_step))))
            write_json(run_dir/'complete.json',dict(complete=True,method=variant,seed=seed,
                training_interactions=global_step,updates=agent.update_count,fingerprint=signature,run_type=config['run_type'],
                model_sha256=hashlib.sha256((run_dir/'final_model.pt').read_bytes()).hexdigest(),
                best_model_sha256=selection.best['model_sha256'] if selection.best else None,
                best_training_interactions=selection.best['training_interactions'] if selection.best else None,
                initialization_record=initialization_record,
                continual_demonstration_samples=agent.demonstrations.sampled_observations if agent.demonstrations else 0,
                continual_demonstration_updates=agent.demonstrations.sample_calls if agent.demonstrations else 0,
                **training_accounting(config,global_step)))
        else:
            write_json(run_dir/'stopped.json',dict(complete=False,global_step=global_step,method=variant,seed=seed))
        return dict(complete=complete,global_step=global_step,method=variant,seed=seed,
                    checkpoint=str(last_path),device=str(agent.device))
    finally:
        for signum,handler in old_handlers.items():signal.signal(signum,handler)

def _aggregate_evaluations(out):
    records=[]
    for path in sorted((Path(out)/'evaluations').glob('*.jsonl')):
        records.extend(json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip())
    write_jsonl(Path(out)/'evaluations.jsonl',records)
    return len(records)

def validate_completed_run(config,out,variant,seed,signature=None,tasks=None):
    signature=signature or fingerprint(config)
    directory=Path(out)/'runs'/variant/f'seed_{seed}'
    model=directory/'final_model.pt';marker=directory/'complete.json'
    if not model.is_file() or not marker.is_file():raise ValueError('completed checkpoint or marker is missing')
    saved=read_checkpoint(model);done=json.loads(marker.read_text(encoding='utf-8'))
    if saved.get('schema')!='evaluation_model_v1':raise ValueError('checkpoint schema is invalid')
    expected=dict(method=variant,seed=seed,fingerprint=signature,training_interactions=config['training']['steps'])
    if any(saved.get(k)!=v or done.get(k)!=v for k,v in expected.items()) or done.get('complete') is not True:
        raise ValueError('checkpoint identity or training budget differs from its configured run')
    model_sha=hashlib.sha256(model.read_bytes()).hexdigest()
    if done.get('model_sha256')!=model_sha:raise ValueError('checkpoint checksum differs from its completed marker')
    tasks=tasks or make_tasks(config);train,_,_=default_splits(tasks)
    expected_agent=agent_configuration(config,make_env(config,tasks[train[0]],variant),variant)
    if AgentConfig(**saved['agent_config'])!=expected_agent:raise ValueError('checkpoint agent configuration differs')
    if config.get('warm_start'):
        record=saved.get('metadata',{}).get('initialization_record')
        _check_initialization(config,record)
        path=directory/'initialization.json'
        if (done.get('initialization_record')!=record or not path.is_file()
                or json.loads(path.read_text(encoding='utf-8'))!=record):
            raise ValueError('completed initialization provenance differs')
    return saved,model_sha

def evaluate_runs(config,out,variants=None,seeds=None,device='auto'):
    out=Path(out);tasks,_,_,evaluation,signature=setup_protocol(config,out)
    missing=[];count=0
    for variant in variants or config['variants']:
        for seed in seeds or config['seeds']:
            run_dir=out/'runs'/variant/f'seed_{seed}';path=run_dir/'final_model.pt'
            if not path.exists() or not (run_dir/'complete.json').exists():
                missing.append(dict(method=variant,seed=seed,reason='final training not completed'));continue
            saved,model_sha=validate_completed_run(config,out,variant,seed,signature,tasks)
            agent=DQNAgent(AgentConfig(**saved['agent_config']),seed,device=device)
            agent.online.load_state_dict(saved['online_state_dict']);agent.online.eval()
            rows=evaluate_agent(agent,config,tasks,evaluation,variant)
            group='shared' if variant=='full' else 'comparison' if variant in ('vanilla_dqn','double_dqn') else 'ablation'
            for row in rows:row.update(method=variant,seed=seed,group=group,split='test',
                checkpoint=str(path.relative_to(out)),checkpoint_sha256=model_sha,
                training_interactions=saved['training_interactions'],run_type=config['run_type'],
                **training_accounting(config,saved['training_interactions']))
            write_jsonl(out/'evaluations'/f'{variant}_seed_{seed}.jsonl',rows);count+=len(rows)
            print(f'Evaluated {variant} seed={seed}: {len(rows)} tasks',flush=True)
    _aggregate_evaluations(out)
    write_json(out/'missing_evaluations.json',missing)
    return dict(evaluations=count,missing_runs=missing)

def evaluate_baselines(config,out,methods=None):
    from .baselines import BASELINE_METHODS,run_baseline
    out=Path(out);tasks,_,_,evaluation,_=setup_protocol(config,out);count=0
    for method in methods or BASELINE_METHODS:
        if method not in BASELINE_METHODS:raise ValueError('unknown baseline method')
        rows=[]
        for task_id in evaluation:
            row=run_baseline(make_env(config,tasks[task_id]),method)
            row.update(method=method,seed=None,task_id=task_id,group='comparison',split='test',checkpoint=None,training_interactions=0,run_type=config['run_type'])
            rows.append(row)
        write_jsonl(out/'evaluations'/f'{method}_baseline.jsonl',rows);count+=len(rows)
        print(f'Evaluated {method}: {len(rows)} tasks, success={sum(r["success"] for r in rows)}',flush=True)
    _aggregate_evaluations(out)
    return dict(evaluations=count)
