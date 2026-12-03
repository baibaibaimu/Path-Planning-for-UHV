"""Evaluate validation-selected models separately from final-model comparisons."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from .agent import AgentConfig,DQNAgent
from .config import fingerprint
from .runner import (validate_completed_run,make_tasks,make_env,agent_configuration,
                     evaluate_agent,setup_protocol)
from .tasks import default_splits
from .storage import read_checkpoint,write_json,write_jsonl
from .analysis import _write_csv


def validate_best_model(config,out,variant,seed):
    validate_completed_run(config,out,variant,seed)
    run=Path(out)/'runs'/variant/f'seed_{seed}'
    if not (run/'best_model.json').is_file() or not (run/'best_model.pt').is_file():
        raise FileNotFoundError('best validation model is missing; no completed validation may be available')
    record=json.loads((run/'best_model.json').read_text(encoding='utf-8'))
    done=json.loads((run/'complete.json').read_text(encoding='utf-8'))
    expected=dict(fingerprint=fingerprint(config),method=variant,seed=seed)
    if any(record.get(key)!=value for key,value in expected.items()):raise ValueError('best model identity differs')
    step=record.get('training_interactions')
    minimum_step=0 if config.get('warm_start') else 1
    if isinstance(step,bool) or not isinstance(step,int) or not minimum_step<=step<=config['training']['steps']:
        raise ValueError('best model training interactions are invalid')
    tasks=make_tasks(config);_,validation,_=default_splits(tasks)
    ids=record.get('validation_task_ids',[])
    if not isinstance(ids,list) or len(ids)!=len(validation) or set(ids)!=set(validation):
        raise ValueError('best selection task set differs from fixed validation tasks')
    successes=record.get('success_count');coverage=record.get('mean_coverage')
    if (isinstance(successes,bool) or not isinstance(successes,int) or not 0<=successes<=len(validation)
        or record.get('task_count')!=len(validation) or isinstance(coverage,bool)
        or not isinstance(coverage,(int,float)) or not math.isfinite(coverage) or not 0<=coverage<=1):
        raise ValueError('best selection metrics are invalid')
    sha=hashlib.sha256((run/'best_model.pt').read_bytes()).hexdigest()
    if (record.get('model_sha256')!=sha or done.get('best_model_sha256')!=sha
        or done.get('best_training_interactions')!=step):
        raise ValueError('best model is not bound to the completed training record')
    snapshot=(run/str(record.get('snapshot',''))).resolve()
    if not snapshot.is_relative_to(run.resolve()) or not snapshot.is_file():
        raise ValueError('best snapshot is missing or outside its run')
    if hashlib.sha256(snapshot.read_bytes()).hexdigest()!=sha:raise ValueError('best snapshot checksum differs')
    saved=read_checkpoint(run/'best_model.pt')
    if saved.get('schema')!='evaluation_model_v1' or any(saved.get(key)!=value for key,value in {**expected,'training_interactions':step}.items()):
        raise ValueError('best model payload identity differs')
    metadata=saved.get('metadata',{})
    metadata_keys=('validation_task_ids','success_count','task_count','mean_coverage','selection_rule')
    if config.get('warm_start'):
        elapsed=record.get('mean_complete_elapsed')
        if successes==len(validation):
            if (isinstance(elapsed,bool) or not isinstance(elapsed,(int,float))
                    or not math.isfinite(elapsed) or elapsed<=0 or coverage!=1.):
                raise ValueError('best complete validation elapsed is invalid')
        elif elapsed is not None:
            raise ValueError('partial best validation has no mean complete elapsed')
        metadata_keys+=('mean_complete_elapsed',)
    for key in metadata_keys:
        if key not in record or metadata.get(key)!=record[key]:raise ValueError('best model selection metadata differs')
    env=make_env(config,tasks[validation[0]],variant)
    if AgentConfig(**saved['agent_config'])!=agent_configuration(config,env,variant):
        raise ValueError('best agent configuration differs')
    return saved,record


def training_accounting(config, step):
    warm=config.get('warm_start')
    if not warm:return {}
    source=int(warm['source_interactions'])
    return dict(source_online_interactions=source,
        warm_start_behavior_updates=int(warm['behavior_updates']),
        trajectory_refinement_enabled=bool(config.get('trajectory_refinement',{}).get('enabled',False)),
        continual_demonstration_weight=config['agent'].get('demonstration_weight',0.),
        continual_demonstration_batch_size=config['agent'].get('demonstration_batch_size',64)
            if config['agent'].get('demonstration_weight',0.)>0 else 0,
        total_online_interactions=source+step)


def _summary(rows,variant,seed,role,step,primary_ids,config=None):
    primary=[r for r in rows if r['task_id'] in primary_ids]
    return dict(method=variant,seed=seed,checkpoint_role=role,training_interactions=step,
        primary_tasks=len(primary),primary_successes=sum(r['success'] for r in primary),
        primary_mean_coverage_pct=100*mean(r['coverage'] for r in primary),
        all_tasks=len(rows),all_successes=sum(r['success'] for r in rows),
        all_mean_coverage_pct=100*mean(r['coverage'] for r in rows),
        primary_mean_complete_elapsed=mean(r['elapsed'] for r in primary)
            if primary and all(r['success'] for r in primary) else None,
        **training_accounting(config or {},step))


def evaluate_best_runs(config,out,variants=None,seeds=None,device='auto'):
    out=Path(out);tasks,_,validation,evaluation,_=setup_protocol(config,out)
    missing=[];summaries=[];best_all=[]
    final_file=out/'evaluations.jsonl'
    final_all=[json.loads(s) for s in final_file.read_text(encoding='utf-8').splitlines() if s.strip()] if final_file.exists() else []
    for variant in variants or config['variants']:
        for seed in seeds or config['seeds']:
            try:saved,record=validate_best_model(config,out,variant,seed)
            except FileNotFoundError as error:
                missing.append(dict(method=variant,seed=seed,reason=str(error)));continue
            agent=DQNAgent(AgentConfig(**saved['agent_config']),seed,device)
            agent.online.load_state_dict(saved['online_state_dict']);agent.online.eval()
            rows=evaluate_agent(agent,config,tasks,evaluation,variant)
            primary=[r for r in rows if r['task_id'] in validation]
            if (sum(r['success'] for r in primary)!=record['success_count']
                or abs(mean(r['coverage'] for r in primary)-record['mean_coverage'])>1e-8):
                raise ValueError('best selection metrics do not reproduce from its saved model')
            if config.get('warm_start') and record['success_count']==len(validation):
                elapsed=mean(r['elapsed'] for r in primary)
                if abs(elapsed-record['mean_complete_elapsed'])>1e-7:
                    raise ValueError('best selection elapsed does not reproduce from its saved model')
            run=out/'runs'/variant/f'seed_{seed}'
            for row in rows:
                row.update(method=variant,seed=seed,group='best_validation',split='test',
                    checkpoint_role='best_validation',checkpoint=str((run/'best_model.pt').relative_to(out)),
                    checkpoint_sha256=record['model_sha256'],training_interactions=record['training_interactions'],
                    selection_task_ids=validation,run_type=config['run_type'],
                    **training_accounting(config,record['training_interactions']))
            write_jsonl(out/'best_evaluations'/f'{variant}_seed_{seed}.jsonl',rows)
            best_all.extend(rows)
            summaries.append(_summary(rows,variant,seed,'best_validation',record['training_interactions'],validation,config))
            finals=[r for r in final_all if r.get('method')==variant and r.get('seed')==seed]
            if len(finals)==len(evaluation) and {r['task_id'] for r in finals}==set(evaluation):
                done=json.loads((run/'complete.json').read_text(encoding='utf-8'))
                if any(r.get('checkpoint_sha256')!=done['model_sha256'] or r.get('training_interactions')!=config['training']['steps'] for r in finals):
                    raise ValueError('final evaluation provenance differs from its completed model')
                summaries.append(_summary(finals,variant,seed,'final',config['training']['steps'],validation,config))
            else:missing.append(dict(method=variant,seed=seed,reason='final evaluation rows are missing or duplicated'))
    write_jsonl(out/'best_evaluations.jsonl',best_all)
    report=dict(complete=not missing and bool(best_all),evaluation_count=len(best_all),missing_runs=missing,
        run_type=config['run_type'],selection_task_ids=validation,summary=summaries,
        interpretation='Best models were selected only on the fixed validation tasks. Final and validation-selected models remain separate, with their actual training interactions. Extension tasks never select models.')
    write_json(out/'analysis/selection_comparison.json',report)
    _write_csv(out/'analysis/selection_comparison.csv',summaries,['method','seed','checkpoint_role','training_interactions',
        'source_online_interactions','warm_start_behavior_updates','total_online_interactions',
        'primary_tasks','primary_successes','primary_mean_coverage_pct','primary_mean_complete_elapsed',
        'all_tasks','all_successes','all_mean_coverage_pct'])
    return report
