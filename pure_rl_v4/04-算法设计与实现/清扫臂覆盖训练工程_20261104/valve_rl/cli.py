"""Command-line interface for user-run full-map experiments."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import torch
from .config import load_config,plain,fingerprint
from .storage import write_json
from .runner import setup_protocol,train_run,evaluate_runs,evaluate_baselines,validate_completed_run

ROOT=Path(__file__).resolve().parents[1]

def parser():
    common=argparse.ArgumentParser(add_help=False)
    common.add_argument('--config',type=Path,default=ROOT/'configs/quick.yaml')
    common.add_argument('--out',type=Path,default=ROOT/'outputs/quick')
    common.add_argument('--device',default='auto',help='auto / cpu / cuda / cuda:0')
    common.add_argument('--variants',nargs='+')
    common.add_argument('--seeds',nargs='+',type=int)
    p=argparse.ArgumentParser(description='Full-map coverage training: ablation and method comparisons')
    sub=p.add_subparsers(dest='command',required=True)
    for name in ['doctor','prepare','train','evaluate','evaluate-best','baselines','analyze','suite','status']:
        child=sub.add_parser(name,parents=[common])
        if name in ['train','suite']:
            child.add_argument('--resume',action='store_true')
            child.add_argument('--resume-auto',action='store_true',help='resume existing runs, start missing runs')
            child.add_argument('--steps',type=int,help='override planned interactions; use a new output for changed budgets')
            child.add_argument('--stop-after',type=int,help='graceful early stop for continuation checks')
        if name=='evaluate':child.add_argument('--strict',action='store_true',help='nonzero exit if final runs are missing')
        if name=='baselines':child.add_argument('--methods',nargs='+')
        if name=='doctor':child.add_argument('--require-cuda',action='store_true')
    return p

def doctor(config):
    available=torch.cuda.is_available()
    info=dict(python=sys.version.split()[0],torch_version=torch.__version__,
              cuda_available=available,cuda_runtime=torch.version.cuda,
              gpu=torch.cuda.get_device_name(0) if available else None,
              gpu_memory_gb=round(torch.cuda.get_device_properties(0).total_memory/1024**3,2) if available else None,
              map=str(config['map_path']),run_type=config['run_type'],
              decision_mode=config['decision_mode'],action_mode=config['action_mode'],reward_kind=config['reward_kind'],
              planned_runs=len(config['variants'])*len(config['seeds']),
              interactions_per_run=config['training']['steps'])
    if config.get('warm_start'):
        info.update(source_online_interactions=config['warm_start']['source_interactions'],
                    offline_behavior_updates=config['warm_start']['behavior_updates'],
                    trajectory_refinement_enabled=bool(config.get('trajectory_refinement',{}).get('enabled',False)),
                    continual_demonstration_weight=config['agent'].get('demonstration_weight',0.),
                    total_online_interactions=config['warm_start']['source_interactions']+config['training']['steps'])
    if available:
        x=torch.arange(16,device='cuda',dtype=torch.float32).reshape(4,4)
        info['cuda_matmul_passed']=bool(torch.isfinite(x@x).all().item())
    print(json.dumps(plain(info),ensure_ascii=False,indent=2))
    return info

def _training(config,args):
    variants=args.variants or config['variants'];seeds=args.seeds or config['seeds']
    if any(v not in config['variants'] for v in variants):raise ValueError('requested variant not configured')
    if any(s not in config['seeds'] for s in seeds):raise ValueError('requested seed not configured')
    results=[]
    for variant in variants:
        for seed in seeds:
            directory=args.out/'runs'/variant/f'seed_{seed}'
            exists=(directory/'last.pt').is_file()
            if args.resume_auto and (directory/'complete.json').exists():
                setup_protocol(config,args.out)
                validate_completed_run(config,args.out,variant,seed)
                print(f'SKIP completed {variant} seed={seed}',flush=True);continue
            result=train_run(config,args.out,variant,seed,device=args.device,
                             resume=args.resume or (args.resume_auto and exists),stop_after=args.stop_after)
            results.append(result)
            if not result['complete']:
                print(json.dumps(result,ensure_ascii=False),flush=True)
                return results,False
    return results,True

def status(config,out):
    protocol=out/'protocol.json'
    if protocol.exists() and json.loads(protocol.read_text(encoding='utf-8')).get('fingerprint')!=fingerprint(config):
        raise ValueError('status protocol fingerprint differs from the selected configuration')
    rows=[]
    for variant in config['variants']:
        for seed in config['seeds']:
            directory=out/'runs'/variant/f'seed_{seed}'
            complete=directory/'complete.json';progress=directory/'progress.json';stopped=directory/'stopped.json'
            if complete.exists():
                data=json.loads(complete.read_text(encoding='utf-8'));state='complete';steps=data['training_interactions']
            elif stopped.exists():
                data=json.loads(stopped.read_text(encoding='utf-8'));state='saved';steps=data['global_step']
            elif progress.exists():
                data=json.loads(progress.read_text(encoding='utf-8'));state='running_or_saved';steps=data['interaction']
            else:state='not_started';steps=0
            rows.append(dict(method=variant,seed=seed,state=state,steps=steps))
    print(f"Run type: {config['run_type']} | Planned interactions per model: {config['training']['steps']:,}")
    if config.get('warm_start'):
        print(f"Source interactions: {config['warm_start']['source_interactions']:,} | Offline demonstration updates: {config['warm_start']['behavior_updates']} | This stage: {config['training']['steps']:,} additional interactions")
    print('method             seed   state                 interactions')
    for row in rows:print(f"{row['method']:<18} {row['seed']:<6} {row['state']:<21} {row['steps']:,}")
    print(f"Completed runs: {sum(r['state']=='complete' for r in rows)}/{len(rows)}")
    return rows

def main(argv=None):
    args=parser().parse_args(argv)
    try:
        config=load_config(args.config)
        if getattr(args,'steps',None) is not None:
            if args.steps<1:raise ValueError('--steps must be positive')
            config['training']['steps']=args.steps
        if args.command=='doctor':
            info=doctor(config)
            return 0 if not args.require_cuda or info['cuda_available'] else 2
        if args.command=='status':status(config,args.out);return 0
        if args.command=='prepare':
            tasks,train,validation,evaluation,signature=setup_protocol(config,args.out)
            print(json.dumps(dict(tasks=len(tasks),train=train,validation=validation,evaluation_count=len(evaluation),out=str(args.out)),ensure_ascii=False,indent=2));return 0
        if args.command=='evaluate-best':
            from .selection_evaluation import evaluate_best_runs
            result=evaluate_best_runs(config,args.out,args.variants,args.seeds,args.device)
            print(json.dumps(dict(complete=result['complete'],evaluation_count=result['evaluation_count'],missing_runs=result['missing_runs']),ensure_ascii=False,indent=2))
            return 0 if result['complete'] else 2
        if args.command in ['train','suite']:
            _,complete=_training(config,args)
            if not complete:return 130
            if args.command=='train':return 0
        if args.command in ['evaluate','suite']:
            result=evaluate_runs(config,args.out,args.variants,args.seeds,args.device)
            print(json.dumps(result,ensure_ascii=False),flush=True)
            if result['missing_runs'] and (args.command=='suite' or getattr(args,'strict',False)):return 2
            if args.command=='evaluate':return 0
        if args.command in ['baselines','suite']:
            result=evaluate_baselines(config,args.out,getattr(args,'methods',None));print(json.dumps(result),flush=True)
            if args.command=='baselines':return 0
        if args.command in ['analyze','suite']:
            from .analysis import analyze_results
            setup_protocol(config,args.out)
            result=analyze_results(args.out)
            from .visualization import route_figures
            result['route_figures']=route_figures(config,args.out)
            from .diagnostics import training_diagnostics
            result['training_diagnostics']=training_diagnostics(args.out)
            from .diagnostics import primary_task_report
            result['primary_fixed_start']=primary_task_report(args.out)
            from .learning_diagnostics import learning_scale_report
            result['learning_scale']=learning_scale_report(args.out)
            if args.command=='suite':
                from .selection_evaluation import evaluate_best_runs
                result['best_validation']=evaluate_best_runs(config,args.out,args.variants,args.seeds,args.device)
            best=result.get('best_validation')
            complete=result['complete'] and (best is None or best['complete'])
            print(json.dumps(dict(complete=complete,run_type=result['run_type'],
                formal_results_available=result['formal_results_available'],evaluation_count=result['evaluation_count'],
                missing_run_count=len(result['missing_runs']),analysis_dir=str(args.out/'analysis'),
                best_evaluation_count=best['evaluation_count'] if best else None,
                missing_best_count=len(best['missing_runs']) if best else None),ensure_ascii=False,indent=2))
            return 0 if complete else 2
    except (ValueError,FileNotFoundError,FileExistsError,RuntimeError) as error:
        print(f'ERROR: {error}',file=sys.stderr,flush=True);return 2
    return 0
