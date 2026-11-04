"""Training diagnostics from observed logs, independent of final-test selection."""
from collections import defaultdict
from pathlib import Path
import json
import math
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from .analysis import _font, _write_csv, _read_jsonl, _mean, LABELS, BASELINE_METHODS, LEARNING_METHODS

TERMS=('travel_time','first_clean','repeat_clean','node_time','milestone','completion','failure','frontier_progress')
TERM_LABELS=('行进作业时间','首次清扫','重复清扫','节点时间','覆盖阈值','完成','失败','距离势函数')


def training_diagnostics(output_root):
    root=Path(output_root);out=root/'analysis';out.mkdir(parents=True,exist_ok=True)
    coverage=[];groups=defaultdict(list);issues=[]
    for filename in sorted((root/'runs').glob('*/seed_*/*.jsonl')):
        if filename.name not in ('validation.jsonl','training_episodes.jsonl'):continue
        for line_number,line in enumerate(filename.read_text(encoding='utf-8').splitlines(),1):
            if not line.strip():continue
            try:
                row=json.loads(line);method=row['method'];seed=int(row['seed'])
                if filename.name=='validation.jsonl':
                    value=float(row['mean_coverage'])
                    if not math.isfinite(value) or not 0<=value<=1:raise ValueError('invalid coverage')
                    coverage.append(dict(method=method,seed=seed,interaction=int(row['interaction']),coverage=value))
                elif 'reward_terms' in row:
                    terms={name:float(row['reward_terms'][name]) for name in TERMS}
                    if not all(math.isfinite(v) for v in terms.values()):raise ValueError('nonfinite reward term')
                    groups[(method,seed)].append(terms)
            except (KeyError,TypeError,ValueError) as error:
                issues.append(dict(file=str(filename),line=line_number,error=str(error)))
    means=[dict(method=method,seed=seed,episodes=len(rows),
                **{name:sum(r[name] for r in rows)/len(rows) for name in TERMS})
           for (method,seed),rows in sorted(groups.items())]
    _write_csv(out/'validation_coverage_observed.csv',coverage,['method','seed','interaction','coverage'])
    _write_csv(out/'reward_component_means.csv',means,['method','seed','episodes',*TERMS])
    _font();fig,ax=plt.subplots(figsize=(8,4.6))
    by_method=defaultdict(lambda:defaultdict(list))
    for row in coverage:by_method[row['method']][row['interaction']].append(row['coverage'])
    for method,points in sorted(by_method.items()):
        xs=sorted(points);ax.plot(xs,[100*sum(points[x])/len(points[x]) for x in xs],label=LABELS.get(method,(method,))[0])
    if by_method:ax.legend(fontsize=8)
    else:ax.text(.5,.5,'尚无验证覆盖率记录',ha='center',transform=ax.transAxes)
    ax.set(xlabel='训练交互次数',ylabel='贪心验证平均覆盖率 / %',ylim=(0,102),title='验证覆盖率')
    ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'validation_coverage.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    methods=sorted({r['method'] for r in means})
    colors=('#577590','#43AA8B','#F3722C','#277DA1','#90BE6D','#4D908E','#F94144','#9B5DE5')
    positive=[0.]*len(methods);negative=[0.]*len(methods)
    for name,label,color in zip(TERMS,TERM_LABELS,colors):
        values=[];bottom=[]
        for i,method in enumerate(methods):
            rows=[r for r in means if r['method']==method]
            value=sum(r[name] for r in rows)/len(rows);values.append(value)
            bottom.append(positive[i] if value>=0 else negative[i])
            if value>=0:positive[i]+=value
            else:negative[i]+=value
        if methods:ax.bar(range(len(methods)),values,bottom=bottom,label=label,color=color)
    if methods:
        ax.set_xticks(range(len(methods)),[LABELS.get(m,(m,))[0] for m in methods],rotation=20)
        ax.legend(ncol=4,fontsize=8)
    else:ax.text(.5,.5,'尚无完整回合奖励记录',ha='center',transform=ax.transAxes)
    ax.axhline(0,color='black',lw=.7);ax.set(ylabel='每回合平均奖励',title='奖励分项（先按种子统计，再汇总）')
    fig.tight_layout();fig.savefig(out/'reward_components.png',dpi=180);plt.close(fig)
    result=dict(coverage_points=len(coverage),reward_episodes=sum(len(r) for r in groups.values()),
                reward_seed_means=means,log_issues=issues,
                interpretation='Observed training episodes and validation only; no interpolated or selected test results')
    (out/'diagnostics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


def primary_task_report(output_root):
    root=Path(output_root);out=root/'analysis';out.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8-sig'))
    primary_ids=set(protocol.get('primary_task_ids',protocol.get('train_task_ids',[])))
    invalid=[];raw=_read_jsonl(root/'evaluations.jsonl',invalid)
    methods=protocol.get('expected_methods',sorted({r.get('method') for r in raw if isinstance(r.get('method'),str)}))
    seeds=protocol.get('seeds',sorted({r.get('seed') for r in raw if isinstance(r.get('seed'),int) and not isinstance(r.get('seed'),bool)}))
    task_ids=set(protocol.get('task_ids',[r.get('task_id') for r in raw if isinstance(r.get('task_id'),str)]))|primary_ids
    expected={(method,seed) for method in methods for seed in ([None] if method in BASELINE_METHODS else seeds)}
    protocol_missing=[key for key in ('expected_methods','seeds','task_ids') if key not in protocol]
    if not primary_ids:protocol_missing.append('primary_task_ids')
    indexed={};conflict_keys=set();conflicts=[];unexpected=[];duplicates=0
    # Match analysis.py: test split, typed identities, finite physical metrics,
    # group-insensitive exact duplicates, and exclusion of conflicting identities.
    for number,row in enumerate(raw,1):
        if row.get('split','test')!='test':continue
        try:
            method,seed,task=row['method'],row['seed'],row['task_id']
            if not isinstance(method,str) or not isinstance(task,str) or not isinstance(row['success'],bool):
                raise ValueError('method/task_id must be strings and success a boolean')
            if seed is not None and (not isinstance(seed,int) or isinstance(seed,bool)):
                raise ValueError('seed must be an integer or null')
            if method in BASELINE_METHODS and seed is not None:
                raise ValueError('deterministic baselines must have seed=null')
            if method in LEARNING_METHODS and seed is None:
                raise ValueError('learning evaluation requires a training seed')
            coverage,elapsed=float(row['coverage']),float(row['elapsed'])
            if not math.isfinite(coverage) or not 0<=coverage<=1 or not math.isfinite(elapsed) or elapsed<0:
                raise ValueError('invalid coverage or elapsed value')
            key=(method,seed,task)
            if (method,seed) not in expected or task not in task_ids:
                unexpected.append(dict(method=method,seed=seed,task_id=task,reason='record is outside the planned run/task set'))
                continue
            if key in conflict_keys:continue
            if key in indexed:
                prior={k:v for k,v in indexed[key].items() if k not in ('group','groups')}
                current={k:v for k,v in row.items() if k not in ('group','groups')}
                if prior==current:duplicates+=1
                else:
                    conflicts.append(dict(method=method,seed=seed,task_id=task))
                    conflict_keys.add(key);del indexed[key]
            else:indexed[key]=row
        except (KeyError,ValueError,TypeError) as error:
            invalid.append(dict(file=str(root/'evaluations.jsonl'),record=number,reason=str(error)))
    rows=list(indexed.values())
    primary=[r for r in rows if r['task_id'] in primary_ids]
    extension=[r for r in rows if r['task_id'] not in primary_ids]
    missing=[];per_seed=[]
    for method,seed in sorted(expected,key=str):
        observed=[r for r in primary if r['method']==method and r['seed']==seed]
        absent=sorted(primary_ids-{r['task_id'] for r in observed})
        if absent:
            missing.append(dict(method=method,seed=seed,missing_tasks=absent,run_missing=not observed))
        successes=sum(r['success'] for r in observed)
        per_seed.append(dict(method=method,seed=seed,evaluations=len(observed),expected_evaluations=len(primary_ids),
                             successes=successes,failures=len(observed)-successes,
                             mean_coverage_pct=_mean([100*float(r['coverage']) for r in observed]),
                             success_rate_pct=100*successes/len(observed) if observed else None,
                             missing_tasks=absent,complete=bool(primary_ids) and not absent))
    complete=bool(primary) and not (missing or invalid or conflicts or unexpected or protocol_missing)
    summary=[]
    for method in methods:
        units=[r for r in per_seed if r['method']==method]
        observed=[r for r in units if r['evaluations']]
        if not observed:continue
        summary.append(dict(method=method,evaluations=sum(r['evaluations'] for r in observed),
                            successes=sum(r['successes'] for r in observed),failures=sum(r['failures'] for r in observed),
                            mean_coverage_pct=_mean([r['mean_coverage_pct'] for r in observed]),
                            success_rate_pct=_mean([r['success_rate_pct'] for r in observed]),
                            seeds_observed=len(observed),expected_seed_units=len(units),
                            complete=complete and all(r['complete'] for r in units)))
    fields=['method','seed','task_id','success','coverage','elapsed','steps']
    _write_csv(out/'primary_fixed_start.csv',primary,fields)
    _write_csv(out/'extension_tasks.csv',extension,fields)
    result=dict(run_type=protocol.get('run_type','unspecified'),complete=complete,missing=missing,
                per_seed_summary=per_seed,duplicate_count=duplicates,conflicting_records=conflicts,
                invalid_records=invalid,unexpected_records=unexpected,protocol_missing_fields=protocol_missing,
                expected_methods=methods,expected_seeds=seeds,
                primary_task_ids=sorted(primary_ids),primary_rows=primary,extension_rows=extension,summary=summary,
                interpretation='Primary tasks only; task means within each training seed, then equal-weight mean of observed seed means. Missing seeds are not filled with zeros. Deterministic baselines use each primary task once; planned extension records remain separate.')
    (out/'primary_fixed_start.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return result
