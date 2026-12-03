"""Summaries of logged learning updates; missing metrics are never zero-filled."""
from collections import defaultdict
import json
import math
from pathlib import Path
from .analysis import _read_jsonl, _write_csv, _mean

METRICS=('loss','mean_abs_td','unweighted_loss','raw_is_weight_mean','raw_is_weight_min',
         'raw_is_weight_max','effective_is_weight_mean','effective_is_weight_min',
         'effective_is_weight_max','grad_norm','grad_clipped','beta')
REQUIRED=('unweighted_loss','raw_is_weight_mean','effective_is_weight_mean','grad_norm','grad_clipped')


def learning_scale_report(output_root):
    root=Path(output_root); out=root/'analysis'; out.mkdir(parents=True,exist_ok=True)
    issues=[]; updates=[]; validation=[]
    for path in sorted((root/'runs').glob('*/seed_*/training_updates.jsonl')):
        for number,row in enumerate(_read_jsonl(path,issues),1):
            try:
                identity=dict(method=row['method'],seed=int(row['seed']),interaction=int(row['interaction']))
                if not isinstance(identity['method'],str) or identity['interaction']<0:
                    raise ValueError('invalid learning identity')
                clean=dict(identity)
                for name in METRICS:
                    value=row.get(name)
                    if value is None:continue
                    if name=='grad_clipped':
                        if not isinstance(value,bool):raise ValueError('grad_clipped must be boolean')
                        clean[name]=value
                    else:
                        value=float(value)
                        if not math.isfinite(value):raise ValueError(f'nonfinite {name}')
                        clean[name]=value
                updates.append(clean)
            except (KeyError,TypeError,ValueError) as error:
                issues.append(dict(file=str(path),record=number,reason=str(error)))
    for path in sorted((root/'runs').glob('*/seed_*/validation.jsonl')):
        for number,row in enumerate(_read_jsonl(path,issues),1):
            try:
                clean={name:row.get(name) for name in ('method','seed','interaction','mean_coverage',
                    'terminal_q_error_count','mean_terminal_q_abs_error','max_terminal_q_abs_error')}
                for name in ('mean_terminal_q_abs_error','max_terminal_q_abs_error'):
                    if clean[name] is not None and (not math.isfinite(float(clean[name])) or float(clean[name])<0):
                        raise ValueError('invalid terminal Q error')
                validation.append(clean)
            except (TypeError,ValueError) as error:
                issues.append(dict(file=str(path),record=number,reason=str(error)))
    grouped=defaultdict(list)
    for row in updates:grouped[row['method'],row['seed']].append(row)
    summary=[]
    for (method,seed),rows in sorted(grouped.items()):
        midpoint=max(row['interaction'] for row in rows)/2
        phases=[('all_logged',rows),('first_half',[r for r in rows if r['interaction']<=midpoint]),
                ('second_half',[r for r in rows if r['interaction']>midpoint])]
        for phase,observed in phases:
            if not observed:continue
            clips=[r['grad_clipped'] for r in observed if 'grad_clipped' in r]
            item=dict(method=method,seed=seed,phase=phase,observed_log_rows=len(observed),
                      missing_metric_rows=sum(any(name not in r for name in REQUIRED) for r in observed),
                      clip_observations=len(clips),clip_fraction=sum(clips)/len(clips) if clips else None)
            for name in METRICS:
                if name!='grad_clipped':item[name]=_mean([r[name] for r in observed if name in r])
            summary.append(item)
    _write_csv(out/'learning_updates.csv',updates,['method','seed','interaction',*METRICS])
    _write_csv(out/'validation_q_error.csv',validation,['method','seed','interaction','mean_coverage',
        'terminal_q_error_count','mean_terminal_q_abs_error','max_terminal_q_abs_error'])
    result=dict(summary=summary,logged_update_rows=len(updates),validation_rows=len(validation),issues=issues,
        interpretation='Statistics describe logged updates, not every optimizer step. Seed results remain separate. Missing fields remain absent/null. Terminal chosen-action Q is compared with its exact terminal reward.')
    (out/'learning_scale_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return result
