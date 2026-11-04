"""Replay-checked coverage-route figures for the two experimental sections."""
from pathlib import Path
import json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from .analysis import _font,LABELS
from .runner import make_tasks,make_env
from .storage import write_json

def route_figures(config,output_root):
    root=Path(output_root);source=root/'evaluations.jsonl'
    if not source.exists():return dict(figures=0,routes_checked=0)
    records=[json.loads(line) for line in source.read_text(encoding='utf-8').splitlines() if line.strip()]
    tasks=make_tasks(config);out=root/'analysis/routes';out.mkdir(parents=True,exist_ok=True)
    candidates=[tid for tid in ['uniform_r0_c49','weighted_r0_c49'] if tid in tasks]
    if not candidates:candidates=list(tasks)[:2]
    chinese=_font();figures=checked=0
    methods=['full','vanilla_dqn','double_dqn','nearest','time_greedy','astar_coverage','dfs']
    for task_id in candidates:
        selected=[]
        for method in methods:
            available=[r for r in records if r.get('method')==method and r.get('task_id')==task_id]
            if available:selected.append(sorted(available,key=lambda r:-1 if r.get('seed') is None else r['seed'])[0])
        if not selected:continue
        fig,axes=plt.subplots(math.ceil(len(selected)/2),2,figsize=(14,2.6*math.ceil(len(selected)/2)),squeeze=False)
        for ax in axes.flat:ax.set_axis_off()
        for ax,row in zip(axes.flat,selected):
            env=make_env(config,tasks[task_id],row['method']);points=[env.graph.nodes[env.state.node]]
            for eid in row['route']:
                edge=env.graph.edges[eid]
                segment=edge.polyline or (env.graph.nodes[edge.u],env.graph.nodes[edge.v])
                segment=segment if env.state.node==edge.u else tuple(reversed(segment))
                env.step(env.action_for_edge(eid));points.extend(segment[1:])
            actual=env.summary()
            if (abs(actual['elapsed']-row['elapsed'])>1e-6 or abs(actual['coverage']-row['coverage'])>1e-8
                    or actual['success']!=row['success']):
                plt.close(fig);raise ValueError('recorded route and elapsed/coverage statistics disagree')
            checked+=1;ax.set_axis_on()
            ax.imshow(env.grid,cmap=ListedColormap(['white','#DDE2E5']),origin='upper',vmin=0,vmax=1,interpolation='nearest')
            path=np.asarray(points);ax.plot(path[:,1],path[:,0],lw=1.0,color='#176BA0',alpha=.8)
            missing=set(env.graph.surfaces)-set(actual['covered'])
            cells=[tuple(map(int,s.split(':')[1:])) for s in missing if s.startswith('cell:')]
            if cells:
                cells=np.asarray(cells);ax.scatter(cells[:,1],cells[:,0],s=6,c='#C23D32',alpha=.6)
            ax.scatter(path[0,1],path[0,0],s=25,c='#11925C',zorder=4)
            ax.scatter(path[-1,1],path[-1,0],s=25,c='#B52F27',marker='x',zorder=4)
            label=LABELS.get(row['method'],(row['method'],row['method']))[0 if chinese else 1]
            seed=f" seed={row['seed']}" if row.get('seed') is not None else ''
            ax.set_title(f"{label}{seed} | {actual['coverage']*100:.1f}% | T={actual['elapsed']:.1f}",fontsize=10)
            ax.set_xlim(-.8,env.grid.shape[1]-.2);ax.set_ylim(env.grid.shape[0]-.2,-.8)
            ax.tick_params(labelsize=8);ax.set_aspect('equal')
        status='（试跑）' if config['run_type']=='smoke' else ''
        fig.suptitle(f'{task_id} {status}',fontsize=12);fig.tight_layout(rect=(0,0,1,.96))
        fig.savefig(out/f'{task_id}.png',dpi=200);plt.close(fig);figures+=1
    report=dict(figures=figures,routes_checked=checked,run_type=config['run_type'],
                selection='first observed training seed, or the deterministic baseline; example tasks only')
    write_json(out/'verification.json',report);return report
