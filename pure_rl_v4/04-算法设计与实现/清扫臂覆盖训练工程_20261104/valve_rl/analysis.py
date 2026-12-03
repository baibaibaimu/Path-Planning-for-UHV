"""Analyze observed runs without completing missing experiments or hiding failures.

Comparison efficiency uses the fixed intersection of task IDs successful in all
comparison methods and all their training seeds. Coverage success remains an
all-task statistic. JSON retains missing runs and seed-level observations.
"""
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt

from .baselines import BASELINE_METHODS

ABLATION_METHODS = ("full", "no_nstep", "no_per", "no_dueling", "proxy_full")
COMPARISON_METHODS = ("full", "vanilla_dqn", "double_dqn") + BASELINE_METHODS
LEARNING_METHODS = ABLATION_METHODS + ("vanilla_dqn", "double_dqn")
ALL_METHODS = LEARNING_METHODS + BASELINE_METHODS
LABELS = {"full":("完整组合","Full"), "no_nstep":("去多步更新","No n-step"),
          "no_per":("去优先回放","No PER"), "no_dueling":("去Dueling","No Dueling"),
          "proxy_full":("代理奖励组合","Proxy reward"), "vanilla_dqn":("普通DQN","DQN"),
          "double_dqn":("Double DQN","Double DQN"), "nearest":("最近目标","Nearest"),
          "time_greedy":("时间贪心","Time greedy"), "astar_coverage":("A*覆盖启发式","A* coverage"),
          "dfs":("深度优先遍历","DFS")}
TABLE_FIELDS = ["method","evaluations","successes","failures","seeds_observed","success_rate_pct",
                "success_rate_sample_sd","conditional_elapsed","conditional_elapsed_sample_sd",
                "conditional_seed_count","common_task_count","common_elapsed","common_elapsed_sample_sd"]
SEED_FIELDS = ["method","seed","evaluations","successes","failures","success_rate_pct","conditional_elapsed"]


def _read_jsonl(path, issues):
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("record must be an object")
                rows.append(row)
            except (ValueError, TypeError) as exc:
                issues.append(dict(file=str(path), line=number, reason=str(exc)))
    return rows


def _mean(values):
    return mean(values) if values else None


def _sd(values):
    return stdev(values) if len(values)>1 else None


def _write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((name for name in ("Microsoft YaHei","SimHei","Noto Sans CJK SC","SimSun") if name in names), None)
    plt.rcParams["font.family"] = chosen or "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    return bool(chosen)


def _plot_bars(out, records, field, filename, title, ylabel, chinese):
    fig, ax = plt.subplots(figsize=(9,4.6))
    usable = [r for r in records if r[field] is not None]
    if usable:
        values = [r[field] for r in usable]
        ax.bar(range(len(usable)), values, color=["#166887"]+["#6699aa"]*(len(usable)-1))
        ax.set_xticks(range(len(usable)), [LABELS.get(r["method"],(r["method"],r["method"]))[0 if chinese else 1] for r in usable],rotation=18,ha="right")
        for i,value in enumerate(values):
            ax.annotate(f"{value:.2f}",(i,value),xytext=(0,4),textcoords="offset points",ha="center",fontsize=9)
        ax.set_ylim(0, max(values)*1.18 if max(values)>0 else 1)
    else:
        ax.text(.5,.5,"尚无可用评估结果" if chinese else "No available evaluation results",transform=ax.transAxes,ha="center")
        ax.set_xticks([])
    ax.set_title(title);ax.set_ylabel(ylabel);ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(out/filename,dpi=180);plt.close(fig)


def _log_identity(row, path):
    method = row.get("method", row.get("variant"))
    seed = row.get("seed")
    if method is None:
        match = re.search(r"("+"|".join(sorted(LEARNING_METHODS,key=len,reverse=True))+r")[/\\_-](?:seed[_-]?)?(\d+)",str(path.parent))
        if match:
            method, parsed_seed = match.groups()
            seed = int(parsed_seed) if seed is None else seed
    if method is None:
        method = next((part for part in reversed(path.parts) if part in LEARNING_METHODS), None)
    if seed is None:
        match = re.search(r"seed[_-]?(\d+)",str(path.parent))
        if match:
            seed = int(match.group(1))
    return method, seed


def _curves(root, out, chinese):
    issues, points, training = [], [], []
    for path in root.rglob("validation.jsonl"):
        if out in path.parents:
            continue
        for row in _read_jsonl(path, issues):
            method, seed = _log_identity(row,path)
            if method not in LEARNING_METHODS:
                continue
            try:
                interaction, rate = int(row["interaction"]), float(row["success_rate"])
                if interaction<0 or not math.isfinite(rate) or not 0<=rate<=1:
                    raise ValueError("invalid validation coordinate")
                points.append(dict(method=method,seed=seed,interaction=interaction,success_rate=rate))
            except (KeyError, ValueError, TypeError) as exc:
                issues.append(dict(file=str(path),reason=str(exc)))
    # Training episodes remain raw observations; absence never creates a zero
    # reward series. Only logged reward/return fields are plotted.
    for path in root.rglob("training_episodes.jsonl"):
        if out in path.parents:
            continue
        for row in _read_jsonl(path, issues):
            method, seed = _log_identity(row,path)
            reward = next((row[k] for k in ("episode_return","return","total_reward","reward") if k in row), None)
            interaction = row.get("interaction",row.get("total_interactions"))
            if method in LEARNING_METHODS and reward is not None and interaction is not None:
                try:
                    reward, interaction = float(reward), int(interaction)
                    if not math.isfinite(reward):
                        raise ValueError("non-finite training return")
                    training.append(dict(method=method,seed=seed,interaction=interaction,reward=reward))
                except (ValueError,TypeError) as exc:
                    issues.append(dict(file=str(path),reason=str(exc)))
    fig, ax = plt.subplots(figsize=(8,4.7))
    for method in ABLATION_METHODS:
        grouped = defaultdict(dict)
        for row in points:
            if row["method"] == method:
                grouped[row["interaction"]][row["seed"]] = row["success_rate"]
        if grouped:
            xs=sorted(grouped)
            ax.plot(xs,[100*mean(grouped[x].values()) for x in xs],marker="o",markersize=3,
                    label=LABELS[method][0 if chinese else 1])
    if ax.lines:
        ax.legend();ax.set_ylim(-2,102)
    else:
        ax.text(.5,.5,"尚无验证记录" if chinese else "No validation records",ha="center",transform=ax.transAxes)
    ax.set_xlabel("训练交互次数" if chinese else "Training interactions")
    ax.set_ylabel("验证成功率/%" if chinese else "Validation success (%)")
    ax.set_title("消融实验验证曲线" if chinese else "Ablation validation curves")
    ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/"ablation_validation.png",dpi=180);plt.close(fig)
    if training:
        fig,ax=plt.subplots(figsize=(8,4.7))
        for (method,seed) in sorted({(r["method"],r["seed"]) for r in training},key=str):
            subset=sorted((r for r in training if r["method"]==method and r["seed"]==seed),key=lambda r:r["interaction"])
            ax.plot([r["interaction"] for r in subset],[r["reward"] for r in subset],alpha=.4,
                    label=f"{LABELS[method][0 if chinese else 1]} {seed}")
        ax.set_xlabel("训练交互次数" if chinese else "Training interactions")
        ax.set_ylabel("回合回报" if chinese else "Episode return");ax.grid(alpha=.2)
        if len(ax.lines)<=10:ax.legend(fontsize=7)
        fig.tight_layout();fig.savefig(out/"training_returns.png",dpi=180);plt.close(fig)
    _write_csv(out/"validation_observed.csv",points,["method","seed","interaction","success_rate"])
    return dict(validation_points=len(points),validation_interactions=sorted({r["interaction"] for r in points}),
                training_points=len(training),log_issues=issues,
                curve_aggregation="At each logged interaction, mean of available seed observations; no interpolation or fabricated points")


def analyze_results(output_root: Path) -> dict:
    root=Path(output_root);out=root/"analysis";out.mkdir(parents=True,exist_ok=True)
    protocol_path=root/"protocol.json"
    protocol=json.loads(protocol_path.read_text(encoding="utf-8-sig")) if protocol_path.exists() else {}
    invalid=[];raw=_read_jsonl(root/"evaluations.jsonl",invalid)
    indexed={};duplicates=0;conflicts=[];conflict_keys=set()
    for index,row in enumerate(raw):
        if row.get("split","test") != "test":continue
        try:
            method,seed,task=row["method"],row["seed"],row["task_id"]
            if not isinstance(method,str) or not isinstance(task,str) or not isinstance(row["success"],bool):
                raise ValueError("method/task_id must be strings and success a boolean")
            if seed is not None and (not isinstance(seed,int) or isinstance(seed,bool)):
                raise ValueError("seed must be an integer or null")
            if method in BASELINE_METHODS and seed is not None:
                raise ValueError("deterministic baselines must have seed=null")
            if method in LEARNING_METHODS and seed is None:
                raise ValueError("learning evaluation requires a training seed")
            coverage,elapsed=float(row["coverage"]),float(row["elapsed"])
            if not math.isfinite(coverage) or not 0<=coverage<=1 or not math.isfinite(elapsed) or elapsed<0:
                raise ValueError("invalid coverage or elapsed value")
            key=(method,seed,task)
            if key in conflict_keys:continue
            if key in indexed:
                prior={k:v for k,v in indexed[key].items() if k not in ("group","groups")}
                current={k:v for k,v in row.items() if k not in ("group","groups")}
                if prior==current:duplicates+=1
                else:
                    conflicts.append(dict(method=method,seed=seed,task_id=task))
                    conflict_keys.add(key);del indexed[key]
            else:indexed[key]=row
        except (KeyError,ValueError,TypeError) as exc:
            invalid.append(dict(file=str(root/"evaluations.jsonl"),record=index+1,reason=str(exc)))
    rows=list(indexed.values())
    observed_seeds=sorted({r["seed"] for r in rows if r["seed"] is not None})
    seeds=protocol.get("seeds",observed_seeds or [101,202,303,404,505])
    task_ids=protocol.get("task_ids",sorted({r["task_id"] for r in rows}))
    expected_methods=protocol.get("expected_methods",list(ALL_METHODS))
    expected={(m,s) for m in expected_methods for s in ([None] if m in BASELINE_METHODS else seeds)}
    grouped=defaultdict(list)
    for row in rows:grouped[row["method"],row["seed"]].append(row)
    unexpected_runs=[dict(method=m,seed=s,evaluations=len(rs)) for (m,s),rs in grouped.items() if (m,s) not in expected]
    if unexpected_runs:
        rows=[r for r in rows if (r["method"],r["seed"]) in expected]
        grouped=defaultdict(list)
        for row in rows:grouped[row["method"],row["seed"]].append(row)
    missing=[]
    for method,seed in sorted(expected,key=str):
        actual={r["task_id"] for r in grouped[method,seed]}
        absent=sorted(set(task_ids)-actual);unexpected=sorted(actual-set(task_ids))
        if not actual or absent or unexpected:
            missing.append(dict(method=method,seed=seed,missing_tasks=absent,unexpected_tasks=unexpected,
                                run_missing=not actual,expected_task_count=len(task_ids),observed_task_count=len(actual)))
    per_seed=[]
    for (method,seed),observations in sorted(grouped.items(),key=lambda x:str(x[0])):
        if not observations:continue
        successful=[r for r in observations if r["success"]]
        per_seed.append(dict(method=method,seed=seed,evaluations=len(observations),successes=len(successful),
                             failures=len(observations)-len(successful),success_rate_pct=100*len(successful)/len(observations),
                             conditional_elapsed=_mean([float(r["elapsed"]) for r in successful])))
    # If an entire comparison run is absent, no common-set efficiency comparison
    # is reported. Partial task sets are intersected and explicitly marked missing.
    comparison_expected={(m,s) for m in COMPARISON_METHODS if m in expected_methods
                         for s in ([None] if m in BASELINE_METHODS else seeds)}
    common=[]
    if comparison_expected and all(grouped[key] for key in comparison_expected):
        common=sorted(set.intersection(*[{r["task_id"] for r in grouped[key] if r["success"]} for key in comparison_expected]))
    def summarize(method):
        observations=[r for r in rows if r["method"]==method]
        units=[r for r in per_seed if r["method"]==method]
        if not units:return None
        conditional=[r["conditional_elapsed"] for r in units if r["conditional_elapsed"] is not None]
        common_means=[]
        if common:
            for unit in units:
                subset=[float(r["elapsed"]) for r in grouped[method,unit["seed"]] if r["task_id"] in common and r["success"]]
                if len(subset)==len(common):common_means.append(mean(subset))
        rates=[r["success_rate_pct"] for r in units]
        return dict(method=method,evaluations=len(observations),successes=sum(r["success"] for r in observations),
                    failures=sum(not r["success"] for r in observations),seeds_observed=len(units),
                    success_rate_pct=mean(rates),success_rate_sample_sd=_sd(rates),conditional_elapsed=_mean(conditional),
                    conditional_elapsed_sample_sd=_sd(conditional),conditional_seed_count=len(conditional),
                    common_task_count=len(common),common_elapsed=_mean(common_means),common_elapsed_sample_sd=_sd(common_means))
    summaries={m:summarize(m) for m in ALL_METHODS}
    ablation=[summaries[m] for m in ABLATION_METHODS if summaries[m] is not None]
    comparison=[summaries[m] for m in COMPARISON_METHODS if summaries[m] is not None]
    complete=bool(rows) and not missing and not invalid and not conflicts and not unexpected_runs
    _write_csv(out/"ablation.csv",ablation,TABLE_FIELDS)
    _write_csv(out/"comparison.csv",comparison,TABLE_FIELDS)
    _write_csv(out/"per_seed.csv",per_seed,SEED_FIELDS)
    chinese=_font()
    status="" if complete else ("（结果不完整）" if chinese else " (incomplete)")
    run_type=protocol.get("run_type","unspecified")
    if run_type == "smoke":
        status += "（冒烟测试）" if chinese else " (smoke test)"
    _plot_bars(out,comparison,"success_rate_pct","comparison_success.png",
               ("路径规划方法覆盖成功率" if chinese else "Coverage success by method")+status,
               "完整覆盖成功率/%" if chinese else "Complete coverage success (%)",chinese)
    _plot_bars(out,comparison,"common_elapsed","comparison_time.png",
               ((f"共同成功任务时间 n={len(common)}") if chinese else f"Common successful tasks, n={len(common)}")+status,
               "模拟完工时间" if chinese else "Simulated completion time",chinese)
    curve_metadata=_curves(root,out,chinese)
    metadata=dict(complete=complete,evaluation_count=len(rows),raw_record_count=len(raw),duplicate_count=duplicates,
                  missing_runs=missing,invalid_records=invalid,conflicting_records=conflicts,
                  unexpected_runs=unexpected_runs,run_type=run_type,
                  formal_results_available=bool(complete and run_type=="formal"),
                  expected_methods=expected_methods,expected_seeds=seeds,expected_task_ids=task_ids,
                  protocol_present=protocol_path.exists(),protocol_inferred=not protocol_path.exists(),
                  ablation=ablation,comparison=comparison,per_seed=per_seed,common_tasks=common,
                  common_task_count=len(common),font_language="Chinese" if chinese else "English fallback",
                  statistical_unit="Learning: per-training-seed task means, then seed mean; baselines: one deterministic task set",
                  conditional_time="Successful tasks only within each seed; zero-success seeds have no conditional mean",
                  comparison_time="Identical task ID intersection successful in every comparison run, including all expected seeds",
                  precision_note="Figures show means; sample SD and seed observations are retained in CSV/JSON",
                  **curve_metadata)
    (out/"missing_runs.json").write_text(json.dumps(dict(complete=complete,missing_runs=missing,
                invalid_records=invalid,conflicting_records=conflicts,unexpected_runs=unexpected_runs),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return metadata
