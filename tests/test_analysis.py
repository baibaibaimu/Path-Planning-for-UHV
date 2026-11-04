import csv
import importlib
import importlib.util
import json

import pytest


def analysis():
    assert importlib.util.find_spec("valve_rl.analysis") is not None, "analysis implementation is missing"
    return importlib.import_module("valve_rl.analysis")


LEARNING=("full","no_nstep","no_per","no_dueling","proxy_full","vanilla_dqn","double_dqn")
BASELINES=("nearest","time_greedy","astar_coverage","dfs")


def write_protocol(root,seeds=(1,2),tasks=("a","b")):
    (root/"protocol.json").write_text(json.dumps(dict(seeds=seeds,task_ids=tasks)),encoding="utf-8")


def records():
    rows=[]
    for method in LEARNING+BASELINES:
        for seed in ((1,2) if method in LEARNING else (None,)):
            for task in ("a","b"):
                success=not(method=="vanilla_dqn" and seed==2 and task=="b")
                rows.append(dict(method=method,seed=seed,task_id=task,group="comparison",split="test",
                                 success=success,coverage=1. if success else .5,elapsed=10. if task=="a" else 30.,
                                 steps=1,distance=1.,moving=1.,cleaning=1.,overlap=0.,node_time=0.,route=["e"],checkpoint=None))
    return rows


def write_rows(root,rows):
    (root/"evaluations.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")


def test_empty_analysis_reports_missing_without_fabricating_results(tmp_path):
    write_protocol(tmp_path)
    result=analysis().analyze_results(tmp_path)
    assert not result["complete"] and result["evaluation_count"] == 0
    assert result["missing_runs"]
    for filename in ("ablation.csv","comparison.csv","per_seed.csv"):
        assert list(csv.DictReader((tmp_path/"analysis"/filename).open(encoding="utf-8-sig"))) == []
    assert (tmp_path/"analysis"/"missing_runs.json").exists()


def test_comparison_uses_same_common_tasks_and_keeps_all_task_failure(tmp_path):
    write_protocol(tmp_path); write_rows(tmp_path,records())
    result=analysis().analyze_results(tmp_path)
    assert result["complete"] and result["common_tasks"] == ["a"]
    rows={r["method"]:r for r in result["comparison"]}
    assert rows["vanilla_dqn"]["success_rate_pct"] == 75
    assert rows["vanilla_dqn"]["failures"] == 1
    assert rows["vanilla_dqn"]["conditional_elapsed"] == 15
    assert all(r["common_elapsed"] == 10 for r in rows.values())
    assert rows["nearest"]["evaluations"] == 2
    assert rows["full"]["evaluations"] == 4
    assert (tmp_path/"analysis"/"comparison_success.png").exists()
    assert (tmp_path/"analysis"/"comparison_time.png").exists()


def test_missing_seed_tasks_are_identified_and_group_reuse_is_not_double_counted(tmp_path):
    write_protocol(tmp_path); rows=records()
    rows=[r for r in rows if not(r["method"]=="full" and r["seed"]==2 and r["task_id"]=="b")]
    duplicate=dict(rows[0],group="ablation");rows.append(duplicate)
    write_rows(tmp_path,rows)
    result=analysis().analyze_results(tmp_path)
    assert not result["complete"] and result["duplicate_count"] == 1
    assert any(r["method"]=="full" and r["seed"]==2 and r["missing_tasks"]==["b"] for r in result["missing_runs"])
    full=next(r for r in result["comparison"] if r["method"]=="full")
    assert full["evaluations"] == 3


def test_missing_method_does_not_produce_zero_or_a_false_common_comparison(tmp_path):
    write_protocol(tmp_path);write_rows(tmp_path,[r for r in records() if r["method"]!="dfs"])
    result=analysis().analyze_results(tmp_path)
    assert not result["complete"]
    assert not any(r["method"]=="dfs" for r in result["comparison"])
    assert result["common_tasks"] == []
    assert all(r["common_elapsed"] is None for r in result["comparison"])


def test_validation_logs_are_used_without_inventing_interactions(tmp_path):
    write_protocol(tmp_path);write_rows(tmp_path,records())
    run=tmp_path/"full_seed1";run.mkdir()
    (run/"validation.jsonl").write_text(json.dumps(dict(method="full",seed=1,interaction=100,success_rate=.5,mean_coverage=.8,mean_elapsed=10))+"\n",encoding="utf-8")
    result=analysis().analyze_results(tmp_path)
    assert result["validation_points"] == 1
    assert result["validation_interactions"] == [100]
    assert (tmp_path/"analysis"/"ablation_validation.png").exists()


def test_smoke_completion_is_never_identified_as_formal_results(tmp_path):
    write_protocol(tmp_path);write_rows(tmp_path,records())
    protocol=json.loads((tmp_path/"protocol.json").read_text())
    protocol["run_type"]="smoke"
    (tmp_path/"protocol.json").write_text(json.dumps(protocol))
    result=analysis().analyze_results(tmp_path)
    assert result["complete"] and result["run_type"] == "smoke"
    assert result["formal_results_available"] is False


def test_conflicting_duplicates_are_excluded_and_marked_incomplete(tmp_path):
    write_protocol(tmp_path);rows=records()
    rows.append(dict(rows[0],elapsed=999))
    write_rows(tmp_path,rows)
    result=analysis().analyze_results(tmp_path)
    assert not result["complete"] and len(result["conflicting_records"]) == 1
    assert result["evaluation_count"] == len(records())-1


def test_unexpected_seed_does_not_silently_join_a_formal_average(tmp_path):
    write_protocol(tmp_path);rows=records()
    rows.extend(dict(r,seed=999) for r in rows[:] if r["method"]=="full" and r["seed"]==1)
    write_rows(tmp_path,rows)
    result=analysis().analyze_results(tmp_path)
    assert not result["complete"] and result["unexpected_runs"]
    full=next(r for r in result["comparison"] if r["method"]=="full")
    assert full["evaluations"] == 4
