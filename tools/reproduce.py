#!/usr/bin/env python3
"""Replay published weights through the unchanged coverage environment.

This release adapter verifies the public file checksum and loads network weights
directly. Historical training fingerprints are provenance, not release checksums.
No training, teacher actions, route refinement, or checkpoint reselection occurs.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from valve_rl.agent import AgentConfig, DQNAgent
from valve_rl.baselines import BASELINE_METHODS, run_baseline
from valve_rl.config import load_config
from valve_rl.runner import make_env, make_tasks

PRIMARY_TASKS = ("uniform_r0_c49", "weighted_r0_c49")
DEFAULT_MODELS = (
    "refinement_final", "refinement_control_final", "time_reward_full_final",
    "time_reward_no_travel_final", "time_reward_no_node_final",
    "time_reward_no_time_final", "demo_weight_1_final", "demo_weight_0_final",
)
EXPECTED_PARAMETERS = 320965

# Frozen values from results/evidence/evidence.json, method_comparison and
# refinement/reward/strength ablations. Failure task values come from the source
# strength reports/completion_review.json final_primary records. They are assertions
# after execution, never policy inputs. Coverage below is a fraction [0, 1].
REFINED = ((1.0, True, 135, 1058.5), (1.0, True, 135, 1180.2999999999997))
CONTROL = ((1.0, True, 145, 1171.0), (1.0, True, 145, 1301.800000000001))
FAILED_ZERO = (
    (0.192090395480226, False, 600, None),
    (0.8415841584158423, False, 600, None),
)
EXPECTED_TASKS = {model_id: REFINED for model_id in DEFAULT_MODELS}
EXPECTED_TASKS["refinement_control_final"] = CONTROL
EXPECTED_TASKS["demo_weight_0_final"] = FAILED_ZERO
for _model_id in DEFAULT_MODELS:
    EXPECTED_TASKS[_model_id.removesuffix("_final") + "_best"] = (
        CONTROL if _model_id == "refinement_control_final" else REFINED
    )
EXPECTED_TASKS.update({
    "nearest": ((1.0, True, 130, 1090.0), (1.0, True, 133, 1253.5000000000005)),
    "astar_coverage": ((1.0, True, 134, 1124.5), (1.0, True, 134, 1245.4)),
    "time_greedy": CONTROL,
    "dfs": ((1.0, True, 154, 1357.0), (1.0, True, 154, 1495.9000000000028)),
})


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def release_path(value):
    """Resolve portable manifest paths without depending on the caller's cwd."""
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"manifest path leaves the release directory: {value}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def read_manifest():
    manifest = json.loads((ROOT / "models/index.json").read_text(encoding="utf-8"))
    entries = manifest["models"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("models/index.json must contain a nonempty models array")
    indexed = {}
    for entry in entries:
        model_id = entry["id"]
        if model_id in indexed:
            raise ValueError(f"duplicate model id: {model_id}")
        indexed[model_id] = entry
    return indexed


def load_agent(entry, device):
    path = release_path(entry["path"])
    actual_sha = sha256(path)
    if actual_sha != entry["sha256"]:
        raise ValueError(f"published model checksum differs: {entry['id']}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") != "evaluation_model_v1":
        raise ValueError(f"unsupported lightweight model schema: {entry['id']}")
    agent = DQNAgent(AgentConfig(**saved["agent_config"]), int(saved["seed"]), device=device)
    agent.online.load_state_dict(saved["online_state_dict"], strict=True)
    agent.online.eval()
    parameters = sum(parameter.numel() for parameter in agent.online.parameters())
    if parameters != EXPECTED_PARAMETERS:
        raise ValueError(f"unexpected network size for {entry['id']}: {parameters}")
    return agent, saved, actual_sha, parameters


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def metric_row(summary):
    """Separate elapsed attempt time from time to complete the whole task."""
    success = bool(summary["success"])
    return {
        "success": success,
        "coverage": float(summary["coverage"]),
        "coverage_pct": float(summary["coverage"]) * 100.0,
        "decisions": int(summary["steps"]),
        "completion_elapsed_seconds": float(summary["elapsed"]) if success else None,
        "attempt_elapsed_seconds": float(summary["elapsed"]),
        "distance": float(summary["distance"]),
        "moving_seconds": float(summary["moving"]),
        "cleaning_seconds": float(summary["cleaning"]),
        "overlap_seconds": float(summary["overlap"]),
        "node_time_seconds": float(summary["node_time"]),
        "work_area": float(summary["work_area"]),
        "repeated_area": float(summary["repeated_area"]),
        "reward_terms": summary["reward_terms"],
        "route": summary["route"],
    }


def replay_model(agent, config, task, variant):
    env = make_env(config, task, variant)
    if (tuple(env.observation_shape) != agent.config.observation_shape
            or env.num_actions != agent.config.num_actions
            or env.max_steps != agent.config.budget_scale):
        raise ValueError(f"environment and model dimensions/budget differ: {task.task_id}")
    observation = env.reset()
    episode_return, reason = 0.0, None
    synchronize(agent.device)
    started = perf_counter()
    while not env.done:
        mask = env.action_mask()
        if not mask.any():
            reason = "no_legal_action"
            break
        # The learned network and its legal-action mask choose every action.
        action = agent.act(observation, mask, epsilon=0.0)
        observation, reward, terminated, truncated, info = env.step(action)
        episode_return += float(reward)
        if terminated or truncated:
            reason = info.get("end_reason")
    synchronize(agent.device)
    return {
        "task_id": task.task_id, **metric_row(env.summary()),
        "episode_return": episode_return, "end_reason": reason,
        "replay_wall_seconds": perf_counter() - started,
    }


def summarize(rows, method_id, group, scope):
    complete = sum(row["success"] for row in rows)
    all_complete = complete == len(rows)
    mean = lambda key: sum(row[key] for row in rows) / len(rows)
    return {
        "method_id": method_id, "group": group, "scope": scope,
        "task_count": len(rows), "complete_tasks": complete,
        "success_rate": complete / len(rows),
        "mean_coverage_pct": mean("coverage_pct"),
        "mean_decisions": mean("decisions"),
        # A partial set does not have a comparable full-coverage completion time.
        "mean_complete_elapsed_seconds": mean("completion_elapsed_seconds") if all_complete else None,
        "mean_attempt_elapsed_seconds": mean("attempt_elapsed_seconds"),
        "mean_distance": mean("distance"),
        "mean_node_time_seconds": mean("node_time_seconds"),
        "mean_repeated_area": mean("repeated_area"),
    }


def summaries_for(rows, method_id, group):
    primary = [row for row in rows if row["task_id"] in PRIMARY_TASKS]
    summaries = [summarize(primary, method_id, group, "primary_two_tasks")]
    extension = [row for row in rows if row["task_id"] not in PRIMARY_TASKS]
    if extension:
        summaries.append(summarize(extension, method_id, group, "extension_tasks"))
        summaries.append(summarize(rows, method_id, group, "all_tasks_research_only"))
    return summaries


def compare_known(rows, method_id):
    """Check only the declared two-task results; extensions have no main claim."""
    if method_id not in EXPECTED_TASKS:
        return []
    by_task = {row["task_id"]: row for row in rows}
    comparisons = []
    keys = ("coverage", "success", "decisions", "completion_elapsed_seconds")
    for task_id, expected in zip(PRIMARY_TASKS, EXPECTED_TASKS[method_id]):
        actual = by_task[task_id]
        for key, target in zip(keys, expected):
            value = actual[key]
            if target is None or isinstance(target, bool):
                passed = value == target
            else:
                passed = math.isclose(value, target, rel_tol=1e-9, abs_tol=1e-7)
            comparisons.append({
                "method_id": method_id, "task_id": task_id, "metric": key,
                "expected": target, "actual": value, "passed": passed,
            })
    main = summarize([by_task[task_id] for task_id in PRIMARY_TASKS], method_id, "", "")
    expected = EXPECTED_TASKS[method_id]
    for key, target in (
        ("mean_coverage_pct", sum(item[0] for item in expected) * 50.0),
        ("mean_decisions", sum(item[2] for item in expected) / 2.0),
        ("mean_complete_elapsed_seconds", sum(item[3] for item in expected) / 2.0
         if all(item[1] for item in expected) else None),
    ):
        value = main[key]
        passed = value is None if target is None else math.isclose(value, target, rel_tol=1e-9, abs_tol=1e-7)
        comparisons.append({
            "method_id": method_id, "task_id": "primary_two_tasks", "metric": key,
            "expected": target, "actual": value, "passed": passed,
        })
    return comparisons


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "N/A" if row.get(key) is None else row[key] for key in fields})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu (default), auto, cuda, or cuda:0")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/reproduced")
    parser.add_argument("--all-tasks", action="store_true", help="also replay 18 research extension tasks")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), help="model IDs from models/index.json")
    args = parser.parse_args(argv)
    indexed = read_manifest()
    if len(set(args.models)) != len(args.models):
        parser.error("--models contains duplicate IDs")
    unknown = [model_id for model_id in args.models if model_id not in indexed]
    if unknown:
        parser.error(f"unknown model IDs: {', '.join(unknown)}")
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows, all_summaries, checks, model_metadata = [], [], [], []
    started = perf_counter()
    for model_id in args.models:
        entry = indexed[model_id]
        config = load_config(release_path(entry["config"]))
        tasks = make_tasks(config)
        task_ids = list(tasks) if args.all_tasks else list(PRIMARY_TASKS)
        agent, saved, checksum, parameters = load_agent(entry, args.device)
        rows = []
        for task_id in task_ids:
            row = replay_model(agent, config, tasks[task_id], saved["method"])
            row.update(method_id=model_id, group="learned", config=entry["config"],
                       role=entry["role"], seed=int(saved["seed"]), checkpoint_sha256=checksum)
            rows.append(row)
        all_rows.extend(rows)
        all_summaries.extend(summaries_for(rows, model_id, "learned"))
        checks.extend(compare_known(rows, model_id))
        model_metadata.append({
            "id": model_id, "path": entry["path"], "config": entry["config"],
            "role": entry["role"], "sha256": checksum,
            "source_sha256": entry.get("source_sha256"),
            "historical_training_fingerprint": saved.get("fingerprint"),
            "additional_training_interactions": saved["training_interactions"],
            "parameter_count": parameters, "device": str(agent.device),
        })
        main_summary = all_summaries[-1] if not args.all_tasks else all_summaries[-3]
        elapsed = main_summary["mean_complete_elapsed_seconds"]
        print(f"{model_id}: coverage={main_summary['mean_coverage_pct']:.8f}% "
              f"decisions={main_summary['mean_decisions']:g} "
              f"complete_elapsed={'N/A' if elapsed is None else f'{elapsed:.6f} s'}", flush=True)
        del agent, saved
        gc.collect()

    # The four methods share the reference physical environment and stopping cap.
    # Their routes are planned independently by the original baseline module.
    baseline_config = load_config(ROOT / "configs/quick.yaml")
    tasks = make_tasks(baseline_config)
    task_ids = list(tasks) if args.all_tasks else list(PRIMARY_TASKS)
    for method in BASELINE_METHODS:
        rows = []
        for task_id in task_ids:
            result = run_baseline(make_env(baseline_config, tasks[task_id]), method)
            rows.append({
                "method_id": method, "group": "traditional_baseline", "task_id": task_id,
                "config": "configs/quick.yaml", "role": "baseline",
                **metric_row(result), "episode_return": float(sum(result["reward_terms"].values())),
                "end_reason": result["failure_reason"] or "full_coverage",
                "replay_wall_seconds": float(result["wall_seconds"]),
                "planning_seconds": float(result["planning_seconds"]),
            })
        all_rows.extend(rows)
        all_summaries.extend(summaries_for(rows, method, "traditional_baseline"))
        checks.extend(compare_known(rows, method))
        print(f"{method}: replayed {len(rows)} tasks", flush=True)

    verification = {
        "passed": all(check["passed"] for check in checks),
        "check_count": len(checks), "checks": checks,
        "reference": "Frozen primary-task values from results/evidence/evidence.json and strength completion-review evidence",
        "relative_tolerance": 1e-9, "absolute_tolerance": 1e-7,
    }
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "torch": str(torch.__version__),
        "numpy": str(np.__version__), "requested_device": args.device,
        "epsilon": 0.0, "primary_task_ids": list(PRIMARY_TASKS),
        "all_tasks_requested": args.all_tasks,
        "aggregation": "equal-weight arithmetic task means; complete elapsed is null if any task fails",
        "network_actions": "masked greedy DQN only; no teacher/refiner at evaluation",
        "elapsed_units": "seconds from declared simulation physics; not wall-clock runtime",
        "wall_seconds": perf_counter() - started, "models": model_metadata,
    }
    write_json(args.out / "replay.json", {
        "schema": "public_reproduction_v1", "metadata": metadata,
        "tasks": all_rows, "summaries": all_summaries, "verification": verification,
    })
    write_json(args.out / "summary.json", {"schema": "public_reproduction_summary_v1", "summaries": all_summaries})
    write_json(args.out / "verification.json", verification)
    task_fields = [
        "method_id", "group", "role", "task_id", "config", "success", "coverage_pct",
        "decisions", "completion_elapsed_seconds", "attempt_elapsed_seconds", "distance",
        "moving_seconds", "cleaning_seconds", "overlap_seconds", "node_time_seconds",
        "work_area", "repeated_area", "episode_return", "replay_wall_seconds",
    ]
    write_csv(args.out / "tasks.csv", all_rows, task_fields)
    write_csv(args.out / "summary.csv", all_summaries, list(all_summaries[0]))
    print(f"{'PASS' if verification['passed'] else 'FAIL'}: {len(checks)} reference checks; output {args.out}", flush=True)
    return 0 if verification["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
