"""Measure paired decision workloads while holding physical routes fixed.

The saved refinement policy supplies the two routes once. Both representations
then execute those same physical routes; network answers are computed and
recorded but do not select a different route during the timed comparison.
"""
from copy import deepcopy
from pathlib import Path
import argparse
import csv
import hashlib
import json
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.decision_granularity.timing import Job, measure_pairs, summarize_samples

PRIMARY = ("uniform_r0_c49", "weighted_r0_c49")
PHYSICAL_FIELDS = (
    "elapsed", "distance", "moving", "cleaning", "overlap", "node_time",
    "work_area", "repeated_area",
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run_inference(actor, frames):
    checksum = 0
    for observation, mask in frames:
        checksum += actor.act(observation, mask, epsilon=0.0)
    return {"network_calls": len(frames), "action_checksum": checksum}


def run_episode(env, route, actor=None):
    observation = env.observation()
    calls = checksum = 0
    for edge_id in route:
        if env.done:
            raise ValueError("fixed route continues after terminal")
        mask = env.action_mask()
        if actor is not None:
            checksum += actor.act(observation, mask, epsilon=0.0)
            calls += 1
        action = env.action_for_edge(edge_id)
        if not mask[action]:
            raise ValueError("fixed route contains an illegal action")
        observation, _, _, _, _ = env.step(action)
    return {"summary": env.summary(), "network_calls": calls, "action_checksum": checksum}


def check_physics(actual, expected):
    if not actual["success"] or actual["coverage"] != 1.0:
        raise ValueError("the controlled route does not completely cover the task")
    for key in ("covered", "final_node"):
        if actual[key] != expected[key]:
            raise ValueError("physical route mismatch: " + key)
    for key in PHYSICAL_FIELDS:
        if abs(actual[key] - expected[key]) > 1e-7:
            raise ValueError("physical quantity differs between representations: " + key)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda"), default=["cpu", "cuda"])
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("outputs/decision_benchmark"))
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.warmups < 0:
        parser.error("positive repeats and nonnegative warmups required")
    if len(set(args.devices)) != len(args.devices):
        parser.error("devices must be distinct")
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out = out.resolve()
    if out.exists():
        raise FileExistsError("choose a new output directory; existing results are preserved: " + str(out))

    import numpy as np
    import torch
    from valve_rl.agent import AgentConfig, DQNAgent
    from valve_rl.config import load_config
    from valve_rl.runner import evaluate_agent, make_env, make_tasks
    from valve_rl.storage import read_checkpoint
    from valve_rl.topology import compress_grid, grid_graph
    from experiments.decision_granularity.replay import expand_route, frames_for_route, physical_replay

    torch.set_num_threads(1)
    if "cuda" in args.devices and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use --devices cpu")
    index = json.loads((ROOT / "models/index.json").read_text(encoding="utf-8"))
    matches = [item for item in index["models"] if item["id"] == "refinement_final"]
    if len(matches) != 1:
        raise ValueError("model index must identify exactly one refinement_final")
    entry = matches[0]
    model_path = ROOT / entry["path"]
    if digest(model_path) != entry["sha256"]:
        raise ValueError("refinement_final model checksum differs from models/index.json")
    saved = read_checkpoint(model_path)
    if saved["schema"] != "evaluation_model_v1" or saved["method"] != "full":
        raise ValueError("a full refinement evaluation model is required")
    cfg = load_config(ROOT / entry["config"])
    if cfg["decision_mode"] != "node":
        raise ValueError("the saved refinement policy must use node decisions")
    fine_cfg = deepcopy(cfg)
    fine_cfg["decision_mode"] = "grid"
    configs = {"node": cfg, "grid": fine_cfg}
    tasks = {mode: make_tasks(config) for mode, config in configs.items()}
    source_actor = DQNAgent(AgentConfig(**saved["agent_config"]), saved["seed"], "cpu")
    source_actor.online.load_state_dict(saved["online_state_dict"], strict=True)
    source_actor.online.eval()
    source_rows = evaluate_agent(source_actor, cfg, tasks["node"], list(PRIMARY), "full")
    del source_actor

    cases = {}
    physical_cases = []
    for task_id, original in zip(PRIMARY, source_rows):
        if not original["success"] or original["steps"] != 135:
            raise ValueError("the refinement model must reproduce a complete 135-decision route")
        expected_time = 1058.5 if task_id == "uniform_r0_c49" else 1180.3
        if abs(original["elapsed"] - expected_time) > 1e-7:
            raise ValueError("the saved refinement route differs from the published physical result")
        routes = {
            "node": original["route"],
            "grid": expand_route(tasks["node"][task_id], tasks["grid"][task_id], original["route"]),
        }
        if len(routes["grid"]) != 603:
            raise ValueError("the controlled route must expand to 603 grid moves")
        frames, summaries = {}, {}
        for mode in ("node", "grid"):
            frames[mode], summaries[mode] = frames_for_route(
                configs[mode], tasks[mode][task_id], routes[mode], max_steps=2048,
            )
            physics = physical_replay(
                tasks[mode][task_id], routes[mode], cfg["execution"], cfg["environment"]["node_extra_times"],
            )
            check_physics(summaries[mode], original)
            check_physics(physics, original)
            for key, value in original["reward_terms"].items():
                if abs(summaries[mode]["reward_terms"][key] - value) > 1e-7:
                    raise ValueError("reward differs on the controlled physical route: " + key)
        cases[task_id] = {"routes": routes, "frames": frames, "summaries": summaries}
        physical_cases.append({
            "task_id": task_id,
            "decisions": {mode: len(route) for mode, route in routes.items()},
            "decision_reduction_pct": 100 * (603 - 135) / 603,
            "graphs": {
                mode: {"nodes": len(tasks[mode][task_id].graph.nodes), "edges": len(tasks[mode][task_id].graph.edges)}
                for mode in routes
            },
            "physical_summaries": summaries,
            "route_sha256": {
                mode: hashlib.sha256(json.dumps(route, separators=(",", ":")).encode()).hexdigest()
                for mode, route in routes.items()
            },
        })

    out.mkdir(parents=True, exist_ok=False)
    raw, timings = [], []

    def record(metric, jobs, task_id=None, device="cpu", synchronize=None):
        samples = measure_pairs(jobs, args.repeats, args.warmups, synchronize=synchronize)
        for row in samples:
            row.update(metric=metric, task_id=task_id, device=device)
        raw.extend(samples)
        with (out / "raw_times.jsonl").open("w", encoding="utf-8") as handle:
            for row in raw:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
        with (out / "raw_times.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=("metric", "task_id", "device", "pair", "order", "mode", "seconds"))
            writer.writeheader()
            writer.writerows(raw)
        result = {"metric": metric, "task_id": task_id, "device": device, **summarize_samples(samples)}
        timings.append(result)
        print(
            f'{metric} {device} {task_id or "map"}: '
            f'node={result["node"]["mean_seconds"] * 1000:.3f} ms, '
            f'grid={result["grid"]["mean_seconds"] * 1000:.3f} ms',
            flush=True,
        )

    first = tasks["node"][PRIMARY[0]]

    def check_graph(graph, mode):
        expected = tasks[mode][PRIMARY[0]].graph
        if len(graph.nodes) != len(expected.nodes) or len(graph.edges) != len(expected.edges):
            raise ValueError("constructed topology differs from the controlled task")

    record("topology_build", {
        "node": Job(lambda: None, lambda: compress_grid(first.grid, forced_nodes=first.metadata["forced_starts"]), lambda graph: check_graph(graph, "node")),
        "grid": Job(lambda: None, lambda: grid_graph(first.grid), lambda graph: check_graph(graph, "grid")),
    })

    def create_env(mode, task_id):
        config = deepcopy(configs[mode])
        config["environment"]["max_steps"] = 2048
        return make_env(config, tasks[mode][task_id])

    def validate_episode(result, mode, task_id, network):
        case = cases[task_id]
        if result["network_calls"] != (len(case["routes"][mode]) if network else 0):
            raise ValueError("network invocation count differs from decision count")
        if result["summary"]["route"] != case["routes"][mode]:
            raise ValueError("timed run changed the controlled physical route")
        check_physics(result["summary"], case["summaries"][mode])

    for task_id, case in cases.items():
        record("environment_init", {
            mode: Job(lambda: None, lambda mode=mode: create_env(mode, task_id), lambda env: env.reset())
            for mode in ("node", "grid")
        }, task_id)
        envs = {mode: create_env(mode, task_id) for mode in ("node", "grid")}
        record("simulator_step", {
            mode: Job(envs[mode].reset, lambda mode=mode: run_episode(envs[mode], case["routes"][mode]),
                      lambda result, mode=mode: validate_episode(result, mode, task_id, False))
            for mode in ("node", "grid")
        }, task_id)

    for device in args.devices:
        actor = DQNAgent(AgentConfig(**saved["agent_config"]), saved["seed"], device)
        actor.online.load_state_dict(saved["online_state_dict"], strict=True)
        actor.online.eval()
        synchronize = (lambda: torch.cuda.synchronize(actor.device)) if device == "cuda" else None
        for task_id, case in cases.items():
            def validate_calls(result, mode):
                if result["network_calls"] != len(case["routes"][mode]):
                    raise ValueError("network invocation count differs from decision count")
            record("network_decision", {
                mode: Job(lambda: None, lambda mode=mode: run_inference(actor, case["frames"][mode]),
                          lambda result, mode=mode: validate_calls(result, mode))
                for mode in ("node", "grid")
            }, task_id, device, synchronize)
            envs = {mode: create_env(mode, task_id) for mode in ("node", "grid")}
            record("route_pipeline", {
                mode: Job(envs[mode].reset, lambda mode=mode: run_episode(envs[mode], case["routes"][mode], actor),
                          lambda result, mode=mode: validate_episode(result, mode, task_id, True))
                for mode in ("node", "grid")
            }, task_id, device, synchronize)
        del actor

    if digest(model_path) != entry["sha256"]:
        raise ValueError("source model changed during the benchmark")
    summary = {
        "schema": "portable_decision_granularity_v1", "complete": True, "training_performed": False,
        "physical_routes_equivalent": True, "physical_cases": physical_cases, "timings": timings,
        "raw_sample_count": len(raw), "raw_files": ["raw_times.jsonl", "raw_times.csv"],
        "metadata": {
            "python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__, "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if "cuda" in args.devices else None,
            "cpu_threads": torch.get_num_threads(), "devices": args.devices,
            "paired_repeats": args.repeats, "warmups": args.warmups, "route_budget": 2048,
            "clock": "time.perf_counter_ns", "alternating_pair_order": True,
            "cuda_synchronized_at_route_boundaries": True, "outlier_removal": False,
            "model_id": entry["id"], "model_file": entry["path"], "model_sha256": entry["sha256"],
            "config": entry["config"], "source_policy_device": "cpu",
            "network_answers_executed": False,
            "network_decision": "agent.act on precomputed observations; environment work excluded",
            "simulator_step": "fixed-route environment steps; network work excluded",
            "route_pipeline": "live observations, agent.act, and fixed-route environment steps",
            "setup_and_result_checks_outside_clock": True,
        },
    }
    write_json(out / "summary.json", summary)
    print("Completed:", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
