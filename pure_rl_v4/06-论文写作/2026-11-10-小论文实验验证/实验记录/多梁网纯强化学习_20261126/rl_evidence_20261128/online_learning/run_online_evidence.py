"""Measure the contribution of online training against its weight initialization."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter


OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
ARCHIVE = PROJECT / "stability_v2"
SUITE = ARCHIVE / "heldout_stress"
SEEDS = (101, 202, 303)
MODE = "without_onward"
BASELINES = ("astar_coverage", "time_greedy")


def paired_summary(reference, trained):
    if len(reference) != len(trained) or not reference:
        raise ValueError("A paired comparison requires matching nonempty samples")
    both = [(a, b) for a, b in zip(reference, trained) if a["success"] and b["success"]]
    return dict(
        pairs=len(reference), reference_success=sum(r["success"] for r in reference),
        trained_success=sum(r["success"] for r in trained),
        gained=sum(not a["success"] and b["success"] for a, b in zip(reference, trained)),
        lost=sum(a["success"] and not b["success"] for a, b in zip(reference, trained)),
        both_complete=len(both),
        paired_reference_time=mean(a["completion_time"] for a, _ in both) if both else None,
        paired_trained_time=mean(b["completion_time"] for _, b in both) if both else None,
    )


def scene_key(row):
    return row["map"], tuple(row["start"]), row["template"]


def prepare():
    from train_multimap import MAX_STEPS, hash_file, read
    from valve_rl.storage import write_json

    if (OUT / "protocol.json").exists():
        raise FileExistsError("The fixed comparison has already been registered")
    maps = read(SUITE / "suite.json")
    scenes = [dict(index=index, map=m["map"], start_index=i, start=m["starts"][i], template=t)
              for index, (m, i, t) in enumerate(
                  (m, i, t) for m in maps for i in range(len(m["starts"])) for t in ("uniform", "weighted"))
              if i < 2]
    if len(maps) != 4 or len(scenes) != 16:
        raise ValueError("Expected four archived stress graphs and sixteen matched conditions")
    write_json(OUT / "protocol.json", dict(
        scenes=scenes, training_feature_mode=MODE, seeds=SEEDS,
        scene_selection="first two fixed starts in each of the four stress-map manifests",
        suite_hash=hash_file(SUITE / "suite.json"), training_suite_hash=hash_file(ARCHIVE / "suite.json"),
        selected_models={str(s): hash_file(ARCHIVE / f"seed_{s}/selected_model.pt") for s in SEEDS},
        archived_evaluations={str(s): hash_file(ARCHIVE / f"paired_seed_{s}.json") for s in SEEDS},
        checkpoint_interactions=80000, full_training_interactions=100000, demonstrations=0,
        network_evaluation_epsilon=0, tie_random_seed="training seed × 10007 + full suite scene index",
        max_node_actions=MAX_STEPS, baselines=BASELINES,
        primary_metric="complete target coverage by 600 node actions",
        time_metric="simulated job time, only compared when both policies complete",
        wall_time_metric="time to choose and execute a complete simulated attempt on the same CPU, excluding static map construction",
        no_baseline_routes_used_for_learning=True,
    ))


def protocol():
    from train_multimap import hash_file, read

    spec = read(OUT / "protocol.json")
    if (hash_file(SUITE / "suite.json") != spec["suite_hash"]
            or hash_file(ARCHIVE / "suite.json") != spec["training_suite_hash"]):
        raise ValueError("Archived suite has changed")
    return spec


def online():
    import numpy as np
    import torch

    from compare_onward import model_for
    from edge_dqn import EdgeValueNetwork
    from train_multimap import TaskPool, hash_file, read, rollout
    from valve_rl.storage import write_json

    spec = protocol()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pool = TaskPool(SUITE, "test", feature_mode=MODE)
    for seed in SEEDS:
        history_path = ARCHIVE / f"paired_seed_{seed}.json"
        model_path = ARCHIVE / f"seed_{seed}/selected_model.pt"
        if (hash_file(history_path) != spec["archived_evaluations"][str(seed)]
                or hash_file(model_path) != spec["selected_models"][str(seed)]):
            raise ValueError(f"Changed source checkpoint/evaluation for seed {seed}")
        trained_model, interactions = model_for(ARCHIVE, seed, MODE)
        if interactions != spec["checkpoint_interactions"]:
            raise ValueError(f"Unexpected selected interaction for seed {seed}")
        torch.manual_seed(seed)
        initial_model = EdgeValueNetwork(trained_model.encode[0].in_features).eval()
        original = sha256()
        for name, parameter in initial_model.state_dict().items():
            original.update(name.encode("utf-8"))
            original.update(parameter.numpy().tobytes())
        if all(torch.equal(param, trained_model.state_dict()[name])
               for name, param in initial_model.state_dict().items()):
            raise ValueError(f"No parameters changed after training for seed {seed}")
        recorded = {scene_key(row): row[MODE] for row in read(history_path)["records"]
                    if row["scope"] == "independent"}
        rows = []
        for scene in spec["scenes"]:
            case = scene["map"], scene["start_index"], scene["template"]
            tie_seed = seed * 10007 + scene["index"]
            pool.get(*case)
            for policy, model, steps in (("random_weights", initial_model, 0),
                                         ("online_rewards", trained_model, interactions)):
                started = perf_counter()
                outcome = rollout(pool, case, model, np.random.default_rng(tie_seed), routes=True)
                wall = perf_counter() - started
                if policy == "online_rewards":
                    old = recorded[scene_key(outcome)]
                    for field in ("route", "covered", "success", "steps", "area_coverage", "completion_time"):
                        if outcome[field] != old[field]:
                            raise ValueError(f"Archived trained rollout differs on seed {seed}, {case}, {field}")
                rows.append(dict(**outcome, seed=seed, policy=policy,
                                 training_interactions=steps, evaluation_wall_seconds=wall))
        write_json(OUT / f"online_seed_{seed}.json", dict(initial_weights_sha256=original.hexdigest(), rows=rows))
        print(seed, {method: sum(r["success"] for r in rows if r["policy"] == method)
                     for method in ("random_weights", "online_rewards")}, flush=True)


def baseline(method, parts, shard):
    from train_multimap import TaskPool
    from valve_rl.baselines import run_baseline
    from valve_rl.storage import write_json

    spec = protocol()
    pool = TaskPool(SUITE, "test", feature_mode=MODE)
    rows = []
    for scene in spec["scenes"][shard::parts]:
        case = scene["map"], scene["start_index"], scene["template"]
        env, _ = pool.get(*case)
        result = run_baseline(env, method)
        success = result["success"]
        rows.append(dict(map=scene["map"], start=scene["start"], template=scene["template"],
                         task_id=env.task.task_id, policy=method, seed=None, training_interactions=0,
                         success=success, area_coverage=result["coverage"], covered=result["covered"],
                         covered_cells=len(result["covered"]), target_cells=pool.maps[scene["map"]]["target_cells"],
                         steps=result["steps"], route=result["route"], attempt_time=result["elapsed"],
                         completion_time=result["elapsed"] if success else None,
                         repeated_area=result["repeated_area"], distance=result["distance"],
                         node_time=result["node_time"], evaluation_wall_seconds=result["wall_seconds"],
                         planning_seconds=result["planning_seconds"], failure_reason=result["failure_reason"]))
        print(method, scene["map"], scene["start"], scene["template"], success, result["steps"],
              round(result["elapsed"], 3), round(result["wall_seconds"], 3), flush=True)
    write_json(OUT / f"baseline_{method}_{shard}.json", rows)


def summarize():
    from train_multimap import read
    from valve_rl.storage import write_json

    spec = protocol()
    all_rows = [r for seed in SEEDS for r in read(OUT / f"online_seed_{seed}.json")["rows"]]
    baselines = {method: [r for path in sorted(OUT.glob(f"baseline_{method}_*.json")) for r in read(path)]
                 for method in BASELINES}
    for rows in baselines.values():
        all_rows.extend(rows)
    expected = {scene_key(scene) for scene in spec["scenes"]}
    groups = {}
    for method, seed in {(r["policy"], r["seed"]) for r in all_rows}:
        rows = [r for r in all_rows if r["policy"] == method and r["seed"] == seed]
        groups[method, seed] = {scene_key(row): row for row in rows}
        if len(rows) != len(expected) or set(groups[method, seed]) != expected:
            raise ValueError(f"Missing, spurious or duplicate routes for {method}/{seed}")
    if len(groups) != len(SEEDS) * 2 + len(BASELINES):
        raise ValueError("An arm is missing")
    for r in all_rows:
        if (len(r["route"]) != r["steps"] or r["steps"] > spec["max_node_actions"]
                or (r["covered_cells"] == r["target_cells"]) != r["success"]
                or (r["completion_time"] is not None) != r["success"]):
            raise ValueError(f"Physical replay summaries do not agree: {scene_key(r)} / {r['policy']}")
    summaries = []
    for reference in ("random_weights", *BASELINES):
        for seed_label, sample_seeds in (("all", SEEDS), *((str(s), (s,)) for s in SEEDS)):
            for task in ("all", "uniform", "weighted"):
                matched = [(seed, scene) for seed in sample_seeds for scene in sorted(expected)
                           if task == "all" or scene[2] == task]
                control = [groups[reference, seed if reference == "random_weights" else None][scene]
                           for seed, scene in matched]
                trained = [groups["online_rewards", seed][scene] for seed, scene in matched]
                completed = [(a, b) for a, b in zip(control, trained) if a["success"] and b["success"]]
                summaries.append(dict(reference=reference, seed=seed_label, template=task,
                                      deterministic_reference=(reference in BASELINES),
                                      reference_mean_coverage=mean(r["area_coverage"] for r in control),
                                      trained_mean_coverage=mean(r["area_coverage"] for r in trained),
                                      reference_paired_wall_seconds=mean(a["evaluation_wall_seconds"] for a, _ in completed) if completed else None,
                                      trained_paired_wall_seconds=mean(b["evaluation_wall_seconds"] for _, b in completed) if completed else None,
                                      **paired_summary(control, trained)))
    write_json(OUT / "records.json", all_rows)
    with (OUT / "paired_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    for s in summaries:
        if s["seed"] == s["template"] == "all":
            print(s, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    commands.add_parser("online")
    heuristic = commands.add_parser("baseline")
    heuristic.add_argument("method", choices=BASELINES)
    heuristic.add_argument("--parts", type=int, default=1)
    heuristic.add_argument("--shard", type=int, default=0)
    commands.add_parser("summarize")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(PROJECT), str(args.engine.resolve())]
    if args.command == "baseline":
        if not 0 <= args.shard < args.parts <= 16:
            parser.error("require 0 <= shard < parts <= 16")
        baseline(args.method, args.parts, args.shard)
    else:
        {"prepare": prepare, "online": online, "summarize": summarize}[args.command]()
