"""Paired validation for the onward-coverage feature ablation."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean
import sys

import torch

from train_multimap import (MAX_STEPS, SEEDS, TaskPool, evaluate_pool, hash_file,
                            put_map, read)


SCRIPT_DIR = Path(__file__).resolve().parent
STALL_STEPS = 100


def prepare(out, baseline, engine):
    from beam_maps import _canonical_grid
    from beam_stress_maps import stress_maps
    from valve_rl.storage import write_json
    from valve_rl.tasks import _read_grid

    root = out / "heldout_stress"
    if (root / "suite.json").exists():
        raise ValueError("Independent test suite already exists")
    if hash_file(out / "suite.json") != hash_file(baseline / "suite.json"):
        raise ValueError("Ablation must reuse the baseline map split")
    previous = {_canonical_grid(_read_grid(baseline / row["raster"]).tolist())
                for row in read(baseline / "suite.json")}
    suite = []
    for new in stress_maps():
        signature = _canonical_grid(new["grid"])
        if signature in previous:
            raise ValueError("Duplicate independent test topology")
        previous.add(signature)
        folder = root / "maps" / new["name"]
        raster, areas = folder / "map.json", folder / "areas.json"
        write_json(raster, dict(grid=new["grid"]))
        write_json(areas, new["area_templates"])
        suite.append(put_map(root, new["name"], "test", new["starts"], raster, areas, engine))
    write_json(root / "suite.json", suite)
    write_json(out / "comparison_protocol.json", dict(
        factor="onward_first_clean_area", baseline_feature_mode="full",
        ablation_feature_mode="without_onward", initialization="random", demonstrations=0,
        seeds=list(SEEDS), train_interactions_per_seed=100000, max_episode_steps=MAX_STEPS,
        reference_suite_sha256=hash_file(baseline / "suite.json"),
        reference_evaluation_sha256=hash_file(baseline / "test_results.json"),
        failure_replay_sha256=hash_file(out / "failure_replays.json"),
        stress_suite_sha256=hash_file(root / "suite.json"),
        reference_trials_source="frozen archived v1 evaluation",
        checkpoint_selection="identical development criterion in both arms",
        primary_metric="complete coverage count on independent weighted tasks",
        stall_definition={"minimum_actions_without_new_coverage_at_end": STALL_STEPS}))
    print([(row["map"], row["target_cells"]) for row in suite], flush=True)


def model_for(folder, seed, feature_mode):
    from edge_dqn import EdgeValueNetwork

    slot = folder / f"seed_{seed}"
    ckpt_path = slot / "selected_model.pt"
    finish = read(slot / "complete.json")
    training = read(slot / "training_protocol.json")
    if finish["selected_model_sha256"] != hash_file(ckpt_path):
        raise ValueError(f"Model fingerprint mismatch for seed {seed}")
    if not (training["initialization"] == "random" and training["offline_demonstration_updates"] == 0
            and finish["executed_interactions"] == 100000 and finish["updates"] == 24501
            and training["suite_sha256"] == hash_file(folder / "suite.json")):
        raise ValueError(f"Different training protocol for seed {seed}")
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if (saved.get("feature_mode", "full") != feature_mode
            or training.get("feature_mode", "full") != feature_mode
            or saved["interaction"] != finish["selected_interaction"]):
        raise ValueError(f"Feature mode or checkpoint selection mismatch on seed {seed}")
    model = EdgeValueNetwork(saved["feature_count"])
    model.load_state_dict(saved["weights"], strict=True)
    return model.eval(), saved["interaction"]


def key(row):
    return row["map"], tuple(row["start"]), row["template"]


def cases(pool):
    return {(name, tuple(pool.maps[name]["starts"][index]), template)
            for name, index, template in pool.evaluation_specs()}


def pair(scope, seed, baseline_rows, ablated_rows, expected):
    reference = {key(row): row for row in baseline_rows}
    ablated = {key(row): row for row in ablated_rows}
    if (set(reference) != expected or set(ablated) != expected
            or len(baseline_rows) != len(expected) or len(ablated_rows) != len(expected)):
        raise ValueError(f"Task conditions differ in {scope} seed {seed}")
    if any(reference[scene]["target_cells"] != ablated[scene]["target_cells"] for scene in expected):
        raise ValueError(f"Target grid sizes differ in {scope} seed {seed}")
    return [dict(scope=scope, seed=seed, map=scene[0], start=list(scene[1]), template=scene[2],
                 full=reference[scene], without_onward=ablated[scene]) for scene in sorted(expected)]


def evaluate_seed(out, baseline, seed):
    from valve_rl.storage import write_json

    protocol = read(out / "comparison_protocol.json")
    stress = out / "heldout_stress"
    if not (hash_file(baseline / "suite.json") == hash_file(out / "suite.json") ==
            protocol["reference_suite_sha256"]
            and hash_file(baseline / "test_results.json") == protocol["reference_evaluation_sha256"]
            and hash_file(out / "failure_replays.json") == protocol["failure_replay_sha256"]
            and hash_file(stress / "suite.json") == protocol["stress_suite_sha256"]):
        raise ValueError("Recorded test or training split changed")
    older = read(baseline / f"seed_{seed}/training_protocol.json")
    newer = read(out / f"seed_{seed}/training_protocol.json")
    if newer.pop("feature_mode") != "without_onward" or older != newer:
        raise ValueError(f"Training settings differ beyond the intended feature ablation for seed {seed}")
    frozen, base_interaction = model_for(baseline, seed, "full")
    ablated, ablation_interaction = model_for(out, seed, "without_onward")
    previous = [row for row in read(baseline / "test_results.json")
                if row["seed"] == seed and row["policy"] == "reward_dqn"]
    if any(row["trained_interactions"] != base_interaction for row in previous):
        raise ValueError("The historical route does not correspond to the frozen checkpoint")
    failures = {(row["map"], row["task"]): row["last_new_action"]
                for row in read(out / "failure_replays.json")["trials"] if row["seed"] == seed}
    for row in previous:
        row["last_new_action"] = row["steps"] if row["success"] else failures[row["map"], row["task_id"]]
    regression = TaskPool(out, "test", feature_mode="without_onward")
    ablated_regression = evaluate_pool(regression, ablated, seed, routes=True)
    new_full = TaskPool(stress, "test", feature_mode="full")
    new_ablated = TaskPool(stress, "test", feature_mode="without_onward")
    new_full_rows = evaluate_pool(new_full, frozen, seed, routes=True)
    new_ablated_rows = evaluate_pool(new_ablated, ablated, seed, routes=True)
    rows = pair("regression", seed, previous, ablated_regression, cases(regression))
    rows += pair("independent", seed, new_full_rows, new_ablated_rows, cases(new_full))
    write_json(out / f"paired_seed_{seed}.json",
               dict(seed=seed, full_interaction=base_interaction,
                    ablation_interaction=ablation_interaction, records=rows))
    for scope in ("regression", "independent"):
        sample = [row for row in rows if row["scope"] == scope]
        print(seed, scope, len(sample), sum(row["full"]["success"] for row in sample),
              sum(row["without_onward"]["success"] for row in sample), flush=True)


def summarize(out):
    groups = defaultdict(list)
    records = []
    for seed in SEEDS:
        payload = read(out / f"paired_seed_{seed}.json")
        if seed != payload["seed"]:
            raise ValueError("Evaluation seed was mislabeled")
        records.extend(payload["records"])
    for pair_row in records:
        scope = pair_row["scope"]
        name = pair_row["map"]
        template = pair_row["template"]
        for label, kind in ((name, template), (name, "all"), ("all", template), ("all", "all")):
            groups[scope, label, kind].append(pair_row)
    summaries = []
    for (scope, name, template), rows in sorted(groups.items()):
        full = [row["full"] for row in rows]
        ablated = [row["without_onward"] for row in rows]
        both = [(a, b) for a, b in zip(full, ablated) if a["success"] and b["success"]]
        result = dict(scope=scope, map=name, task=template, trials=len(rows),
                      full_success=sum(row["success"] for row in full),
                      ablated_success=sum(row["success"] for row in ablated),
                      gained_success=sum(not a["success"] and b["success"] for a, b in zip(full, ablated)),
                      lost_success=sum(a["success"] and not b["success"] for a, b in zip(full, ablated)),
                      full_coverage_pct=100*mean(row["area_coverage"] for row in full),
                      ablated_coverage_pct=100*mean(row["area_coverage"] for row in ablated),
                      full_avg_missed_cells=mean(row["target_cells"]-row["covered_cells"] for row in full),
                      ablated_avg_missed_cells=mean(row["target_cells"]-row["covered_cells"] for row in ablated),
                      full_stalls=sum(not row["success"] and row["steps"]-row["last_new_action"] >= STALL_STEPS
                                      for row in full),
                      ablated_stalls=sum(not row["success"] and row["steps"]-row["last_new_action"] >= STALL_STEPS
                                         for row in ablated),
                      paired_completed=len(both),
                      full_paired_time=mean(a["completion_time"] for a, _ in both) if both else None,
                      ablated_paired_time=mean(b["completion_time"] for _, b in both) if both else None)
        summaries.append(result)
        if name == "all":
            print(result, flush=True)
    with (out / "paired_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=SCRIPT_DIR / "stability_v2")
    parser.add_argument("--baseline", type=Path, default=SCRIPT_DIR / "results_v1")
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("prepare")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--seed", choices=SEEDS, type=int, required=True)
    commands.add_parser("summarize")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.engine.resolve()))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.mode == "prepare":
        prepare(args.out, args.baseline, args.engine)
    elif args.mode == "evaluate":
        evaluate_seed(args.out, args.baseline, args.seed)
    else:
        summarize(args.out)


if __name__ == "__main__":
    main()
