"""From-scratch multi-map node decisions. Prepare maps, train and evaluate separately."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
from statistics import mean
import sys
from time import perf_counter

import numpy as np
import torch


ROOT_DIR = Path(__file__).resolve().parent
SEEDS = (101, 202, 303)
MAX_STEPS = 600
FEATURE_MODES = ("full", "without_onward", "remaining_fraction", "smooth_distance")
REWARDS = dict(time_weight=.006, node_time_weight=.008, first_clean_weight=.18,
               repeat_clean_weight=.015, milestone_bonuses=(.6, .9, 1.2, 1.5),
               completion_bonus=8., failure_penalty=5., frontier_weight=0.)
EXECUTION = dict(speed=1., clean_rate=1., turn_time=3., overlap_fraction=.5,
                 repeat_clean=True, continuous_service=True, lateral_clean_radius=2)
TEMPLATES = ("uniform", "weighted", "reweighted", "striped")
ARCHIVED = {
    "expanded_799": "规则顶部梁网验证",
    "expanded_815": "顶部梁网环境_局部加密",
    "expanded_891": "顶部梁网环境_上下分区",
    "irregular_966": "大规模阀厅验证",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def put_map(out, name, split, starts, map_file, areas_file, engine):
    from valve_rl.tasks import _read_grid
    from valve_rl.topology import compress_grid

    grid = _read_grid(map_file)
    native = set(compress_grid(grid).nodes.values())
    if any(tuple(start) not in native for start in starts):
        raise ValueError(f"{name} has a start outside the natural topology: {starts}")
    return dict(map=name, split=split, shape=list(grid.shape),
                target_cells=int(np.count_nonzero(grid == 0)), natural_nodes=len(native),
                starts=[list(start) for start in starts], raster=str(map_file.relative_to(out)),
                areas=str(areas_file.relative_to(out)), raster_hash=hash_file(map_file),
                areas_hash=hash_file(areas_file))


def independent_archive_starts(map_file, supplied):
    from valve_rl.tasks import _read_grid
    from valve_rl.topology import compress_grid

    graph = compress_grid(_read_grid(map_file))
    native = set(graph.nodes.values())
    points = [tuple(start) for start in supplied if tuple(start) in native]
    while len(points) < 3:
        remaining = native - set(points)
        # Add a well-separated natural node without cutting any beam.
        chosen = max(sorted(remaining), key=lambda point: min(
            abs(point[0]-start[0]) + abs(point[1]-start[1]) for start in points))
        points.append(chosen)
    return points


def prepare(engine, out):
    from beam_maps import generated_maps
    from valve_rl.storage import write_json

    if (out / "suite.json").exists():
        raise ValueError("A prepared suite already exists. Use a new run folder to prepare again.")
    evidence = ROOT_DIR.parent
    data = out / "maps"
    suite = []
    for record in generated_maps():
        name = record["name"]
        folder = data / name
        raster, areas = folder / "map.json", folder / "areas.json"
        write_json(raster, dict(grid=record["grid"]))
        write_json(areas, record["area_templates"])
        suite.append(put_map(out, name, record["split"], record["starts"], raster, areas, engine))
    for name, label in ARCHIVED.items():
        source = evidence / label
        folder = data / name
        folder.mkdir(parents=True, exist_ok=True)
        raster, areas = folder / "map.json", folder / "areas.json"
        shutil.copyfile(source / "map.json", raster)
        shutil.copyfile(source / "area_templates.json", areas)
        metadata = read(source / "map_metadata.json")
        if "map_sha256" in metadata and metadata["map_sha256"] != hash_file(raster):
            raise ValueError(f"Archived topology changed: {label}")
        anchors = independent_archive_starts(raster, [metadata["primary_start"], *metadata["secondary_starts"]])
        suite.append(put_map(out, name, "test", anchors, raster, areas, engine))
    folder = data / "prototype_354"
    folder.mkdir(parents=True, exist_ok=True)
    raster, areas = folder / "map.yaml", folder / "areas.json"
    shutil.copyfile(engine / "maps/valve_hall.yaml", raster)
    shutil.copyfile(evidence / "面积栅格加权复算/area_templates.json", areas)
    anchors = independent_archive_starts(raster, [(0, 49), (6, 4), (9, 24), (15, 49), (18, 4)])
    suite.append(put_map(out, "prototype_354", "test", anchors, raster, areas, engine))
    write_json(out / "suite.json", suite)
    print("prepared", dict(Counter(m["split"] for m in suite)), flush=True)


class TaskPool:
    """Load only the requested split. Each map is built once and reused."""

    def __init__(self, out, split, *, feature_mode="full"):
        if feature_mode not in FEATURE_MODES:
            raise ValueError(f"Unknown candidate feature mode: {feature_mode}")
        self.out = out
        self.feature_mode = feature_mode
        self.maps = {m["map"]: m for m in read(out / "suite.json") if m["split"] == split}
        self.tasks = {}
        self.envs = {}

    def get(self, name, start_index, template):
        from beam_features import BeamFeatures
        from valve_rl.environment import CoverageEnv
        from valve_rl.physics import ExecutionConfig
        from valve_rl.tasks import build_tasks

        entry = self.maps[name]
        if name not in self.tasks:
            raster, areas = (self.out / entry[key] for key in ("raster", "areas"))
            if hash_file(raster) != entry["raster_hash"] or hash_file(areas) != entry["areas_hash"]:
                raise ValueError(f"Prepared dataset changed: {name}")
            self.tasks[name] = build_tasks(raster, starts=entry["starts"], area_path=areas)
        row, col = entry["starts"][start_index]
        task_id = f"{template}_r{row}_c{col}"
        key = (name, start_index, template)
        if key not in self.envs:
            env = CoverageEnv(self.tasks[name][task_id], ExecutionConfig(**EXECUTION),
                              max_steps=MAX_STEPS, reward_config=REWARDS)
            features = BeamFeatures(env, onward_enabled=self.feature_mode == "full",
                                    remaining_fraction_enabled=self.feature_mode == "remaining_fraction",
                                    smooth_distance=self.feature_mode == "smooth_distance")
            self.envs[key] = env, features
        env, features = self.envs[key]
        env.reset()
        features.reset()
        return env, features

    def evaluation_specs(self, *, development=False):
        for name, entry in self.maps.items():
            if development:
                yield name, 0, "uniform"
                yield name, len(entry["starts"]) - 1, "weighted"
                continue
            for index in range(len(entry["starts"])):
                for template in ("uniform", "weighted"):
                    yield name, index, template


def rollout(pool, spec, policy, rng, *, routes=False):
    from edge_dqn import choose

    name, index, template = spec
    env, features = pool.get(*spec)
    last_new_action = 0
    while not env.done:
        if policy is None:
            action = int(rng.choice(np.flatnonzero(env.action_mask())))
        else:
            action = choose(policy, features.observation(), 0., rng=rng)
        _, _, _, _, info = env.step(action)
        if info["newly_covered"]:
            last_new_action = env.steps
        if policy is not None:
            features.advance(info)
    summary = env.summary()
    targets = pool.maps[name]["target_cells"]
    row = dict(map=name, task_id=env.task.task_id, template=template, start=env.task.metadata["start_rc"],
               success=summary["success"], area_coverage=summary["coverage"],
               covered_cells=len(summary["covered"]), target_cells=targets, steps=summary["steps"],
               attempt_time=summary["elapsed"], completion_time=summary["elapsed"] if summary["success"] else None,
               repeated_area=summary["repeated_area"])
    if routes:
        row.update(route=summary["route"], covered=summary["covered"],
                   distance=summary["distance"], node_time=summary["node_time"],
                   last_new_action=last_new_action)
    return row


def evaluate_pool(pool, model, seed, *, development=False, routes=False):
    return [rollout(pool, spec, model, np.random.default_rng(seed * 10007 + index), routes=routes)
            for index, spec in enumerate(pool.evaluation_specs(development=development))]


def metrics(rows):
    completed = [r["completion_time"] for r in rows if r["success"]]
    return dict(trials=len(rows), successes=len(completed),
                mean_area_coverage=mean(r["area_coverage"] for r in rows),
                mean_cell_coverage=mean(r["covered_cells"] / r["target_cells"] for r in rows),
                mean_completion_time=mean(completed) if completed else None)


def training_score(rows):
    stats = metrics(rows)
    all_done = stats["successes"] == stats["trials"]
    return (stats["successes"], stats["mean_area_coverage"],
            -stats["mean_completion_time"] if all_done else 0.)


def train(out, seed, steps, every, feature_mode="full"):
    from beam_features import FEATURE_COUNT
    from edge_dqn import EdgeDQN, shaped_reward
    from valve_rl.storage import append_jsonl, checkpoint, write_json

    folder = out / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "progress.json").exists():
        raise ValueError(f"{folder} already contains a run")
    learner = EdgeDQN(FEATURE_COUNT, seed)
    train_set = TaskPool(out, "train", feature_mode=feature_mode)
    development = TaskPool(out, "development", feature_mode=feature_mode)
    rng = np.random.default_rng(seed + 1000)
    maps = list(train_set.maps)
    smaller = [name for name in maps if train_set.maps[name]["target_cells"] <= 220]
    if not maps or not smaller or not development.maps:
        raise ValueError("The suite must provide small training maps and development maps")
    training_protocol = dict(seed=seed, max_interactions=steps, validation_interval=every,
                             feature_mode=feature_mode,
                             initialization="random", offline_demonstration_updates=0,
                             trained_maps=maps, development_maps=list(development.maps), max_episode_steps=MAX_STEPS,
                             execution=EXECUTION, rewards=REWARDS, suite_sha256=hash_file(out / "suite.json"),
                             size_curriculum_steps=min(12000, steps // 5),
                             optimizer="Adam", learning_rate=.0003, gamma=.98)
    write_json(folder / "training_protocol.json", training_protocol)
    begin = perf_counter()
    best_score = (-1, -1., 0.)
    best_interaction = None
    deck = []
    train_map_counts = Counter()
    interaction_counts = Counter()
    last_episode_end = 0
    episodes = successes = 0
    losses = []
    for step in range(1, steps + 1):
        if step == last_episode_end + 1:
            allowed_maps = smaller if step <= training_protocol["size_curriculum_steps"] else maps
            if not deck or (step > training_protocol["size_curriculum_steps"]
                            and last_episode_end <= training_protocol["size_curriculum_steps"]):
                deck = list(rng.permutation(allowed_maps))
            name = deck.pop()
            template = str(rng.choice(TEMPLATES))
            start_index = int(rng.integers(len(train_set.maps[name]["starts"])))
            env, features = train_set.get(name, start_index, template)
            observation, potential = features.observation(), features.potential()
            raw_return = shaped_return = 0.
            train_map_counts[name] += 1
        epsilon = .85 - .80 * min(1., step / (.65 * steps))
        action = learner.choose(observation, epsilon)
        _, reward, _, _, info = env.step(action)
        features.advance(info)
        following, new_potential = features.observation(), features.potential()
        shaped = shaped_reward(reward, potential, new_potential)
        learner.observe(observation, action, shaped, following, env.done)
        loss = learner.learn()
        if loss is not None:
            losses.append(loss)
        observation, potential = following, new_potential
        raw_return += reward
        shaped_return += shaped
        interaction_counts[name] += 1
        if env.done:
            last_episode_end = step
            episodes += 1
            successes += int(info["success"])
            append_jsonl(folder / "episodes.jsonl", dict(interactions=step, map=name,
                task_id=env.task.task_id, steps=env.steps, success=info["success"], area_coverage=info["coverage"],
                elapsed=info["elapsed"], raw_return=raw_return, shaped_return=shaped_return, epsilon=epsilon))
        if step % 5000 == 0 or step == steps:
            entry = dict(seed=seed, interactions=step, updates=learner.updates, finished_episodes=episodes,
                         successful_episodes=successes, epsilon=epsilon,
                         td_loss=mean(losses) if losses else None, wall_seconds=perf_counter()-begin)
            write_json(folder / "progress.json", entry)
            append_jsonl(folder / "training_progress.jsonl", entry)
            print(entry, flush=True)
            losses.clear()
        if step % every == 0 or step == steps:
            tails = evaluate_pool(development, learner.online, 113, development=True)
            stats, score = metrics(tails), training_score(tails)
            append_jsonl(folder / "development.jsonl", dict(interactions=step, **stats, tasks=tails))
            payload = dict(seed=seed, interaction=step, updates=learner.updates,
                           feature_mode=feature_mode,
                           feature_count=FEATURE_COUNT, dev=stats, weights=learner.online.state_dict())
            if score > best_score:
                best_interaction = step
                best_score = score
                checkpoint(folder / "selected_model.pt", payload)
            if step == steps:
                checkpoint(folder / "final_model.pt", payload)
            print(f"development {seed} {step}: {stats}", flush=True)
    expected = max(0, (steps - 2000) // 4 + 1) if steps >= 2000 else 0
    if learner.interactions != steps or learner.updates != expected:
        raise RuntimeError("Training interaction/update accounting differs from plan")
    write_json(folder / "complete.json", dict(seed=seed, executed_interactions=steps, episodes=episodes,
        feature_mode=feature_mode,
        successful_episodes=successes, updates=learner.updates, selected_interaction=best_interaction,
        map_episode_starts=train_map_counts, map_interactions=interaction_counts,
        selected_model_sha256=hash_file(folder / "selected_model.pt"), wall_seconds=perf_counter()-begin))


def evaluate(out, seeds):
    from edge_dqn import EdgeValueNetwork
    from valve_rl.storage import write_json

    completed = {}
    for seed in seeds:
        folder = out / f"seed_{seed}"
        record = read(folder / "complete.json")
        if hash_file(folder / "selected_model.pt") != record["selected_model_sha256"]:
            raise ValueError(f"Selected reward-trained model changed for seed {seed}")
        completed[seed] = record
    pools = {}
    records = []
    for seed, record in completed.items():
        saved = torch.load(out / f"seed_{seed}/selected_model.pt", map_location="cpu", weights_only=True)
        feature_mode = saved.get("feature_mode", "full")
        if feature_mode != record.get("feature_mode", "full"):
            raise ValueError(f"Feature configuration differs from the trained model for seed {seed}")
        if feature_mode not in pools:
            pools[feature_mode] = TaskPool(out, "test", feature_mode=feature_mode)
        pool = pools[feature_mode]
        model = EdgeValueNetwork(saved["feature_count"])
        model.load_state_dict(saved["weights"], strict=True)
        trained = evaluate_pool(pool, model.eval(), seed, routes=True)
        random = evaluate_pool(pool, None, seed, routes=False)
        records.extend(dict(policy="reward_dqn", seed=seed, trained_interactions=saved["interaction"], **row)
                       for row in trained)
        records.extend(dict(policy="random_legal", seed=seed, trained_interactions=0, **row) for row in random)
        print("held-out", seed, "reward_dqn", metrics(trained), "random_legal", metrics(random), flush=True)
    write_json(out / "test_results.json", records)
    summary = []
    for name, manifest in next(iter(pools.values())).maps.items():
        for policy in ("reward_dqn", "random_legal"):
            rows = [row for row in records if row["map"] == name and row["policy"] == policy]
            summary.append(dict(map=name, policy=policy, target_cells=manifest["target_cells"],
                                start_count=len(manifest["starts"]), **metrics(rows)))
    for policy in ("reward_dqn", "random_legal"):
        rows = [row for row in records if row["policy"] == policy]
        summary.append(dict(map="all", policy=policy, target_cells="", start_count="", **metrics(rows)))
    with (out / "test_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "results_v1")
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("prepare")
    learning = commands.add_parser("train")
    learning.add_argument("--seed", required=True, type=int)
    learning.add_argument("--steps", type=int, default=100000)
    learning.add_argument("--validate-every", type=int, default=20000)
    learning.add_argument("--feature-mode", choices=FEATURE_MODES, default="full")
    testing = commands.add_parser("evaluate")
    testing.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.engine.resolve()))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.mode == "prepare":
        prepare(args.engine.resolve(), args.out)
    elif args.mode == "train":
        if args.steps <= 0 or args.validate_every <= 0:
            parser.error("steps and validate-every must be positive")
        train(args.out, args.seed, args.steps, args.validate_every, args.feature_mode)
    else:
        evaluate(args.out, args.seeds)


if __name__ == "__main__":
    main()
