"""Replay or fit the published policy with the larger raster observation size."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

POOL_KEYS = {"spatial_pool.height_weights", "spatial_pool.width_weights"}
TEMPLATES = ("uniform", "weighted")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class GreedyActor:
    def __init__(self, network, device):
        self.online = network.to(device)
        self.device = device

    @torch.inference_mode()
    def act(self, observation, mask, epsilon):
        if epsilon != 0:
            raise ValueError("This evaluation only supports greedy replay.")
        state = torch.as_tensor(observation, device=self.device).unsqueeze(0)
        legal = torch.as_tensor(mask, device=self.device)
        return int(self.online(state)[0].masked_fill(~legal, -torch.inf).argmax().item())


def make_actor(network_type, config, device):
    network = network_type(
        config.observation_shape, config.num_actions, config.hidden,
        config.dueling, config.pool_shape, config.budget_encoding, config.budget_scale,
    )
    return GreedyActor(network, device)


def transplant(actor, source):
    target = actor.online.state_dict()
    parameter_names = dict(actor.online.named_parameters()).keys()
    if target.keys() != source.keys() or set(target) - parameter_names != POOL_KEYS:
        raise ValueError("The checkpoint must differ only in the two shape-dependent pooling buffers.")
    for key in parameter_names:
        if target[key].shape != source[key].shape or target[key].dtype != source[key].dtype:
            raise ValueError(f"Incompatible learned tensor {key}.")
        target[key] = source[key]
    actor.online.load_state_dict(target, strict=True)
    actor.online.eval()
    loaded = actor.online.state_dict()
    if any(not torch.equal(loaded[key].cpu(), source[key].cpu()) for key in parameter_names):
        raise RuntimeError("A copied tensor differs from the checkpoint.")
    return {
        "copied_learned_keys": sorted(parameter_names),
        "copied_parameter_count": sum(source[key].numel() for key in parameter_names),
        "regenerated_buffers": {
            key: {"source_shape": list(source[key].shape), "target_shape": list(loaded[key].shape)}
            for key in sorted(POOL_KEYS)
        },
    }


def collect_demonstrations(config, tasks, ids, teacher, make_env):
    routes = {}
    observations, masks, labels = [], [], []
    seen = {}
    for task_id in ids:
        expected = teacher["routes"][task_id]
        route = expected["route"]
        routes[task_id] = route
        env = make_env(config, tasks[task_id])
        observation = env.reset()
        for edge in route:
            mask = env.action_mask()
            action = env.action_for_edge(edge)
            if env.done or not mask[action]:
                raise ValueError(f"Illegal demonstration in {task_id} at action {env.steps + 1}.")
            key = sha256(observation.tobytes() + mask.tobytes()).digest()
            if seen.setdefault(key, action) != action:
                raise ValueError("Demonstration prescribes different actions for the same observation.")
            observations.append(observation)
            masks.append(mask)
            labels.append(action)
            observation, _, _, _, _ = env.step(action)
        row = env.summary()
        if not row["success"] or row["route"] != route or abs(row["elapsed"] - expected["elapsed"]) > 1e-7:
            raise ValueError(f"Teacher route or work time does not match independent replay for {task_id}.")
    return routes, tuple(np.asarray(values) for values in (observations, masks, labels))


def label_accuracy(actor, states, masks, labels):
    correct = 0
    with torch.inference_mode():
        for batch in range(0, len(labels), 64):
            index = slice(batch, batch + 64)
            guesses = actor.online(states[index]).masked_fill(~masks[index], -torch.inf).argmax(1)
            correct += int((guesses == labels[index]).sum().item())
    return correct / len(labels)


def fit_demonstrations(actor, arrays, routes, max_updates, evaluate):
    states, masks, labels = (torch.as_tensor(value, device=actor.device) for value in arrays)
    optimizer = torch.optim.Adam(actor.online.parameters(), lr=0.0003)
    rng = np.random.default_rng(2301)
    history = []
    best = None
    start_time = perf_counter()
    for update in range(1, max_updates + 1):
        actor.online.train()
        indices = torch.as_tensor(rng.integers(len(labels), size=64), device=actor.device)
        logits = actor.online(states[indices]).masked_fill(~masks[indices], -torch.inf)
        loss = F.cross_entropy(logits, labels[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.online.parameters(), 10.0)
        optimizer.step()
        if update % 100 and update != max_updates:
            continue
        actor.online.eval()
        accuracy = label_accuracy(actor, states, masks, labels)
        rows = evaluate(actor)
        matches = sum(row["success"] and row["route"] == routes[task_id] for task_id, row in rows.items())
        completed = sum(row["success"] for row in rows.values())
        rank = (matches, completed, sum(row["coverage"] for row in rows.values()), accuracy)
        record = {
            "offline_updates": update,
            "demonstration_action_accuracy": accuracy,
            "exact_routes_count": matches,
            "completed_tasks": completed,
            "task_coverages": {key: row["coverage"] for key, row in rows.items()},
            "covered_cells": {key: len(row["covered"]) for key, row in rows.items()},
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if best is None or rank > best[0]:
            best = (rank, record, rows, {key: value.detach().cpu().clone() for key, value in actor.online.state_dict().items()})
        if matches == len(routes):
            break
    return best, history, perf_counter() - start_time


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Existing cleaning-arm experiment project.")
    parser.add_argument("--benchmark", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--checkpoint", type=Path, help="Defaults to the original 71-step area-weighted policy.")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--teacher", type=Path, help="Run optional offline fitting using a new-map route report.")
    parser.add_argument("--max-updates", type=int, default=500)
    parser.add_argument("--output-suffix", default="", help="Append an alphanumeric label to the fit outputs.")
    args = parser.parse_args()
    if not 1 <= args.max_updates <= 2000:
        parser.error("--max-updates must be in [1, 2000].")
    if args.output_suffix and not args.output_suffix.isalnum():
        parser.error("--output-suffix must be alphanumeric.")
    suffix = f"_{args.output_suffix}" if args.output_suffix else ""

    sys.path.insert(0, str(args.root.resolve()))
    from valve_rl.agent import AgentConfig
    from valve_rl.config import load_config
    from valve_rl.networks import CNNQNetwork
    from valve_rl.runner import evaluate_agent, make_env, make_tasks
    from valve_rl.storage import checkpoint, read_checkpoint, write_json

    benchmark = args.benchmark.resolve()
    old_area = benchmark.parent / "面积栅格加权复算"
    checkpoint_path = (args.checkpoint or old_area / "fit_optimized_100" / "optimized_model.pt").resolve()
    source_hash = digest(checkpoint_path)
    fit_record = checkpoint_path.with_name("policy_fit.json")
    if fit_record.is_file() and read_json(fit_record)["model_sha256"] != source_hash:
        raise ValueError("Source checkpoint checksum differs from the archived training record.")
    source = read_checkpoint(checkpoint_path)
    source_config = AgentConfig(**source["agent_config"])
    torch.set_num_threads(source_config.cpu_threads)
    torch.use_deterministic_algorithms(source_config.deterministic)
    if args.device == "cuda":
        # Set before any CUDA work for the deterministic matrix products.
        import os
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)

    config = load_config(args.root / "configs" / "arm2.yaml")
    if args.checkpoint is None:
        control_config = {**config, "area_path": old_area / "area_templates.json"}
        control_tasks = make_tasks(control_config)
        original = make_actor(CNNQNetwork, source_config, device)
        original.online.load_state_dict(source["online_state_dict"], strict=True)
        original.online.eval()
        control_ids = ("uniform_r0_c49", "weighted_r0_c49")
        control_rows = evaluate_agent(original, control_config, control_tasks, control_ids, "full")
        recorded = read_json(fit_record)["final"]
        if any(not row["success"] or row["route"] != recorded[row["task_id"]]["route"] for row in control_rows):
            raise ValueError("Source model did not reproduce the original two 71-step controls.")
        control = {row["task_id"]: {"steps": row["steps"], "elapsed": row["elapsed"]}
                   for row in control_rows}
    else:
        control = None
    map_path = benchmark / "map.json"
    area_path = benchmark / "area_templates.json"
    primary = tuple(read_json(benchmark / "map_metadata.json")["primary_start"])
    config["map_path"] = map_path
    config["area_path"] = area_path
    config["task_starts"] = [primary]
    tasks = make_tasks(config)
    ids = tuple(f"{name}_r{primary[0]}_c{primary[1]}" for name in TEMPLATES)
    env = make_env(config, tasks[ids[0]])
    if env.num_actions != source_config.num_actions or env.max_steps != source_config.budget_scale:
        raise ValueError("Expected the checkpoint's original action count and decision budget.")
    if env.observation_shape[0] != source_config.observation_shape[0]:
        raise ValueError("Observation channels differ from the checkpoint.")
    actor_config = replace(source_config, observation_shape=env.observation_shape)
    actor = make_actor(CNNQNetwork, actor_config, device)
    migration = transplant(actor, source["online_state_dict"])

    def evaluate(candidate):
        rows = evaluate_agent(candidate, config, tasks, ids, "full")
        for row in rows:
            row["covered_cells"] = len(row["covered"])
            row["target_cells"] = len(tasks[row["task_id"]].graph.surfaces)
            row["cell_coverage"] = row["covered_cells"] / row["target_cells"]
        return {row["task_id"]: row for row in rows}

    protocol = {
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": source_hash,
        "source_map_control_replay": control,
        "source_observation_shape": source_config.observation_shape,
        "target_observation_shape": actor_config.observation_shape,
        "transfer": migration,
        "map_sha256": digest(map_path),
        "area_templates_sha256": digest(area_path),
        "new_map_observation_area_scale": tasks[ids[0]].metadata["observation_area_scale"],
        "primary_start": primary,
        "task_ids": ids,
        "execution": config["execution"],
        "action_mode": config["action_mode"],
        "max_steps": env.max_steps,
        "epsilon": 0.0,
        "device": str(device),
        "additional_online_training_interactions": 0,
    }
    if args.teacher is None:
        results = evaluate(actor)
        write_json(benchmark / "transfer_zero_shot.json", {
            **protocol, "protocol": "zero_shot_greedy_replay", "offline_updates": 0, "tasks": results,
        })
        print(json.dumps({
            key: {name: row[name] for name in ("success", "coverage", "covered_cells", "steps", "end_reason")}
            for key, row in results.items()
        }), flush=True)
        return

    teacher = read_json(args.teacher)
    routes, arrays = collect_demonstrations(config, tasks, ids, teacher, make_env)
    best, history, training_seconds = fit_demonstrations(actor, arrays, routes, args.max_updates, evaluate)
    _, selected, selected_results, model_state = best
    model_path = benchmark / f"transfer_adapted_model{suffix}.pt"
    model = {
        "online_state_dict": model_state,
        "agent_config": asdict(actor_config),
        "source_model_sha256": source_hash,
        "teacher_sha256": digest(args.teacher),
        "offline_updates": selected["offline_updates"],
    }
    checkpoint(model_path, model)
    saved = read_checkpoint(model_path)
    reloaded = make_actor(CNNQNetwork, AgentConfig(**saved["agent_config"]), device)
    reloaded.online.load_state_dict(saved["online_state_dict"], strict=True)
    reloaded.online.eval()
    checked = evaluate(reloaded)
    if any(
        any(checked[task_id][metric] != selected_results[task_id][metric]
            for metric in ("route", "covered", "success", "steps", "elapsed"))
        for task_id in ids
    ):
        raise RuntimeError("Independent replay of the saved adapted model differs.")
    write_json(benchmark / f"transfer_demonstration_fit{suffix}.json", {
        **protocol,
        "protocol": "offline_demonstration_adaptation_on_test_map",
        "teacher_path": str(args.teacher.resolve()),
        "teacher_sha256": model["teacher_sha256"],
        "demonstration_rows": len(arrays[2]),
        "optimizer": {"name": "Adam", "learning_rate": 0.0003, "batch_size": 64, "sampling_seed": 2301},
        "training_wall_seconds_including_interim_evaluations": training_seconds,
        "max_requested_updates": args.max_updates,
        "executed_updates": history[-1]["offline_updates"],
        "selected": selected,
        "history": history,
        "exact_teacher_reproduction": selected["exact_routes_count"] == len(ids),
        "saved_model": model_path.name,
        "saved_model_sha256": digest(model_path),
        "saved_model_replay_verified": True,
        "tasks": checked,
    })


if __name__ == "__main__":
    main()
