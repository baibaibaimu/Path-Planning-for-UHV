"""Compare network inference with direct cached-edge playback on one fixed graph."""

import argparse
from pathlib import Path
from statistics import mean, median
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parents[2]
TASK_IDS = ("uniform_r0_c49", "weighted_r0_c49")
REPETITIONS = 12


def timed_replay(env, choose_action):
    observation = env.reset()
    started = perf_counter()
    while not env.done:
        action = choose_action(observation)
        observation, _, _, _, _ = env.step(action)
    seconds = perf_counter() - started
    return seconds, env.summary()


def run():
    import torch

    from evaluate_transfer import digest, make_actor, read_json
    from valve_rl.agent import AgentConfig
    from valve_rl.config import load_config
    from valve_rl.networks import CNNQNetwork
    from valve_rl.runner import evaluate_agent, make_env, make_tasks
    from valve_rl.storage import write_json
    from valve_rl.trajectory_refinement import execute_route

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    root = EVIDENCE / "面积栅格加权复算"
    fit = root / "fit_optimized_100"
    model_file = fit / "optimized_model.pt"
    routes_file = root / "raster_routes.json"
    areas_file = root / "area_templates.json"
    hashes = {str(path.name): digest(path) for path in (model_file, routes_file, areas_file)}
    fitted = read_json(fit / "policy_fit.json")
    if (fitted["model_sha256"] != hashes[model_file.name]
            or fitted["teacher_sha256"] != hashes[routes_file.name]
            or fitted["area_templates_sha256"] != hashes[areas_file.name]):
        raise ValueError("The archived model and its teacher and area data must match")
    archive = read_json(routes_file)
    config = load_config(ENGINE / "configs/arm2.yaml")
    config["area_path"] = areas_file
    tasks = make_tasks(config)
    saved = torch.load(model_file, map_location="cpu", weights_only=True)
    actor = make_actor(CNNQNetwork, AgentConfig(**saved["agent_config"]), torch.device("cpu"))
    actor.online.load_state_dict(saved["online_state_dict"], strict=True)
    actor.online.eval()
    greedy_reference = {r["task_id"]: r for r in evaluate_agent(actor, config, tasks, TASK_IDS, "full")}
    results = []
    for task_id in TASK_IDS:
        route = archive["routes"][task_id]["route"]
        reference = execute_route(config, tasks[task_id], route)
        fields = ("success", "steps", "route", "covered", "elapsed")
        if not reference["success"] or any(reference[key] != greedy_reference[task_id][key] for key in fields):
            raise ValueError(f"Archived cached/net routes do not match exactly on {task_id}")
        if reference["steps"] != 71 or len(reference["covered"]) != 354:
            raise ValueError(f"Unexpected archived task size or route length on {task_id}")
        envs = {label: make_env(config, tasks[task_id]) for label in ("network", "cached_route")}
        values = {label: [] for label in envs}
        for repetition in range(REPETITIONS + 2):
            order = tuple(envs) if repetition % 2 == 0 else tuple(reversed(envs))
            for label in order:
                env = envs[label]
                if label == "network":
                    choose_action = lambda obs: actor.act(obs, env.action_mask(), epsilon=0.)
                else:
                    edges = iter(route)
                    choose_action = lambda obs: env.action_for_edge(next(edges))
                duration, outcome = timed_replay(env, choose_action)
                if not all(outcome[key] == reference[key] for key in fields):
                    raise ValueError(f"Timed trace disagrees with reference on {task_id}/{label}")
                if repetition >= 2:
                    values[label].append(duration)
        row = dict(task_id=task_id, steps=reference["steps"], covered_cells=len(reference["covered"]),
                   simulated_job_seconds=reference["elapsed"], routes_equal=True, route=route,
                   **{label: dict(seconds=durations, mean_seconds=mean(durations),
                                  median_seconds=median(durations), min_seconds=min(durations),
                                  max_seconds=max(durations)) for label, durations in values.items()})
        results.append(row)
        print(task_id, reference["steps"], reference["elapsed"],
              {label: [row[label]["median_seconds"], row[label]["mean_seconds"]] for label in values}, flush=True)
    write_json(HERE / "fixed_route_latency.json", dict(
        repetitions_per_method_and_task=REPETITIONS, warmup_runs_per_method_and_task=2,
        device="CPU", pytorch_version=str(torch.__version__), torch_threads=1, torch_interop_threads=1,
        timed_scope="After environment reset, replay through env.step and select each action by network or cached ID; includes the complete simulator loop",
        excluded_scope="map construction, model and cached route loading, initial observation/reset, summary assembly, result validation, prior route search",
        historical_directed_route_stage_seconds=archive["search_wall_seconds"],
        artifact_sha256=hashes, results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    args = parser.parse_args()
    ENGINE = args.engine.resolve()
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(EVIDENCE / "顶部梁网环境_上下分区"), str(ENGINE)]
    run()
