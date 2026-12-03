"""Phase 2 multi-map pure-RL trainer using RichBeamFeatures and DuelingEdgeDQN."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "04-算法设计与实现" / "清扫臂覆盖训练工程_20261104"
V2_SUITE = (
    ROOT
    / "06-论文写作"
    / "2026-11-10-小论文实验验证"
    / "实验记录"
    / "多梁网纯强化学习_20261126"
    / "stability_v2"
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from phase1_edge_rl.dueling_edge_dqn import (
    DuelingEdgeDQN,
    FloatNStepAccumulator,
    FloatTransition,
    choose,
)
from phase1_edge_rl.rich_features import FEATURE_COUNT, RichBeamFeatures
from valve_rl.environment import CoverageEnv
from valve_rl.physics import ExecutionConfig
from valve_rl.storage import append_jsonl, checkpoint, write_json
from valve_rl.tasks import build_tasks
from valve_rl.trajectory_refinement import refine_route

EXECUTION = dict(
    speed=1.0,
    clean_rate=1.0,
    turn_time=3.0,
    overlap_fraction=0.5,
    repeat_clean=True,
    continuous_service=True,
    lateral_clean_radius=2,
)
REWARDS = dict(
    time_weight=0.02,
    node_time_weight=0.02,
    first_clean_weight=0.025,
    repeat_clean_weight=0.0,
    milestone_thresholds=(0.25, 0.5, 0.75, 0.9),
    milestone_bonuses=(0.5, 0.5, 0.5, 1.0),
    completion_bonus=15.0,
    failure_penalty=15.0,
    frontier_weight=0.0,
)
TEMPLATES = ("uniform", "weighted", "reweighted", "striped")
MAX_STEPS = 600
PHI_WEIGHT = 0.02
PBRS_CAP = 200.0
GAMMA = 0.998
N_STEP = 5


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def make_env(task, max_steps: int = MAX_STEPS):
    return CoverageEnv(
        task,
        ExecutionConfig(**EXECUTION),
        max_steps=max_steps,
        reward_config=REWARDS,
    )


def shaped_reward(reward: float, before: float, after: float, gamma: float = GAMMA) -> float:
    return float(reward + gamma * after - before)


def replay_route_to_transitions(task, route: list[str], phi_weight: float = PHI_WEIGHT, pbrs_cap: float = PBRS_CAP):
    env = make_env(task)
    feat = RichBeamFeatures(env, phi_weight=phi_weight, pbrs_cap=pbrs_cap)
    acc = FloatNStepAccumulator(N_STEP, GAMMA)
    step_records = []
    obs = feat.observation()
    pot = feat.potential()
    for edge_id in route:
        if env.done:
            break
        action = env.action_for_edge(edge_id)
        _, reward, _, _, info = env.step(action)
        feat.advance(info)
        next_obs = feat.observation()
        new_pot = feat.potential()
        shaped = shaped_reward(reward, pot, new_pot)
        next_mask = np.zeros(4, dtype=bool) if env.done else (next_obs[:, 0] > 0.5)
        step_records.append((obs, action, shaped, next_obs, env.done, next_mask))
        obs, pot = next_obs, new_pot

    mc_returns = [0.0] * len(step_records)
    running = 0.0
    for idx in range(len(step_records) - 1, -1, -1):
        _, _, r_s, _, done_s, _ = step_records[idx]
        running = r_s + (0.0 if done_s else GAMMA * running)
        mc_returns[idx] = running

    raw_transitions = []
    for obs_s, act_s, rew_s, next_s, done_s, mask_s in step_records:
        raw_transitions.extend(acc.append(obs_s, act_s, rew_s, next_s, done_s, mask_s))

    transitions = [
        FloatTransition(
            t.obs, t.action, t.reward, t.next_obs, t.terminal, t.next_mask, t.horizon, mc_returns[i]
        )
        for i, t in enumerate(raw_transitions)
    ]
    return transitions, env.summary()


class MultiMapPool:
    """Lazy cache of CoverageEnv + RichBeamFeatures for a frozen suite split."""

    def __init__(self, suite_dir: Path, split: str | None = None, *, phi_weight: float = PHI_WEIGHT, pbrs_cap: float = PBRS_CAP):
        self.suite_dir = suite_dir
        self.phi_weight = float(phi_weight)
        self.pbrs_cap = float(pbrs_cap)
        manifest = read_json(suite_dir / "suite.json")
        self.maps = {
            row["map"]: row
            for row in manifest
            if split is None or row["split"] == split
        }
        self.tasks = {}
        self.envs = {}

    def get(self, map_name: str, start_index: int, template: str):
        entry = self.maps[map_name]
        if map_name not in self.tasks:
            raster = self.suite_dir / entry["raster"]
            areas = self.suite_dir / entry["areas"]
            self.tasks[map_name] = build_tasks(raster, starts=entry["starts"], area_path=areas)
        row, col = entry["starts"][start_index]
        task_id = f"{template}_r{row}_c{col}"
        key = (map_name, start_index, template)
        if key not in self.envs:
            env = make_env(self.tasks[map_name][task_id])
            feat = RichBeamFeatures(env, phi_weight=self.phi_weight, pbrs_cap=self.pbrs_cap)
            self.envs[key] = (env, feat)
        env, feat = self.envs[key]
        env.reset()
        feat.reset()
        return self.tasks[map_name][task_id], env, feat

    def specs(self, *, development: bool = False, max_starts: int | None = None):
        for name, entry in self.maps.items():
            if development:
                yield name, 0, "uniform"
                yield name, len(entry["starts"]) - 1, "weighted"
                continue
            limit = len(entry["starts"]) if max_starts is None else min(max_starts, len(entry["starts"]))
            for si in range(limit):
                for template in ("uniform", "weighted"):
                    yield name, si, template


def evaluate_pool(pool: MultiMapPool, model, seed: int, *, development: bool = False, max_starts: int | None = None, device: str = "cpu"):
    model.eval()
    rows = []
    for idx, spec in enumerate(pool.specs(development=development, max_starts=max_starts)):
        map_name, start_index, template = spec
        task, env, feat = pool.get(map_name, start_index, template)
        rng = np.random.default_rng(seed * 10007 + idx)
        t0 = perf_counter()
        while not env.done:
            action = choose(model, feat.observation(), 0.0, rng=rng, device=device)
            _, _, _, _, info = env.step(action)
            feat.advance(info)
        wall = perf_counter() - t0
        s = env.summary()
        rows.append(
            dict(
                map=map_name,
                start_index=start_index,
                start=task.metadata["start_rc"],
                template=template,
                task_id=task.task_id,
                success=bool(s["success"]),
                area_coverage=float(s["coverage"]),
                covered_cells=len(s["covered"]),
                target_cells=pool.maps[map_name]["target_cells"],
                steps=int(s["steps"]),
                elapsed=float(s["elapsed"]),
                completion_time=float(s["elapsed"]) if s["success"] else None,
                repeated_area=float(s["repeated_area"]),
                wall_seconds=wall,
            )
        )
    return rows


def summarize_rows(rows):
    completed = [r["completion_time"] for r in rows if r["success"]]
    return dict(
        trials=len(rows),
        successes=len(completed),
        mean_area_coverage=mean(r["area_coverage"] for r in rows),
        mean_cell_coverage=mean(r["covered_cells"] / r["target_cells"] for r in rows),
        mean_completion_time=mean(completed) if completed else None,
        mean_steps=mean(r["steps"] for r in rows),
        mean_wall_seconds=mean(r["wall_seconds"] for r in rows),
    )


def dev_score(stats):
    all_done = stats["successes"] == stats["trials"]
    return (
        stats["successes"],
        round(stats["mean_area_coverage"], 6),
        -stats["mean_completion_time"] if all_done else 0.0,
    )


def train_seed(
    out_dir: Path,
    seed: int,
    *,
    steps: int = 100000,
    validate_every: int = 10000,
    device: str = "cpu",
    margin_max: float = 0.3,
    margin_stop_frac: float = 0.65,
    lr: float = 3e-4,
    hidden: int = 96,
):
    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    if (seed_dir / "summary.json").exists():
        raise FileExistsError(f"{seed_dir} already has a completed run")

    train_pool = MultiMapPool(V2_SUITE, "train", phi_weight=PHI_WEIGHT, pbrs_cap=PBRS_CAP)
    dev_pool = MultiMapPool(V2_SUITE, "development", phi_weight=PHI_WEIGHT, pbrs_cap=PBRS_CAP)
    train_maps = list(train_pool.maps)
    smaller = [name for name in train_maps if train_pool.maps[name]["target_cells"] <= 260]
    curriculum_steps = min(15000, int(0.15 * steps))

    learner = DuelingEdgeDQN(
        FEATURE_COUNT,
        seed,
        hidden=hidden,
        gamma=GAMMA,
        n_step=N_STEP,
        lr=lr,
        batch_size=64,
        capacity=60000,
        learning_starts=2000,
        learn_every=4,
        tau=0.005,
        elite_top_k=1,
        demo_batch_size=32,
        margin=0.5,
        device=device,
    )

    refinement_cfg = dict(
        execution=EXECUTION,
        environment=dict(max_steps=MAX_STEPS, time_scale=1000.0, node_extra_times={}),
        rewards=REWARDS,
        reward_kind="structured",
        decision_mode="node",
        action_mode="local",
    )

    rng = np.random.default_rng(seed + 1000)
    deck: list[str] = []
    last_episode_end = 0
    best_score = (-1, -1.0, 0.0)
    best_step = None
    seen_raw_routes: set[tuple[str, tuple[str, ...]]] = set()
    refine_count_by_map = Counter()
    elite_adds = 0

    episodes = 0
    successes = 0
    losses: list[float] = []
    map_name = None
    template = None
    task = None
    env = None
    feat = None
    obs = None
    pot = 0.0
    raw_ret = 0.0

    begin = perf_counter()
    write_json(
        seed_dir / "protocol.json",
        dict(
            seed=seed,
            steps=steps,
            validate_every=validate_every,
            device=device,
            suite=str(V2_SUITE / "suite.json"),
            train_maps=train_maps,
            small_curriculum_maps=smaller,
            curriculum_steps=curriculum_steps,
            dev_maps=list(dev_pool.maps),
            margin_max=margin_max,
            margin_stop_frac=margin_stop_frac,
            lr=lr,
            hidden=hidden,
            phi_weight=PHI_WEIGHT,
            pbrs_cap=PBRS_CAP,
            gamma=GAMMA,
            n_step=N_STEP,
            rewards=REWARDS,
            execution=EXECUTION,
            external_demos=0,
        ),
    )

    eval_history = []
    for step in range(1, steps + 1):
        if map_name is None:
            allowed = smaller if step <= curriculum_steps else train_maps
            if not deck or (step > curriculum_steps and last_episode_end <= curriculum_steps):
                deck = list(rng.permutation(allowed))
            map_name = deck.pop()
            template = str(rng.choice(TEMPLATES))
            start_idx = int(rng.integers(len(train_pool.maps[map_name]["starts"])))
            task, env, feat = train_pool.get(map_name, start_idx, template)
            obs = feat.observation()
            pot = feat.potential()
            raw_ret = 0.0

        frac = step / steps
        if frac <= 0.20:
            epsilon = 0.60 + (0.08 - 0.60) * (frac / 0.20)
        elif frac <= 0.65:
            epsilon = 0.08 + (0.02 - 0.08) * ((frac - 0.20) / 0.45)
        else:
            epsilon = 0.02

        if frac > 0.50:
            decay = 0.5 * (1.0 + np.cos(np.pi * (frac - 0.50) / 0.50))
            learner.set_lr(5e-5 + (lr - 5e-5) * decay)

        if frac < margin_stop_frac:
            decay_start = max(0.0, margin_stop_frac - 0.15)
            if frac < decay_start:
                margin_w = margin_max
            else:
                margin_w = margin_max * max(
                    0.0, (margin_stop_frac - frac) / max(1e-6, margin_stop_frac - decay_start)
                )
        else:
            margin_w = 0.0

        action = learner.choose(obs, epsilon)
        _, reward, _, _, info = env.step(action)
        feat.advance(info)
        next_obs = feat.observation()
        new_pot = feat.potential()
        shaped = shaped_reward(reward, pot, new_pot)

        learner.observe(obs, action, shaped, next_obs, env.done)
        loss = learner.learn(margin_weight=margin_w, self_td_weight=0.4)
        if loss is not None:
            losses.append(loss)

        obs = next_obs
        pot = new_pot
        raw_ret += reward

        if env.done:
            last_episode_end = step
            episodes += 1
            s = env.summary()
            if s["success"]:
                successes += 1
                elite_key = f"{map_name}_{'uniform' if template == 'uniform' else 'nonuniform'}"
                worst_elite = learner.self_demos.worst_score(elite_key)
                raw_sig = (elite_key, tuple(s["route"]))
                if frac < margin_stop_frac:
                    if (
                        s["steps"] <= 130
                        and refine_count_by_map[map_name] < 4
                        and s["elapsed"] < worst_elite * 1.10
                        and raw_sig not in seen_raw_routes
                    ):
                        seen_raw_routes.add(raw_sig)
                        refined, _ = refine_route(
                            refinement_cfg, task, s["route"], candidate_limit=48, iterations=5
                        )
                        refine_count_by_map[map_name] += 1
                        transitions, _ = replay_route_to_transitions(task, refined["route"])
                        if learner.add_self_demonstration(
                            elite_key, refined["elapsed"], refined["route"], transitions
                        ):
                            elite_adds += 1
                            for t in transitions:
                                learner.replay.add(t)
                    elif (
                        130 < s["steps"] <= 210
                        and refine_count_by_map[map_name] < 2
                        and s["elapsed"] < worst_elite * 1.10
                        and raw_sig not in seen_raw_routes
                    ):
                        seen_raw_routes.add(raw_sig)
                        refined, _ = refine_route(
                            refinement_cfg, task, s["route"], candidate_limit=32, iterations=4
                        )
                        refine_count_by_map[map_name] += 1
                        transitions, _ = replay_route_to_transitions(task, refined["route"])
                        if learner.add_self_demonstration(
                            elite_key, refined["elapsed"], refined["route"], transitions
                        ):
                            elite_adds += 1
                            for t in transitions:
                                learner.replay.add(t)
                    elif (
                        s["steps"] <= 220
                        and s["elapsed"] < worst_elite
                        and raw_sig not in seen_raw_routes
                    ):
                        seen_raw_routes.add(raw_sig)
                        transitions, _ = replay_route_to_transitions(task, s["route"])
                        if learner.add_self_demonstration(
                            elite_key, s["elapsed"], s["route"], transitions
                        ):
                            elite_adds += 1
                            for t in transitions:
                                learner.replay.add(t)
                else:
                    # Pure-TD tail (margin_weight=0, no refine_route): still refresh stale elites with faster RL rollouts.
                    if (
                        s["steps"] <= 220
                        and s["elapsed"] < worst_elite
                        and raw_sig not in seen_raw_routes
                    ):
                        seen_raw_routes.add(raw_sig)
                        transitions, _ = replay_route_to_transitions(task, s["route"])
                        if learner.add_self_demonstration(
                            elite_key, s["elapsed"], s["route"], transitions
                        ):
                            elite_adds += 1
                            for t in transitions:
                                learner.replay.add(t)

            append_jsonl(
                seed_dir / "episodes.jsonl",
                dict(
                    interactions=step,
                    episode=episodes,
                    map=map_name,
                    task_id=task.task_id,
                    steps=s["steps"],
                    success=s["success"],
                    area_coverage=round(s["coverage"], 4),
                    elapsed=round(s["elapsed"], 2),
                    epsilon=round(epsilon, 4),
                    margin_weight=round(margin_w, 4),
                ),
            )
            map_name = None

        if step % 10000 == 0:
            prog = dict(
                seed=seed,
                interactions=step,
                updates=learner.updates,
                episodes=episodes,
                successes=successes,
                elite_size=len(learner.self_demos),
                elite_adds=elite_adds,
                refine_calls=sum(refine_count_by_map.values()),
                td_loss=round(mean(losses), 5) if losses else None,
                epsilon=round(epsilon, 4),
                margin_weight=round(margin_w, 4),
                wall_seconds=round(perf_counter() - begin, 2),
            )
            write_json(seed_dir / "progress.json", prog)
            print(prog, flush=True)
            losses.clear()

        if step % validate_every == 0 or step == steps:
            dev_rows = evaluate_pool(dev_pool, learner.online, 113, development=False, max_starts=2, device=device)
            stats = summarize_rows(dev_rows)
            sc = dev_score(stats)
            rec = dict(
                interactions=step,
                updates=learner.updates,
                margin_weight=round(margin_w, 4),
                wall_seconds=round(perf_counter() - begin, 2),
                **stats,
            )
            eval_history.append(rec)
            append_jsonl(seed_dir / "validation.jsonl", rec)

            payload = dict(
                seed=seed,
                interaction=step,
                updates=learner.updates,
                feature_count=FEATURE_COUNT,
                hidden=hidden,
                phi_weight=PHI_WEIGHT,
                pbrs_cap=PBRS_CAP,
                dev=stats,
                weights={k: v.detach().cpu() for k, v in learner.online.state_dict().items()},
            )
            if sc > best_score:
                best_score = sc
                best_step = step
                checkpoint(seed_dir / "selected_model.pt", payload)
            if step == steps:
                checkpoint(seed_dir / "final_model.pt", payload)

            mt = f"{stats['mean_completion_time']:.2f}" if stats["mean_completion_time"] is not None else "FAIL"
            print(
                f"[dev seed {seed}] step={step:6d}/{steps} | succ={stats['successes']}/{stats['trials']} "
                f"cov={stats['mean_area_coverage']:.4f} mean_t={mt} steps={stats['mean_steps']:.1f} "
                f"mw={margin_w:.3f} wall={perf_counter()-begin:.1f}s",
                flush=True,
            )

    selected_ckpt = torch.load(seed_dir / "selected_model.pt", map_location="cpu", weights_only=True)
    final_ckpt = torch.load(seed_dir / "final_model.pt", map_location="cpu", weights_only=True)
    summary = dict(
        seed=seed,
        steps=steps,
        wall_seconds=round(perf_counter() - begin, 2),
        episodes=episodes,
        successful_episodes=successes,
        refine_calls=sum(refine_count_by_map.values()),
        elite_adds=elite_adds,
        selected_step=best_step,
        selected_dev=selected_ckpt["dev"],
        final_dev=final_ckpt["dev"],
        validation_history=eval_history,
    )
    write_json(seed_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101])
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--validate-every", type=int, default=10000)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--margin-max", type=float, default=0.3)
    parser.add_argument("--margin-stop-frac", type=float, default=0.65)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=96)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        train_seed(
            args.out,
            seed,
            steps=args.steps,
            validate_every=args.validate_every,
            device=device,
            margin_max=args.margin_max,
            margin_stop_frac=args.margin_stop_frac,
            lr=args.lr,
            hidden=args.hidden,
        )


if __name__ == "__main__":
    main()
