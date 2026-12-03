"""Phase 1 trainer and evaluator for prototype_354 (zero MILP demonstrations)."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "04-算法设计与实现" / "清扫臂覆盖训练工程_20261104"
FIXED = ROOT / "06-论文写作" / "2026-11-10-小论文实验验证" / "实验记录" / "面积栅格加权复算"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from phase1_edge_rl.dueling_edge_dqn import (
    DuelingEdgeDQN,
    DuelingEdgeValueNetwork,
    FloatNStepAccumulator,
    FloatTransition,
    choose,
)
from phase1_edge_rl.rich_features import FEATURE_COUNT, RichBeamFeatures
from valve_rl.baselines import BASELINE_METHODS, run_baseline
from valve_rl.environment import CoverageEnv
from valve_rl.physics import ExecutionConfig
from valve_rl.storage import append_jsonl, checkpoint, write_json
from valve_rl.tasks import build_tasks
from valve_rl.trajectory_refinement import refine_route

PRIMARY_TASKS = ("uniform_r0_c49", "weighted_r0_c49")
ALL_STARTS = ((0, 49), (6, 4), (9, 24), (15, 49), (18, 4))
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
MAX_STEPS = 600
PHI_WEIGHT = 0.02
GAMMA = 0.998
N_STEP = 5


def build_prototype_tasks(starts=((0, 49),)):
    return build_tasks(
        ENGINE / "maps" / "valve_hall.yaml",
        starts=starts,
        area_path=FIXED / "area_templates.json",
    )


def make_env(task, max_steps=MAX_STEPS):
    return CoverageEnv(
        task,
        ExecutionConfig(**EXECUTION),
        max_steps=max_steps,
        reward_config=REWARDS,
    )


def shaped_reward(reward: float, before: float, after: float, gamma: float = GAMMA) -> float:
    return float(reward + gamma * after - before)


def replay_route_to_transitions(task, route: list[str], phi_weight: float = PHI_WEIGHT):
    env = make_env(task)
    feat = RichBeamFeatures(env, phi_weight=phi_weight)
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


def evaluate_model(model, tasks, task_ids, *, seed: int = 113, device: str = "cpu", phi_weight: float = PHI_WEIGHT):
    model.eval()
    rows = []
    for idx, tid in enumerate(task_ids):
        env = make_env(tasks[tid])
        feat = RichBeamFeatures(env, phi_weight=phi_weight)
        rng = np.random.default_rng(seed * 10007 + idx)
        while not env.done:
            action = choose(model, feat.observation(), 0.0, rng=rng, device=device)
            _, _, _, _, info = env.step(action)
            feat.advance(info)
        s = env.summary()
        rows.append(
            dict(
                task_id=tid,
                template=tasks[tid].metadata.get("area_template"),
                start=tasks[tid].metadata.get("start_rc"),
                success=bool(s["success"]),
                coverage=float(s["coverage"]),
                steps=int(s["steps"]),
                elapsed=float(s["elapsed"]),
                repeated_area=float(s["repeated_area"]),
                distance=float(s["distance"]),
                node_time=float(s["node_time"]),
                route=s["route"],
            )
        )
    return rows


def summarize_eval(rows):
    succ = [r for r in rows if r["success"]]
    return dict(
        trials=len(rows),
        successes=len(succ),
        mean_coverage=mean(r["coverage"] for r in rows),
        mean_steps=mean(r["steps"] for r in rows),
        mean_elapsed=mean(r["elapsed"] for r in succ) if succ else None,
        mean_repeated_area=mean(r["repeated_area"] for r in rows),
        per_task={
            r["task_id"]: dict(
                success=r["success"],
                steps=r["steps"],
                elapsed=round(r["elapsed"], 2),
                coverage=round(r["coverage"], 4),
                repeated_area=round(r["repeated_area"], 2),
            )
            for r in rows
        },
    )


def score_eval(stats):
    all_done = stats["successes"] == stats["trials"]
    return (
        stats["successes"],
        round(stats["mean_coverage"], 6),
        -stats["mean_elapsed"] if all_done else 0.0,
    )


def train_seed(
    out_dir: Path,
    seed: int,
    steps: int,
    eval_every: int,
    *,
    device: str = "cpu",
    self_refine: bool = False,
    margin_max: float = 0.3,
    margin_stop_frac: float = 0.60,
    eps_start: float = 0.85,
    eps_end: float = 0.03,
    eps_decay_frac: float = 0.50,
    lr: float = 3e-4,
    hidden: int = 96,
    phi_weight: float = PHI_WEIGHT,
):
    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_prototype_tasks(starts=((0, 49),))
    envs = {tid: make_env(tasks[tid]) for tid in PRIMARY_TASKS}
    feats = {tid: RichBeamFeatures(envs[tid], phi_weight=phi_weight) for tid in PRIMARY_TASKS}

    learner = DuelingEdgeDQN(
        FEATURE_COUNT,
        seed,
        hidden=hidden,
        gamma=GAMMA,
        n_step=N_STEP,
        lr=lr,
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
    best_score = (-1, -1.0, 0.0)
    best_step = None
    seen_raw_routes: set[tuple[str, ...]] = set()
    refine_count_by_task = {tid: 0 for tid in PRIMARY_TASKS}
    refine_count = 0

    ep_start_step = 1
    episodes = 0
    successes = 0
    losses: list[float] = []
    tid = None
    env = None
    feat = None
    obs = None
    pot = 0.0
    raw_ret = 0.0
    shaped_ret = 0.0

    begin = perf_counter()
    write_json(
        seed_dir / "protocol.json",
        dict(
            seed=seed,
            steps=steps,
            eval_every=eval_every,
            device=device,
            self_refine=self_refine,
            margin_max=margin_max,
            margin_stop_frac=margin_stop_frac,
            eps_start=eps_start,
            eps_end=eps_end,
            eps_decay_frac=eps_decay_frac,
            lr=lr,
            hidden=hidden,
            phi_weight=phi_weight,
            gamma=GAMMA,
            n_step=N_STEP,
            rewards=REWARDS,
            execution=EXECUTION,
            external_demos=0,
        ),
    )

    eval_history = []
    for step in range(1, steps + 1):
        if tid is None:
            if not deck:
                deck = list(rng.permutation(PRIMARY_TASKS))
            tid = deck.pop()
            env = envs[tid]
            feat = feats[tid]
            env.reset()
            feat.reset()
            obs = feat.observation()
            pot = feat.potential()
            raw_ret = 0.0
            shaped_ret = 0.0
            ep_start_step = step

        frac = step / steps
        if frac <= 0.25:
            epsilon = 0.60 + (0.08 - 0.60) * (frac / 0.25)
        elif frac <= 0.70:
            epsilon = 0.08 + (0.02 - 0.08) * ((frac - 0.25) / 0.45)
        else:
            epsilon = 0.02

        # Cosine LR decay in second half of training so tail pure-RL stabilizes cleanly
        if frac > 0.5:
            decay = 0.5 * (1.0 + np.cos(np.pi * (frac - 0.5) / 0.5))
            learner.set_lr(5e-5 + (lr - 5e-5) * decay)

        if self_refine and frac < margin_stop_frac:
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

        loss = learner.learn(margin_weight=margin_w, self_td_weight=0.5 if self_refine else 0.0)
        if loss is not None:
            losses.append(loss)

        obs = next_obs
        pot = new_pot
        raw_ret += reward
        shaped_ret += shaped

        if env.done:
            episodes += 1
            s = env.summary()
            if s["success"]:
                successes += 1
                if (
                    self_refine
                    and frac < margin_stop_frac
                    and s["steps"] <= 135
                    and s["elapsed"] <= 1600.0
                    and refine_count_by_task[tid] < 25
                ):
                    raw_key = tuple(s["route"])
                    worst_elite = learner.self_demos.worst_score(tid)
                    if raw_key not in seen_raw_routes and (
                        s["elapsed"] < worst_elite * 1.06 or refine_count_by_task[tid] < 6
                    ):
                        seen_raw_routes.add(raw_key)
                        refined, _ = refine_route(
                            refinement_cfg, tasks[tid], s["route"], candidate_limit=64, iterations=6
                        )
                        refine_count += 1
                        refine_count_by_task[tid] += 1
                        transitions, _ = replay_route_to_transitions(tasks[tid], refined["route"], phi_weight)
                        added = learner.add_self_demonstration(
                            tid, refined["elapsed"], refined["route"], transitions
                        )
                        if added:
                            for t in transitions:
                                learner.replay.add(t)
                            print(
                                f"  [self-refine #{refine_count} {tid}] {s['elapsed']:.2f} ({s['steps']}) -> "
                                f"{refined['elapsed']:.2f} ({refined['steps']}) | best={learner.self_demos.best_score(tid):.2f}",
                                flush=True,
                            )

            append_jsonl(
                seed_dir / "episodes.jsonl",
                dict(
                    interactions=step,
                    episode=episodes,
                    task_id=tid,
                    steps=s["steps"],
                    success=s["success"],
                    coverage=round(s["coverage"], 4),
                    elapsed=round(s["elapsed"], 2),
                    repeated_area=round(s["repeated_area"], 2),
                    raw_return=round(raw_ret, 3),
                    shaped_return=round(shaped_ret, 3),
                    epsilon=round(epsilon, 4),
                    margin_weight=round(margin_w, 4),
                ),
            )
            tid = None

        if step % eval_every == 0 or step == steps:
            rows = evaluate_model(learner.online, tasks, PRIMARY_TASKS, device=device, phi_weight=phi_weight)
            stats = summarize_eval(rows)
            sc = score_eval(stats)
            eval_rec = dict(
                interactions=step,
                updates=learner.updates,
                epsilon=round(epsilon, 4),
                margin_weight=round(margin_w, 4),
                td_loss=round(mean(losses), 5) if losses else None,
                wall_seconds=round(perf_counter() - begin, 2),
                **{k: v for k, v in stats.items() if k != "per_task"},
                per_task=stats["per_task"],
            )
            losses.clear()
            eval_history.append(eval_rec)
            append_jsonl(seed_dir / "eval.jsonl", eval_rec)

            payload = dict(
                seed=seed,
                interaction=step,
                updates=learner.updates,
                feature_count=FEATURE_COUNT,
                hidden=hidden,
                phi_weight=phi_weight,
                stats=stats,
                weights={k: v.detach().cpu() for k, v in learner.online.state_dict().items()},
            )
            if sc > best_score:
                best_score = sc
                best_step = step
                checkpoint(seed_dir / "best_model.pt", payload)
            if step == steps:
                checkpoint(seed_dir / "final_model.pt", payload)

            mt = f"{stats['mean_elapsed']:.2f}" if stats["mean_elapsed"] is not None else "FAIL"
            print(
                f"[seed {seed}] step={step:6d}/{steps} | succ={stats['successes']}/2 "
                f"cov={stats['mean_coverage']:.4f} mean_t={mt} steps={stats['mean_steps']:.1f} "
                f"eps={epsilon:.3f} mw={margin_w:.3f} wall={perf_counter()-begin:.1f}s",
                flush=True,
            )

    best_ckpt = torch.load(seed_dir / "best_model.pt", map_location="cpu", weights_only=True)
    final_ckpt = torch.load(seed_dir / "final_model.pt", map_location="cpu", weights_only=True)

    # Zero-shot multi-start preview on all 5 starts of prototype_354
    all_tasks = build_prototype_tasks(starts=ALL_STARTS)
    all_tids = [f"{tpl}_r{r}_c{c}" for r, c in ALL_STARTS for tpl in ("uniform", "weighted")]
    eval_net = DuelingEdgeValueNetwork(FEATURE_COUNT, hidden=hidden)
    eval_net.load_state_dict(final_ckpt["weights"], strict=True)
    multistart_final = summarize_eval(evaluate_model(eval_net, all_tasks, all_tids, device="cpu", phi_weight=phi_weight))
    eval_net.load_state_dict(best_ckpt["weights"], strict=True)
    multistart_best = summarize_eval(evaluate_model(eval_net, all_tasks, all_tids, device="cpu", phi_weight=phi_weight))

    summary = dict(
        seed=seed,
        steps=steps,
        wall_seconds=round(perf_counter() - begin, 2),
        episodes=episodes,
        successful_episodes=successes,
        best_step=best_step,
        best_primary=best_ckpt["stats"],
        final_primary=final_ckpt["stats"],
        last5_eval=[
            dict(
                step=r["interactions"],
                margin_weight=r["margin_weight"],
                successes=r["successes"],
                mean_elapsed=r["mean_elapsed"],
            )
            for r in eval_history[-5:]
        ],
        multistart_final=multistart_final,
        multistart_best=multistart_best,
    )
    write_json(seed_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101])
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--eval-every", type=int, default=2500)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--self-refine", action="store_true")
    parser.add_argument("--margin-max", type=float, default=0.3)
    parser.add_argument("--margin-stop-frac", type=float, default=0.60)
    parser.add_argument("--eps-start", type=float, default=0.85)
    parser.add_argument("--eps-end", type=float, default=0.03)
    parser.add_argument("--eps-decay-frac", type=float, default=0.50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--phi-weight", type=float, default=PHI_WEIGHT)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    args.out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for seed in args.seeds:
        summaries.append(
            train_seed(
                args.out,
                seed,
                args.steps,
                args.eval_every,
                device=device,
                self_refine=args.self_refine,
                margin_max=args.margin_max,
                margin_stop_frac=args.margin_stop_frac,
                eps_start=args.eps_start,
                eps_end=args.eps_end,
                eps_decay_frac=args.eps_decay_frac,
                lr=args.lr,
                hidden=args.hidden,
                phi_weight=args.phi_weight,
            )
        )

    best_times = [s["best_primary"]["mean_elapsed"] for s in summaries if s["best_primary"]["successes"] == 2]
    final_times = [s["final_primary"]["mean_elapsed"] for s in summaries if s["final_primary"]["successes"] == 2]
    aggregate = dict(
        seeds=args.seeds,
        best_all_completed=len(best_times) == len(summaries),
        best_mean_elapsed=round(mean(best_times), 2) if best_times else None,
        final_all_completed=len(final_times) == len(summaries),
        final_mean_elapsed=round(mean(final_times), 2) if final_times else None,
        per_seed=summaries,
    )
    write_json(args.out / "aggregate_summary.json", aggregate)
    print(
        f"AGGREGATE: best_succ={len(best_times)}/{len(summaries)} best_mean={aggregate['best_mean_elapsed']} | "
        f"final_succ={len(final_times)}/{len(summaries)} final_mean={aggregate['final_mean_elapsed']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
