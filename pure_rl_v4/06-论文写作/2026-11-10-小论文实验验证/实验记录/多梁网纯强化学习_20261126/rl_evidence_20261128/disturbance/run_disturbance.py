"""Frozen v2 policies on geometry-selected connected local beam deletions.

Only this evidence directory is writable. No optimizer, demonstrations, solver,
route fallback, or GPU is used. Prepare freezes the protocol before evaluation.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
PROJECT = BASE.parents[3]
ENGINE = PROJECT / "04-算法设计与实现/清扫臂覆盖训练工程_20261104"
SOURCE = BASE / "distance_v4_20261127/heldout_distance"
MODELS = BASE / "stability_v2"
SEEDS = (101, 202, 303)
ARMS = ("clean", "disturbed")
FEATURE_MODE = "without_onward"
sys.dont_write_bytecode = True
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(ENGINE))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, payload):
    path = Path(path)
    if HERE not in path.resolve().parents:
        raise ValueError("Writes are restricted to the disturbance directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def components(grid):
    free = {tuple(map(int, p)) for p in np.argwhere(np.asarray(grid) == 0)}
    result = []
    while free:
        initial = min(free)
        free.remove(initial)
        component, pending = {initial}, deque([initial])
        while pending:
            row, col = pending.popleft()
            for neighbor in ((row-1, col), (row+1, col), (row, col-1), (row, col+1)):
                if neighbor in free:
                    free.remove(neighbor)
                    component.add(neighbor)
                    pending.append(neighbor)
        result.append(component)
    return result


def select_deletion(grid, starts):
    """First eligible natural edge by decreasing length then increasing ID."""
    from valve_rl.topology import compress_grid

    grid = np.asarray(grid, dtype=np.uint8)
    graph = compress_grid(grid)
    starts = {tuple(point) for point in starts}
    if len(components(grid)) != 1 or not starts <= set(graph.nodes.values()):
        raise ValueError("Clean geometry must be connected and starts natural")
    for edge in sorted(graph.edges.values(), key=lambda value: (-value.length, value.edge_id)):
        removed = set(tuple(point) for point in edge.polyline[1:-1])
        if edge.length < 4 or not removed or removed & starts:
            continue
        changed = grid.copy()
        for point in removed:
            changed[point] = 1
        if len(components(changed)) != 1:
            continue
        altered = compress_grid(changed)
        if not starts <= set(altered.nodes.values()):
            continue
        return changed, dict(edge_id=edge.edge_id, length=float(edge.length),
                             endpoints=[list(edge.polyline[0]), list(edge.polyline[-1])],
                             removed_cells=[list(point) for point in sorted(removed)],
                             removed_count=len(removed),
                             removed_surface_ids=[f"cell:{r}:{c}" for r, c in sorted(removed)])
    raise ValueError("No eligible non-bridge beam of length >=4; rule is unchanged")


def filter_areas(payload, removed_ids):
    removed = set(removed_ids)
    return {"templates": {label: {sid: value for sid, value in values.items() if sid not in removed}
                          for label, values in payload["templates"].items()}}


def frozen_sources():
    paths = list(BASE.glob("*.py")) + list((ENGINE / "valve_rl").rglob("*.py"))
    paths.append(SOURCE / "suite.json")
    for row in read(SOURCE / "suite.json"):
        paths.extend(SOURCE / row[key] for key in ("raster", "areas"))
    paths.append(MODELS / "suite.json")
    for seed in SEEDS:
        paths.extend(MODELS / f"seed_{seed}" / name for name in
                     ("selected_model.pt", "complete.json", "training_protocol.json"))
    return {str(path.resolve()): digest(path) for path in sorted(set(paths))}


def verify_frozen(protocol):
    for filename, expected in protocol["original_file_hashes"].items():
        if digest(filename) != expected:
            raise ValueError(f"Original source/model/data changed: {filename}")
    for filename, expected in protocol["evidence_input_hashes"].items():
        if digest(HERE / filename) != expected:
            raise ValueError(f"Frozen experiment input changed: {filename}")


def prepare():
    from train_multimap import EXECUTION, MAX_STEPS, REWARDS, put_map
    from valve_rl.tasks import _read_grid

    if (HERE / "protocol.json").exists():
        raise FileExistsError("The disturbance protocol is already frozen")
    source_hashes = frozen_sources()
    suites = {arm: [] for arm in ARMS}
    selections = []
    for source in read(SOURCE / "suite.json"):
        starts = source["starts"][:2]
        original = _read_grid(SOURCE / source["raster"])
        changed, selection = select_deletion(original, starts)
        areas = read(SOURCE / source["areas"])
        filtered = filter_areas(areas, selection["removed_surface_ids"])
        original_count = int(np.count_nonzero(original == 0))
        retained_count = int(np.count_nonzero(changed == 0))
        selections.append(dict(map=source["map"], starts=starts, **selection,
                               original_target_cells=original_count,
                               retained_target_cells=retained_count,
                               retained_target_fraction=retained_count/original_count,
                               original_area={k: sum(v.values()) for k, v in areas["templates"].items()},
                               removed_area={k: sum(v[sid] for sid in selection["removed_surface_ids"])
                                             for k, v in areas["templates"].items()},
                               retained_area={k: sum(v.values()) for k, v in filtered["templates"].items()}))
        for arm, grid, payload in (("clean", original, areas), ("disturbed", changed, filtered)):
            destination = HERE / f"maps_{arm}"
            folder = destination / "maps" / source["map"]
            raster, area_file = folder / "map.json", folder / "areas.json"
            write(raster, {"grid": grid.tolist()})
            write(area_file, payload)
            suites[arm].append(put_map(destination, source["map"], "test", starts, raster, area_file, ENGINE))
    for arm in ARMS:
        write(HERE / f"maps_{arm}/suite.json", suites[arm])
    evidence_paths = [HERE / "run_disturbance.py", HERE / "test_disturbance.py"]
    evidence_paths.extend(path for arm in ARMS for path in (HERE / f"maps_{arm}").rglob("*.json"))
    checkpoints = {str(seed): dict(path=str((MODELS / f"seed_{seed}/selected_model.pt").resolve()),
                                  sha256=digest(MODELS / f"seed_{seed}/selected_model.pt"),
                                  selected_interaction=read(MODELS / f"seed_{seed}/complete.json")["selected_interaction"])
                   for seed in SEEDS}
    protocol = dict(schema="frozen_v2_connected_local_beam_deletion_v1",
                    frozen_utc=datetime.now(timezone.utc).isoformat(),
                    model_folder=str(MODELS), seeds=list(SEEDS), feature_mode=FEATURE_MODE,
                    initialization="existing randomly initialized pure-reward multi-map v2 policies; no new training",
                    checkpoint_selection="previous development-selected checkpoints; frozen before this evaluation",
                    checkpoints=checkpoints, device="cpu", online_interactions=0, optimizer_updates=0,
                    demonstrations=0, route_solvers=0, fallback_actions=0,
                    selection_rule="Natural compress_grid edges sorted by (-length,edge_id); first edge with length>=4, nonempty internal cells, no selected start internal, connected remaining four-neighbor free grid, both starts still natural. Keep endpoints. Do not change rule if no candidate.",
                    selection_reads="geometry only; no policy, route or evaluation consulted",
                    disturbance_boundary="Static changed geometry is known before deployment; compressed graph and frontier distances are rebuilt. This is not an unknown mid-episode obstacle, sensor perturbation, or online replanning experiment.",
                    area_rule="Filter original per-cell values; retain exact values without renormalization; remove deleted cells from cleaning targets",
                    map_order=[row["map"] for row in suites["clean"]], start_indices=[0, 1],
                    templates=["uniform", "weighted"], max_actions=MAX_STEPS,
                    execution=EXECUTION, rewards=REWARDS, action_count=4,
                    paired_tie_rng="seed*1000000 + map_index*10000 + start_index*100 + template_index; zero-based indices in frozen map/template order; fresh numpy.default_rng per arm",
                    expected_tasks_per_arm=48, expected_tasks_total=96,
                    primary_metric="complete coverage of each arm's currently present targets; success counts first per seed then seed-equally averaged",
                    secondary_metrics="retained-target area/cell coverage, unsuccessful stagnant tail, common-success simulated completion time",
                    time_boundary="Disturbed work includes fewer targets; common-success time differences are descriptive and are not fixed-workload efficiency gains",
                    paired_transitions="clean success to disturbed failure, reverse, both success, both failure",
                    selections=selections, original_file_hashes=source_hashes,
                    evidence_input_hashes={str(path.relative_to(HERE)): digest(path) for path in evidence_paths})
    write(HERE / "protocol.json", protocol)
    verify_frozen(protocol)
    print(json.dumps({"protocol_sha256": digest(HERE / "protocol.json"), "selections": selections}, ensure_ascii=False), flush=True)


def rng_seed(seed, map_index, start_index, template_index):
    return seed*1000000 + map_index*10000 + start_index*100 + template_index


def evaluate():
    import torch
    from compare_onward import model_for
    from edge_dqn import choose, pack
    from train_multimap import TaskPool

    if (HERE / "evaluation_records.json").exists():
        raise FileExistsError("An evaluation is already archived")
    torch.set_num_threads(1)
    protocol = read(HERE / "protocol.json")
    protocol_hash = digest(HERE / "protocol.json")
    verify_frozen(protocol)
    pools = {arm: TaskPool(HERE / f"maps_{arm}", "test", feature_mode=FEATURE_MODE) for arm in ARMS}
    records = []
    for seed in SEEDS:
        policy, checkpoint_step = model_for(MODELS, seed, FEATURE_MODE)
        for mi, name in enumerate(protocol["map_order"]):
            for si in protocol["start_indices"]:
                for ti, template in enumerate(protocol["templates"]):
                    pair_rng = rng_seed(seed, mi, si, ti)
                    for arm in ARMS:
                        env, features = pools[arm].get(name, si, template)
                        rng = np.random.default_rng(pair_rng)
                        last_new, tie_steps = 0, 0
                        while not env.done:
                            obs = features.observation()
                            with torch.inference_mode():
                                values = policy(torch.from_numpy(pack(obs)).float().div_(255.)).numpy()
                            legal = np.flatnonzero(obs[:, 0] > .5)
                            if len(legal) > 1:
                                tie_steps += int(np.count_nonzero(np.abs(values[legal]-values[legal].max()) <= 1e-7) > 1)
                            action = choose(policy, obs, 0., rng=rng)
                            _, _, _, _, info = env.step(action)
                            features.advance(info)
                            if info["newly_covered"]:
                                last_new = env.steps
                        summary = env.summary()
                        records.append(dict(seed=seed, map=name, start_index=si, start=env.task.metadata["start_rc"],
                                            template=template, task_id=env.task.task_id, arm=arm,
                                            paired_rng_seed=pair_rng, greedy_tie_steps=tie_steps,
                                            checkpoint_interaction=checkpoint_step,
                                            checkpoint_sha256=protocol["checkpoints"][str(seed)]["sha256"],
                                            target_cells=pools[arm].maps[name]["target_cells"],
                                            covered_cells=len(summary["covered"]), last_new_action=last_new,
                                            stagnant_tail=summary["steps"]-last_new, **summary))
        print("completed seed", seed, {arm: sum(row["success"] for row in records if row["seed"] == seed and row["arm"] == arm) for arm in ARMS}, flush=True)
    if len(records) != protocol["expected_tasks_total"] or digest(HERE / "protocol.json") != protocol_hash:
        raise ValueError("Evaluation identity/protocol changed")
    verify_frozen(protocol)
    write(HERE / "evaluation_records.json", dict(protocol_sha256=protocol_hash, records=records))
    summarize(protocol, records)


def statistics(rows):
    failed = [row for row in rows if not row["success"]]
    return dict(trials=len(rows), successes=sum(row["success"] for row in rows),
                success_rate_pct=100*mean(row["success"] for row in rows),
                mean_area_coverage_pct=100*mean(row["coverage"] for row in rows),
                mean_cell_coverage_pct=100*mean(row["covered_cells"]/row["target_cells"] for row in rows),
                failed_count=len(failed), failed_stagnant_tail_mean=mean(row["stagnant_tail"] for row in failed) if failed else None,
                failed_stagnant_tail_median=median(row["stagnant_tail"] for row in failed) if failed else None,
                failed_tail_at_least_100=sum(row["stagnant_tail"] >= 100 for row in failed))


def summarize(protocol, records):
    per_seed = {str(seed): {arm: statistics([row for row in records if row["seed"] == seed and row["arm"] == arm]) for arm in ARMS} for seed in SEEDS}
    overall = {arm: dict(trials=sum(per_seed[str(seed)][arm]["trials"] for seed in SEEDS),
                         successes=sum(per_seed[str(seed)][arm]["successes"] for seed in SEEDS),
                         success_rate_pct=mean(per_seed[str(seed)][arm]["success_rate_pct"] for seed in SEEDS),
                         mean_area_coverage_pct=mean(per_seed[str(seed)][arm]["mean_area_coverage_pct"] for seed in SEEDS),
                         mean_cell_coverage_pct=mean(per_seed[str(seed)][arm]["mean_cell_coverage_pct"] for seed in SEEDS)) for arm in ARMS}
    keyed = {(r["seed"], r["map"], r["start_index"], r["template"], r["arm"]): r for r in records}
    pairs = []
    for seed in SEEDS:
        for name in protocol["map_order"]:
            for si in protocol["start_indices"]:
                for template in protocol["templates"]:
                    a, b = (keyed[seed, name, si, template, arm] for arm in ARMS)
                    outcome = ("both_success" if a["success"] and b["success"] else
                               "clean_success_disturbed_failure" if a["success"] else
                               "clean_failure_disturbed_success" if b["success"] else "both_failure")
                    pairs.append(dict(seed=seed, map=name, start_index=si, task_id=a["task_id"], outcome=outcome,
                                      clean_success=a["success"], disturbed_success=b["success"],
                                      clean_elapsed=a["elapsed"], disturbed_elapsed=b["elapsed"]))
    common = [row for row in pairs if row["outcome"] == "both_success"]
    common_per_seed = {str(seed): dict(count=sum(row["seed"] == seed for row in common),
                                     clean_mean=mean(row["clean_elapsed"] for row in common if row["seed"] == seed) if any(row["seed"] == seed for row in common) else None,
                                     disturbed_mean=mean(row["disturbed_elapsed"] for row in common if row["seed"] == seed) if any(row["seed"] == seed for row in common) else None) for seed in SEEDS}
    time_available = all(row["count"] for row in common_per_seed.values())
    times = dict(common_success_pairs=len(common), per_seed=common_per_seed,
                 clean_mean_seed_equal=mean(row["clean_mean"] for row in common_per_seed.values()) if time_available else None,
                 disturbed_mean_seed_equal=mean(row["disturbed_mean"] for row in common_per_seed.values()) if time_available else None,
                 boundary=protocol["time_boundary"])
    result = dict(complete=True, run_type="frozen_policy_local_beam_deletion", protocol_sha256=digest(HERE / "protocol.json"),
                  per_seed=per_seed, overall_seed_equal=overall,
                  per_map={name: {arm: statistics([r for r in records if r["map"] == name and r["arm"] == arm]) for arm in ARMS} for name in protocol["map_order"]},
                  paired_outcomes=dict(Counter(row["outcome"] for row in pairs)),
                  paired_outcomes_per_seed={str(seed): dict(Counter(row["outcome"] for row in pairs if row["seed"] == seed)) for seed in SEEDS},
                  common_success_times=times, pairs=pairs,
                  selections=protocol["selections"], limitations=["Four selected geometry perturbations only; not a random fault distribution", "Deleted internal cells are removed targets, not blocked-but-still-required unreachable work", "No online adaptation or retraining", "Time differences combine route response and changed workload"])
    write(HERE / "summary.json", result)
    lines = ["# 冻结强化学习策略的局部删梁验证", "", "实验在评估前冻结几何规则、模型和随机数。使用纯奖励多梁网 v2 的三个开发集选定模型，在每张新图前两个起点的均匀及面积加权任务上评估。每臂48项，仅CPU贪心Q决策，无重新训练、示范、求解器或路线接管。", "", "| 种子 | 干净完整覆盖 | 局部删梁完整覆盖 | 干净成功转失败 | 干净失败转成功 |", "| --- | ---: | ---: | ---: | ---: |"]
    for seed in SEEDS:
        pp = per_seed[str(seed)]
        cc = result["paired_outcomes_per_seed"][str(seed)]
        lines.append(f"| {seed} | {pp['clean']['successes']}/16 | {pp['disturbed']['successes']}/16 | {cc.get('clean_success_disturbed_failure', 0)} | {cc.get('clean_failure_disturbed_success', 0)} |")
    lines += ["", f"总体干净完整覆盖 {overall['clean']['successes']}/48，局部删梁 {overall['disturbed']['successes']}/48。均值先逐种子计算，再种子等权。", "", "| 地图 | 原目标格 | 删除格 | 保留目标比例 | 加权删除面积 / 仿真面积单位 |", "| --- | ---: | ---: | ---: | ---: |"]
    for row in protocol["selections"]:
        lines.append(f"| {row['map']} | {row['original_target_cells']} | {row['removed_count']} | {100*row['retained_target_fraction']:.2f}% | {row['removed_area']['weighted']:.6f} |")
    lines += ["", "删梁根据天然拓扑边长度降序、编号升序，选取首条满足连通性及起点条件的梁段；只移除内部格并保留端点。其目标格也从任务中移除，保留格的面积值逐格不变，未重新归一化。完整覆盖率针对各臂实际保留目标。", "", "这是开局前已知删梁后的静态地图：压缩图及前沿距离按改变后的几何重新构建；不涉及运行途中未知障碍、感知扰动或在线重规划。", "", f"共同完成的配对任务为 {len(common)} 项。"]
    if time_available:
        lines.append(f"在每个种子的共同完成任务上分别平均，再种子等权，干净/删梁用时为 {times['clean_mean_seed_equal']:.6f} / {times['disturbed_mean_seed_equal']:.6f} 仿真秒。删梁后工作量减少，该时间差不能解释为固定工作量下的效率提升。")
    lines += ["", "该验证反映冻结策略对四种预先定义局部几何变化的响应，不代表随机故障总体、不可达目标清扫或实机验证。全部失败与600动作上限均保留。详见 protocol.json、evaluation_records.json、summary.json 和独立重放 audit.json。", ""]
    (HERE / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"overall": overall, "paired_outcomes": result["paired_outcomes"], "common_times": times}, ensure_ascii=False), flush=True)


def audit():
    from train_multimap import TaskPool
    from valve_rl.tasks import _read_grid

    protocol = read(HERE / "protocol.json")
    verify_frozen(protocol)
    archived = read(HERE / "evaluation_records.json")
    if archived["protocol_sha256"] != digest(HERE / "protocol.json"):
        raise ValueError("Archived evaluation has a different protocol")
    for selection in protocol["selections"]:
        name = selection["map"]
        clean_folder, disturbed_folder = (HERE / f"maps_{arm}/maps/{name}" for arm in ARMS)
        clean = _read_grid(clean_folder / "map.json")
        altered, expected = select_deletion(clean, selection["starts"])
        assert expected["edge_id"] == selection["edge_id"]
        assert np.array_equal(altered, _read_grid(disturbed_folder / "map.json"))
        assert filter_areas(read(clean_folder / "areas.json"), selection["removed_surface_ids"]) == read(disturbed_folder / "areas.json")
    pools = {arm: TaskPool(HERE / f"maps_{arm}", "test", feature_mode=FEATURE_MODE) for arm in ARMS}
    records = archived["records"]
    identities = set()
    for row in records:
        identity = (row["seed"], row["map"], row["start_index"], row["template"], row["arm"])
        assert identity not in identities
        identities.add(identity)
        assert row["checkpoint_sha256"] == protocol["checkpoints"][str(row["seed"])]["sha256"]
        assert row["paired_rng_seed"] == rng_seed(row["seed"], protocol["map_order"].index(row["map"]), row["start_index"], protocol["templates"].index(row["template"]))
        env, _ = pools[row["arm"]].get(row["map"], row["start_index"], row["template"])
        last_new = 0
        for edge_id in row["route"]:
            action = env.action_for_edge(edge_id)
            assert env.action_mask()[action] and not env.done
            _, _, _, _, info = env.step(action)
            if info["newly_covered"]:
                last_new = env.steps
        fresh = env.summary()
        assert fresh["success"] == row["success"] and fresh["steps"] == row["steps"]
        assert set(fresh["covered"]) == set(row["covered"]) and fresh["route"] == row["route"]
        assert last_new == row["last_new_action"] and env.done
        for key in ("coverage", "elapsed", "distance", "moving", "cleaning", "overlap", "node_time", "repeated_area"):
            assert abs(fresh[key]-row[key]) < 1e-7, (identity, key)
    expected = {(seed, name, si, template, arm) for seed in SEEDS for name in protocol["map_order"] for si in protocol["start_indices"] for template in protocol["templates"] for arm in ARMS}
    assert identities == expected and len(records) == 96
    verify_frozen(protocol)
    result = dict(passed=True, protocol_sha256=digest(HERE / "protocol.json"),
                  evaluation_sha256=digest(HERE / "evaluation_records.json"),
                  routes_replayed=len(records), route_actions_replayed=sum(len(row["route"]) for row in records),
                  geometry_selection_recomputed=True, area_filter_exact=True, original_files_unchanged=True,
                  original_files_checked=len(protocol["original_file_hashes"]),
                  no_duplicate_or_missing_evaluations=True, source_code_or_model_mutations=0)
    write(HERE / "audit.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "evaluate", "audit"))
    arguments = parser.parse_args()
    {"prepare": prepare, "evaluate": evaluate, "audit": audit}[arguments.mode]()
