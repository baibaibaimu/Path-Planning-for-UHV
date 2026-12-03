"""Evaluate Phase 2 multi-map models across regression, stress, and disturbance suites."""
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
MULTI = (
    ROOT
    / "06-论文写作"
    / "2026-11-10-小论文实验验证"
    / "实验记录"
    / "多梁网纯强化学习_20261126"
)
V2_SUITE = MULTI / "stability_v2"
STRESS_SUITE = V2_SUITE / "heldout_stress"
DISTURB_SOURCE = MULTI / "distance_v4_20261127" / "heldout_distance"
DISTURB_ARCHIVE = MULTI / "rl_evidence_20261128" / "disturbance"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))
if str(MULTI) not in sys.path:
    sys.path.insert(0, str(MULTI))

from phase1_edge_rl.dueling_edge_dqn import DuelingEdgeValueNetwork
from phase2_multimap_rl.train_multimap_v2 import (
    MultiMapPool,
    evaluate_pool,
    read_json,
    summarize_rows,
)
from rl_evidence_20261128.disturbance.run_disturbance import filter_areas, select_deletion
from train_multimap import put_map
from valve_rl.baselines import run_baseline
from valve_rl.storage import write_json
from valve_rl.tasks import _read_grid

BASELINE_METHODS = ("astar_coverage", "nearest", "time_greedy")


def ensure_disturbance_suite(run_dir: Path) -> tuple[Path, Path]:
    """Build exact clean/disturbed suites inside run_dir without touching archived dirs."""
    clean_dir = run_dir / "disturbance_suite" / "maps_clean"
    dist_dir = run_dir / "disturbance_suite" / "maps_disturbed"
    if (clean_dir / "suite.json").is_file() and (dist_dir / "suite.json").is_file():
        return clean_dir, dist_dir
    source_suite = read_json(DISTURB_SOURCE / "suite.json")
    archived_proto = read_json(DISTURB_ARCHIVE / "protocol.json")
    suites = {"clean": [], "disturbed": []}
    for idx, src in enumerate(source_suite):
        starts = src["starts"][:2]
        orig = _read_grid(DISTURB_SOURCE / src["raster"])
        changed, sel = select_deletion(orig, starts)
        expected_sel = archived_proto["selections"][idx]
        if sel["edge_id"] != expected_sel["edge_id"] or sel["removed_cells"] != expected_sel["removed_cells"]:
            raise ValueError(f"Disturbance selection mismatch on {src['map']}")
        areas = read_json(DISTURB_SOURCE / src["areas"])
        filtered = filter_areas(areas, sel["removed_surface_ids"])
        for arm, base_dir, grid, payload in (
            ("clean", clean_dir, orig, areas),
            ("disturbed", dist_dir, changed, filtered),
        ):
            folder = base_dir / "maps" / src["map"]
            folder.mkdir(parents=True, exist_ok=True)
            raster_path, area_path = folder / "map.json", folder / "areas.json"
            write_json(raster_path, {"grid": grid.tolist()})
            write_json(area_path, payload)
            suites[arm].append(put_map(base_dir, src["map"], "test", starts, raster_path, area_path, ENGINE))
    write_json(clean_dir / "suite.json", suites["clean"])
    write_json(dist_dir / "suite.json", suites["disturbed"])
    return clean_dir, dist_dir


def evaluate_baselines_for_pool(pool: MultiMapPool, *, max_starts: int | None = None):
    results = {}
    for method in BASELINE_METHODS:
        rows = []
        for map_name, si, template in pool.specs(max_starts=max_starts):
            task, env, _ = pool.get(map_name, si, template)
            res = run_baseline(env, method)
            rows.append(
                dict(
                    map=map_name,
                    start_index=si,
                    start=task.metadata["start_rc"],
                    template=template,
                    task_id=task.task_id,
                    success=bool(res["success"]),
                    area_coverage=float(res["coverage"]),
                    covered_cells=len(res["covered"]),
                    target_cells=pool.maps[map_name]["target_cells"],
                    steps=int(res["steps"]),
                    elapsed=float(res["elapsed"]),
                    completion_time=float(res["elapsed"]) if res["success"] else None,
                    repeated_area=float(res["repeated_area"]),
                    wall_seconds=float(res["wall_seconds"]),
                )
            )
        results[method] = rows
    return results


def load_or_run_baselines(cache_path: Path, clean_dir: Path, dist_dir: Path):
    if cache_path.is_file():
        return read_json(cache_path)
    t0 = perf_counter()
    reg_pool = MultiMapPool(V2_SUITE, "test")
    stress_pool = MultiMapPool(STRESS_SUITE, "test")
    clean_pool = MultiMapPool(clean_dir, "test")
    dist_pool = MultiMapPool(dist_dir, "test")
    payload = dict(
        regression=evaluate_baselines_for_pool(reg_pool),
        stress=evaluate_baselines_for_pool(stress_pool),
        disturbance_clean=evaluate_baselines_for_pool(clean_pool, max_starts=2),
        disturbance_disturbed=evaluate_baselines_for_pool(dist_pool, max_starts=2),
        wall_seconds=round(perf_counter() - t0, 2),
    )
    write_json(cache_path, payload)
    return payload


def summarize_paired_subset(rl_rows, ref_rows):
    ref_map = {(r["map"], r["start_index"], r["template"]): r for r in ref_rows}
    both = []
    for r in rl_rows:
        key = (r["map"], r["start_index"], r["template"])
        ref = ref_map[key]
        if r["success"] and ref["success"]:
            both.append((r, ref))
    return dict(
        pairs=len(rl_rows),
        rl_success=sum(r["success"] for r in rl_rows),
        ref_success=sum(ref_map[(r["map"], r["start_index"], r["template"])]["success"] for r in rl_rows),
        both_complete=len(both),
        paired_rl_time=mean(a["completion_time"] for a, _ in both) if both else None,
        paired_ref_time=mean(b["completion_time"] for _, b in both) if both else None,
        rl_faster_count=sum(a["completion_time"] < b["completion_time"] for a, b in both),
        paired_rl_wall=mean(a["wall_seconds"] for a, _ in both) if both else None,
        paired_ref_wall=mean(b["wall_seconds"] for _, b in both) if both else None,
    )


def summarize_disturbance(clean_rows, dist_rows, seeds):
    clean_map = {(r["seed"], r["map"], r["start_index"], r["template"]): r for r in clean_rows}
    dist_map = {(r["seed"], r["map"], r["start_index"], r["template"]): r for r in dist_rows}
    outcomes = Counter()
    common_by_seed = {s: [] for s in seeds}
    for key, c_row in clean_map.items():
        d_row = dist_map[key]
        if c_row["success"] and d_row["success"]:
            outcomes["both_success"] += 1
            common_by_seed[key[0]].append((c_row["completion_time"], d_row["completion_time"]))
        elif c_row["success"]:
            outcomes["clean_success_disturbed_failure"] += 1
        elif d_row["success"]:
            outcomes["clean_failure_disturbed_success"] += 1
        else:
            outcomes["both_failure"] += 1
    seed_clean = [mean(x[0] for x in v) for v in common_by_seed.values() if v]
    seed_dist = [mean(x[1] for x in v) for v in common_by_seed.values() if v]
    return dict(
        clean=summarize_rows(clean_rows),
        disturbed=summarize_rows(dist_rows),
        paired_outcomes=dict(outcomes),
        common_pairs=sum(len(v) for v in common_by_seed.values()),
        clean_common_mean_seed_equal=mean(seed_clean) if len(seed_clean) == len(seeds) else None,
        disturbed_common_mean_seed_equal=mean(seed_dist) if len(seed_dist) == len(seeds) else None,
    )


def evaluate_models(run_dir: Path, seeds: list[int], ckpt_name: str, baselines: dict, clean_dir: Path, dist_dir: Path):
    reg_pool = MultiMapPool(V2_SUITE, "test")
    stress_pool = MultiMapPool(STRESS_SUITE, "test")
    clean_pool = MultiMapPool(clean_dir, "test")
    dist_pool = MultiMapPool(dist_dir, "test")

    reg_all, stress_all, clean_all, dist_all = [], [], [], []
    for seed in seeds:
        ckpt = torch.load(run_dir / f"seed_{seed}" / ckpt_name, map_location="cpu", weights_only=True)
        model = DuelingEdgeValueNetwork(ckpt["feature_count"], hidden=ckpt["hidden"]).eval()
        model.load_state_dict(ckpt["weights"], strict=True)

        for target, pool, max_s in (
            (reg_all, reg_pool, None),
            (stress_all, stress_pool, None),
            (clean_all, clean_pool, 2),
            (dist_all, dist_pool, 2),
        ):
            rows = evaluate_pool(pool, model, seed, max_starts=max_s, device="cpu")
            for r in rows:
                r["seed"] = seed
                r["checkpoint"] = ckpt_name
                r["trained_interactions"] = ckpt["interaction"]
            target.extend(rows)

    stress_online16 = [r for r in stress_all if r["start_index"] < 2]
    reg_proto = [r for r in reg_all if r["map"] == "prototype_354"]

    reg_by_map = {}
    for map_name in reg_pool.maps:
        rows = [r for r in reg_all if r["map"] == map_name]
        reg_by_map[map_name] = summarize_rows(rows)

    stress_by_map = {}
    for map_name in stress_pool.maps:
        rows = [r for r in stress_all if r["map"] == map_name]
        stress_by_map[map_name] = summarize_rows(rows)

    return dict(
        checkpoint=ckpt_name,
        seeds=seeds,
        regression_all=summarize_rows(reg_all),
        regression_prototype_354=summarize_rows(reg_proto),
        regression_by_map=reg_by_map,
        stress_all_32=summarize_rows(stress_all),
        stress_by_map_32=stress_by_map,
        stress_online16=summarize_rows(stress_online16),
        stress_online16_paired_vs={
            m: summarize_paired_subset(stress_online16, baselines["stress"][m])
            for m in BASELINE_METHODS
        } if baselines is not None else None,
        regression_paired_vs={
            m: summarize_paired_subset(reg_all, baselines["regression"][m])
            for m in BASELINE_METHODS
        } if baselines is not None else None,
        disturbance=summarize_disturbance(clean_all, dist_all, seeds),
        raw_counts=dict(reg=len(reg_all), stress=len(stress_all), clean=len(clean_all), dist=len(dist_all)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101])
    parser.add_argument("--tag", type=str, default="eval")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--baselines-cache", type=Path, default=None)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    clean_dir, dist_dir = ensure_disturbance_suite(args.run_dir)
    cache_path = args.baselines_cache or (args.run_dir / "baselines_cache.json")
    fallback_cache = ROOT / "runs" / "phase2_final" / "baselines_cache.json"
    if not cache_path.is_file() and fallback_cache.is_file():
        cache_path = fallback_cache

    if args.skip_baselines and not cache_path.is_file():
        baselines = None
        baseline_summary = None
    else:
        baselines = load_or_run_baselines(cache_path, clean_dir, dist_dir)
        baseline_summary = {
            suite: {m: summarize_rows(baselines[suite][m]) for m in BASELINE_METHODS}
            for suite in ("regression", "stress", "disturbance_clean", "disturbance_disturbed")
        }
        baseline_summary["stress_online16"] = {
            m: summarize_rows([r for r in baselines["stress"][m] if r["start_index"] < 2])
            for m in BASELINE_METHODS
        }

    selected_res = evaluate_models(args.run_dir, args.seeds, "selected_model.pt", baselines, clean_dir, dist_dir)
    final_res = evaluate_models(args.run_dir, args.seeds, "final_model.pt", baselines, clean_dir, dist_dir)

    report = dict(
        seeds=args.seeds,
        selected_model=selected_res,
        final_model=final_res,
        baselines=baseline_summary,
        archived_v2_reference=dict(
            regression_198=dict(successes=196, trials=198, mean_area_coverage=0.99998, mean_completion_time=2215.19),
            regression_prototype_354=dict(successes=30, trials=30, mean_completion_time=1978.42),
            stress_32_96=dict(successes=89, trials=96, mean_area_coverage=0.9738, mean_completion_time=4170.81),
            stress_online16_48=dict(successes=46, trials=48, mean_area_coverage=0.9831, mean_completion_time=4370.36),
            disturbance_clean_48=dict(successes=43, trials=48, success_rate_pct=89.58),
            disturbance_disturbed_48=dict(successes=38, trials=48, success_rate_pct=79.17),
        ),
    )

    out_json = args.run_dir / f"phase2_{args.tag}_summary.json"
    write_json(out_json, report)

    csv_rows = []
    for label, res in (("phase2_selected", selected_res), ("phase2_final", final_res)):
        for suite_key, suite_name in (
            ("regression_all", "regression"),
            ("regression_prototype_354", "prototype_354"),
            ("stress_all_32", "stress_32"),
            ("stress_online16", "stress_online16"),
        ):
            st = res[suite_key]
            csv_rows.append(dict(method=label, suite=suite_name, **st))
        for arm in ("clean", "disturbed"):
            st = res["disturbance"][arm]
            csv_rows.append(dict(method=label, suite=f"disturbance_{arm}", **st))

    out_csv = args.run_dir / f"phase2_{args.tag}_summary.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    print("=== PHASE 2 EVALUATION SUMMARY ===", flush=True)
    for label, res in (("selected", selected_res), ("final", final_res)):
        print(
            f"[{label}] REG: {res['regression_all']['successes']}/{res['regression_all']['trials']} "
            f"t={res['regression_all']['mean_completion_time']:.2f}s | "
            f"PROTO: {res['regression_prototype_354']['successes']}/{res['regression_prototype_354']['trials']} "
            f"t={res['regression_prototype_354']['mean_completion_time']:.2f}s | "
            f"STRESS16: {res['stress_online16']['successes']}/{res['stress_online16']['trials']} "
            f"t={res['stress_online16']['mean_completion_time']:.2f}s | "
            f"STRESS32: {res['stress_all_32']['successes']}/{res['stress_all_32']['trials']} "
            f"t={res['stress_all_32']['mean_completion_time']:.2f}s | "
            f"DIST: clean={res['disturbance']['clean']['successes']}/{res['disturbance']['clean']['trials']} "
            f"dist={res['disturbance']['disturbed']['successes']}/{res['disturbance']['disturbed']['trials']}",
            flush=True,
        )
    if baseline_summary is not None:
        print("Baselines (STRESS16):", {m: (baseline_summary["stress_online16"][m]["successes"], round(baseline_summary["stress_online16"][m]["mean_completion_time"], 2)) for m in BASELINE_METHODS}, flush=True)
        print("Baselines (REG):", {m: (baseline_summary["regression"][m]["successes"], round(baseline_summary["regression"][m]["mean_completion_time"], 2)) for m in BASELINE_METHODS}, flush=True)
        print("Baselines (DIST):", {m: (baseline_summary["disturbance_clean"][m]["successes"], baseline_summary["disturbance_disturbed"][m]["successes"]) for m in BASELINE_METHODS}, flush=True)


if __name__ == "__main__":
    main()
