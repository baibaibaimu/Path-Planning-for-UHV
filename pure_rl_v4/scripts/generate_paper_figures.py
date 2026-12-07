"""Generate Figures 10 and 12 and export plotting CSV data."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT_DIR = ROOT / "outputs" / "figures"
CSV_DIR = ROOT / "plotting_matlab" / "data"
PREVIEW_DIR = ROOT / "outputs" / "previews"

# Plot colors
C_CHARCOAL = "#222222"
C_STEEL = "#2B5B84"
C_SAGE = "#4A7C59"
C_BRICK = "#A64B2A"
C_OCHRE = "#B07D2B"
C_SLATE = "#6E7781"
C_SILVER = "#B8C0C8"
C_SHADE = "#F4F6F8"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.2,
            "axes.titlesize": 8.6,
            "axes.titleweight": "normal",
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "xtick.minor.size": 1.8,
            "ytick.minor.size": 1.8,
            "legend.fontsize": 7.0,
            "legend.fancybox": False,
            "legend.edgecolor": "#888888",
            "legend.framealpha": 0.95,
            "axes.linewidth": 0.7,
            "grid.linewidth": 0.4,
            "grid.linestyle": ":",
            "grid.alpha": 0.35,
            "hatch.linewidth": 0.45,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def write_csv(filename: str, fieldnames: list[str], rows: list[dict]) -> None:
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    path = CSV_DIR / filename
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {path}")


def save_fig(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / f"{name}.pdf"
    png_path = PREVIEW_DIR / f"{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_path} and preview {png_path}")


def make_phase1_figure() -> None:
    """Figure 10: Prototype learning convergence & single-hall benchmark."""
    comp = read_json(RUNS / "phase1_final" / "comparison_summary.json")
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # Export Panel (a) CSV
    csv_a_rows = []
    series_specs = [
        ("seed_101", RUNS / "phase1_final" / "seed_101" / "eval.jsonl"),
        ("seed_202", RUNS / "phase1_final" / "seed_202" / "eval.jsonl"),
        ("seed_303", RUNS / "phase1_final" / "seed_303" / "eval.jsonl"),
        ("pure_rl_no_self_refine_seed_101", RUNS / "run1a_v2_pure_rl" / "seed_101" / "eval.jsonl"),
    ]
    for sname, spath in series_specs:
        for r in read_jsonl(spath):
            csv_a_rows.append(
                dict(
                    series=sname,
                    interactions=r["interactions"],
                    margin_weight=r.get("margin_weight", 0.0),
                    successes=r["successes"],
                    trials=r["trials"],
                    mean_completion_time_s="" if r["mean_elapsed"] is None else round(r["mean_elapsed"], 4),
                    mean_steps=r["mean_steps"],
                )
            )
    write_csv(
        "fig10a_prototype_learning.csv",
        ["series", "interactions", "margin_weight", "successes", "trials", "mean_completion_time_s", "mean_steps"],
        csv_a_rows,
    )

    # Panel (a)
    ax1.axvspan(36, 60, color=C_SHADE, zorder=0)
    ax1.axvline(36, color="#666666", linestyle="--", linewidth=0.75)
    ax1.text(48.0, 2240, r"Margin-free OT-TD ($\lambda_m = 0$)", ha="center", va="center", fontsize=6.6, color="#333333")

    milp_t = comp["references"]["milp_offline_oracle"]["mean_elapsed"]
    near_t = comp["references"]["baselines"]["nearest"]["mean_elapsed"]
    astar_t = comp["references"]["baselines"]["astar_coverage"]["mean_elapsed"]
    ax1.axhline(milp_t, color=C_CHARCOAL, linestyle="--", linewidth=0.95, label=f"Offline MILP ref. ({milp_t:.2f} s)")
    ax1.axhline(near_t, color=C_SLATE, linestyle="-.", linewidth=0.85, label=f"Nearest-neighbor ({near_t:.2f} s)")
    ax1.axhline(astar_t, color="#999999", linestyle=":", linewidth=0.95, label=f"A* coverage ({astar_t:.2f} s)")

    seed_styles = [
        (101, C_STEEL, "o", "-", "Proposed (seed 101)"),
        (202, C_OCHRE, "s", "-", "Proposed (seed 202)"),
        (303, C_SAGE, "^", "-", "Proposed (seed 303)"),
    ]
    for seed, col, marker, ls, label in seed_styles:
        rows = read_jsonl(RUNS / "phase1_final" / f"seed_{seed}" / "eval.jsonl")
        full = [r for r in rows if r["successes"] == r["trials"] and r["mean_elapsed"] is not None]
        ax1.plot(
            [r["interactions"] / 1000.0 for r in full],
            [r["mean_elapsed"] for r in full],
            color=col, linestyle=ls, marker=marker, markersize=3.8, linewidth=1.25, label=label, zorder=4,
        )

    ab_rows = read_jsonl(RUNS / "run1a_v2_pure_rl" / "seed_101" / "eval.jsonl")
    ab_full = [r for r in ab_rows if r["successes"] == r["trials"] and r["mean_elapsed"] is not None]
    ax1.plot(
        [r["interactions"] / 1000.0 for r in ab_full],
        [r["mean_elapsed"] for r in ab_full],
        color=C_BRICK, linestyle="--", marker="D", markersize=3.0, linewidth=1.05,
        label="Pure-RL w/o self-refine (seed 101)", zorder=3,
    )

    ax1.annotate(
        "Seed 303 (854.22 s)",
        xy=(40.0, 854.22),
        xytext=(30.0, 1880),
        fontsize=6.9,
        color=C_CHARCOAL,
        arrowprops=dict(arrowstyle="-|>", color=C_CHARCOAL, lw=0.75, shrinkA=2, shrinkB=3),
        zorder=5,
    )

    ax1.set_title("(a) Prototype Training Convergence (Full Coverage)")
    ax1.set_xlabel(r"Environment interactions ($\times 10^3$)")
    ax1.set_ylabel("Greedy mean completion time (s)")
    ax1.set_xlim(12, 62)
    ax1.set_ylim(700, 3850)
    ax1.grid(True, axis="both")
    ax1.legend(loc="upper right", frameon=True, ncol=1, handlelength=1.8, borderpad=0.3, labelspacing=0.22, fontsize=6.6)

    # Panel (b)
    pure_ab_t = read_json(RUNS / "run1a_v2_pure_rl" / "seed_101" / "summary.json")["final_primary"]["mean_elapsed"]
    labels = [
        "Offline MILP ref.",
        "Proposed RL (best 3-seed)",
        "Proposed RL (final 3-seed)",
        "Nearest-neighbor",
        "A* coverage",
        "Pure-RL w/o self-refine",
        "Time-greedy",
        "DFS coverage",
        "Baseline EdgeDQN",
    ]
    vals = [
        milp_t,
        comp["phase1_acceptance"]["phase1_best_3seed_mean"],
        comp["phase1_acceptance"]["phase1_final_3seed_mean"],
        near_t,
        astar_t,
        pure_ab_t,
        comp["references"]["baselines"]["time_greedy"]["mean_elapsed"],
        comp["references"]["baselines"]["dfs"]["mean_elapsed"],
        comp["references"]["archived_v2_edge_dqn"]["mean_elapsed"],
    ]
    cols = [C_CHARCOAL, C_STEEL, C_SAGE, C_SLATE, C_SLATE, C_OCHRE, C_SLATE, C_SILVER, C_BRICK]
    hatches = ["", "", "", "//", "..", "", "xx", "", ""]

    best_seeds = [comp["per_seed"][str(s)]["best_mean"] for s in (101, 202, 303)]
    final_seeds = [comp["per_seed"][str(s)]["final_mean"] for s in (101, 202, 303)]

    csv_b_rows = []
    for lbl, val in zip(labels, vals):
        s_str = ""
        if lbl == "Proposed RL (best 3-seed)":
            s_str = ";".join(f"{x:.2f}" for x in best_seeds)
        elif lbl == "Proposed RL (final 3-seed)":
            s_str = ";".join(f"{x:.2f}" for x in final_seeds)
        csv_b_rows.append(dict(method=lbl, mean_completion_time_s=round(val, 4), individual_seeds=s_str))
    write_csv("fig10b_prototype_comparison.csv", ["method", "mean_completion_time_s", "individual_seeds"], csv_b_rows)

    y_pos = np.arange(len(labels))
    for i, (v, c, h) in enumerate(zip(vals, cols, hatches)):
        ax2.barh(y_pos[i], v, height=0.60, color=c, edgecolor=C_CHARCOAL, linewidth=0.55, hatch=h)

    ax2.scatter(best_seeds, [1] * 3, color="white", edgecolor=C_CHARCOAL, linewidth=0.75, s=16, zorder=5, label="Individual seeds")
    ax2.scatter(final_seeds, [2] * 3, color="white", edgecolor=C_CHARCOAL, linewidth=0.75, s=16, zorder=5)

    for i, v in enumerate(vals):
        x_txt = v + 45
        if i == 1:
            x_txt = max(best_seeds) + 55
        elif i == 2:
            x_txt = max(final_seeds) + 55
        ax2.text(x_txt, i, f"{v:.1f}", va="center", ha="left", fontsize=7.0)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=7.3)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 2650)
    ax2.set_xlabel("Mean completion time (s)")
    ax2.set_title("(b) Single-Hall Planner Comparison")
    ax2.grid(True, axis="x")
    ax2.legend(loc="upper right", frameon=True, borderpad=0.28, fontsize=6.7)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig_phase1_learning")


def make_multimap_figure() -> None:
    """Figure 12: Multi-hall regression, independent stress, and wall-clock speed."""
    p2 = read_json(RUNS / "phase2_v2" / "phase2_final_summary.json")
    cache = read_json(RUNS / "phase2_v2" / "baselines_cache.json")

    fig = plt.figure(figsize=(7.2, 5.15))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.0], hspace=0.40, wspace=0.26)
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])

    # Panel (a)
    reg_order = [
        ("test_00", 92, "test_00\n(92)"),
        ("test_01", 173, "test_01\n(173)"),
        ("test_02", 330, "test_02\n(330)"),
        ("prototype_354", 354, "proto_354\n(354)"),
        ("test_03", 382, "test_03\n(382)"),
        ("expanded_799", 799, "exp_799\n(799)"),
        ("expanded_815", 815, "exp_815\n(815)"),
        ("expanded_891", 891, "exp_891\n(891)"),
        ("irregular_966", 966, "irreg_966\n(966)"),
    ]
    by_map_base = {}
    for m in ("nearest", "astar_coverage", "time_greedy"):
        grp = defaultdict(list)
        for r in cache["regression"][m]:
            grp[r["map"]].append(r["completion_time"])
        by_map_base[m] = {k: mean(v) for k, v in grp.items()}

    sel_reg = [p2["selected_model"]["regression_by_map"][k]["mean_completion_time"] for k, _, _ in reg_order]
    near_reg = [by_map_base["nearest"][k] for k, _, _ in reg_order]
    astar_reg = [by_map_base["astar_coverage"][k] for k, _, _ in reg_order]
    tg_reg = [by_map_base["time_greedy"][k] for k, _, _ in reg_order]

    write_csv(
        "fig12a_regression_by_map.csv",
        ["map", "cells", "proposed_selected_s", "nearest_s", "astar_coverage_s", "time_greedy_s"],
        [
            dict(
                map=k, cells=c,
                proposed_selected_s=round(a, 4),
                nearest_s=round(b, 4),
                astar_coverage_s=round(d, 4),
                time_greedy_s=round(e, 4),
            )
            for (k, c, _), a, b, d, e in zip(reg_order, sel_reg, near_reg, astar_reg, tg_reg)
        ],
    )

    x = np.arange(len(reg_order))
    w = 0.20
    ax1.bar(x - 1.5 * w, sel_reg, width=w, color=C_STEEL, edgecolor=C_CHARCOAL, linewidth=0.45, label="Proposed RL (selected)")
    ax1.bar(x - 0.5 * w, near_reg, width=w, color=C_SAGE, edgecolor=C_CHARCOAL, linewidth=0.45, hatch="///", label="Nearest-neighbor")
    ax1.bar(x + 0.5 * w, astar_reg, width=w, color=C_SILVER, edgecolor=C_CHARCOAL, linewidth=0.45, hatch="...", label="A* coverage")
    ax1.bar(x + 1.5 * w, tg_reg, width=w, color=C_BRICK, edgecolor=C_CHARCOAL, linewidth=0.45, hatch="xxx", label="Time-greedy")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, _, lbl in reg_order], fontsize=7.2)
    ax1.set_ylabel("Mean completion time (s)")
    ax1.set_title("(a) Held-Out Regression Maps (Mean: 1,607.69 s vs. 1,811.66–1,973.22 s)")
    ax1.set_ylim(0, 4550)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", ncol=4, frameon=True, handlelength=1.5, columnspacing=1.0, fontsize=6.9)

    # Panel (b)
    stress_order = [
        ("stress_bridge_two", 672, "bridge_2\n(672)"),
        ("stress_sparse_cross", 713, "sparse_X\n(713)"),
        ("stress_area_hotspot", 787, "hotspot\n(787)"),
        ("stress_bridge_three", 835, "bridge_3\n(835)"),
    ]
    by_stress_base = {}
    for m in ("nearest", "astar_coverage", "time_greedy"):
        grp = defaultdict(list)
        for r in cache["stress"][m]:
            grp[r["map"]].append(r["completion_time"])
        by_stress_base[m] = {k: mean(v) for k, v in grp.items()}

    sel_st = [p2["selected_model"]["stress_by_map_32"][k]["mean_completion_time"] for k, _, _ in stress_order]
    near_st = [by_stress_base["nearest"][k] for k, _, _ in stress_order]
    astar_st = [by_stress_base["astar_coverage"][k] for k, _, _ in stress_order]
    tg_st = [by_stress_base["time_greedy"][k] for k, _, _ in stress_order]

    write_csv(
        "fig12b_stress_by_map.csv",
        ["map", "cells", "proposed_selected_s", "nearest_s", "astar_coverage_s", "time_greedy_s"],
        [
            dict(
                map=k, cells=c,
                proposed_selected_s=round(a, 4),
                nearest_s=round(b, 4),
                astar_coverage_s=round(d, 4),
                time_greedy_s=round(e, 4),
            )
            for (k, c, _), a, b, d, e in zip(stress_order, sel_st, near_st, astar_st, tg_st)
        ],
    )

    xs = np.arange(len(stress_order))
    ws = 0.20
    ax2.bar(xs - 1.5 * ws, sel_st, width=ws, color=C_STEEL, edgecolor=C_CHARCOAL, linewidth=0.45)
    ax2.bar(xs - 0.5 * ws, near_st, width=ws, color=C_SAGE, edgecolor=C_CHARCOAL, linewidth=0.45, hatch="///")
    ax2.bar(xs + 0.5 * ws, astar_st, width=ws, color=C_SILVER, edgecolor=C_CHARCOAL, linewidth=0.45, hatch="...")
    ax2.bar(xs + 1.5 * ws, tg_st, width=ws, color=C_BRICK, edgecolor=C_CHARCOAL, linewidth=0.45, hatch="xxx")

    ax2.text(
        0.5, 0.94,
        "STRESS16 paired win rate: 48/48 (100%)",
        transform=ax2.transAxes, ha="center", va="top", fontsize=6.9, color=C_CHARCOAL,
    )
    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for _, _, lbl in stress_order], fontsize=7.1)
    ax2.set_ylabel("Mean completion time (s)")
    ax2.set_title("(b) Independent Stress Maps (672–835 cells)")
    ax2.set_ylim(0, 4600)
    ax2.grid(True, axis="y")

    # Panel (c)
    pts = [
        ("Reg-198", "Proposed (sel.)", p2["selected_model"]["regression_all"]["mean_wall_seconds"], p2["selected_model"]["regression_all"]["mean_completion_time"], "o", C_STEEL, 1.18, -70, "left"),
        ("Reg-198", "Proposed (final)", p2["final_model"]["regression_all"]["mean_wall_seconds"], p2["final_model"]["regression_all"]["mean_completion_time"], "s", C_SAGE, 1.18, 25, "left"),
        ("Reg-198", "A* (Reg)", p2["baselines"]["regression"]["astar_coverage"]["mean_wall_seconds"], p2["baselines"]["regression"]["astar_coverage"]["mean_completion_time"], "^", C_OCHRE, 0.92, 145, "center"),
        ("Reg-198", "Time-greedy (Reg)", p2["baselines"]["regression"]["time_greedy"]["mean_wall_seconds"], p2["baselines"]["regression"]["time_greedy"]["mean_completion_time"], "D", C_BRICK, 0.85, 145, "center"),
        ("Reg-198", "Nearest (Reg)", p2["baselines"]["regression"]["nearest"]["mean_wall_seconds"], p2["baselines"]["regression"]["nearest"]["mean_completion_time"], "v", C_SLATE, 0.78, -145, "center"),
        ("Stress-16", "Proposed (sel., St16)", p2["selected_model"]["stress_online16"]["mean_wall_seconds"], p2["selected_model"]["stress_online16"]["mean_completion_time"], "o", C_STEEL, 1.0, -170, "center"),
        ("Stress-16", "A* (St16)", p2["baselines"]["stress_online16"]["astar_coverage"]["mean_wall_seconds"], p2["baselines"]["stress_online16"]["astar_coverage"]["mean_completion_time"], "^", C_OCHRE, 1.0, 145, "center"),
        ("Stress-16", "Time-greedy (St16)", p2["baselines"]["stress_online16"]["time_greedy"]["mean_wall_seconds"], p2["baselines"]["stress_online16"]["time_greedy"]["mean_completion_time"], "D", C_BRICK, 0.95, 145, "center"),
        ("Stress-16", "Nearest (St16)", p2["baselines"]["stress_online16"]["nearest"]["mean_wall_seconds"], p2["baselines"]["stress_online16"]["nearest"]["mean_completion_time"], "v", C_SLATE, 0.92, -165, "center"),
    ]
    write_csv(
        "fig12c_speed_vs_time.csv",
        ["suite", "label", "cpu_wall_s_per_ep", "mean_completion_time_s"],
        [
            dict(
                suite=suite, label=lbl,
                cpu_wall_s_per_ep=round(wx, 5),
                mean_completion_time_s=round(ty, 4),
            )
            for suite, lbl, wx, ty, _, _, _, _, _ in pts
        ],
    )

    for suite, lbl, wx, ty, mk, col, mx, my, ha in pts:
        fill = col if suite == "Reg-198" else "none"
        ax3.scatter(wx, ty, marker=mk, s=42, facecolors=fill, edgecolors=col, linewidths=1.15, zorder=4)
        ax3.text(wx * mx, ty + my, lbl, fontsize=6.3, color=C_CHARCOAL, va="center", ha=ha)

    ax3.set_xscale("log")
    ax3.set_xlim(0.06, 30)
    ax3.set_ylim(1320, 3920)
    ax3.set_xlabel("CPU planning wall-clock time (s/ep, log)")
    ax3.set_ylabel("Mean completion time (s)")
    ax3.set_title("(c) Planning Speed vs. Route Time")
    ax3.grid(True, which="major")
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_STEEL, markeredgecolor=C_STEEL, markersize=5.2, label="Held-out Reg. (filled)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor=C_STEEL, markeredgewidth=1.15, markersize=5.2, label="Stress-16 (hollow)"),
    ]
    ax3.legend(handles=legend_handles, loc="center right", bbox_to_anchor=(0.98, 0.50), frameon=True, fontsize=6.5, borderpad=0.25)

    save_fig(fig, "fig_multimap_generalization")


def main() -> None:
    setup_style()
    make_phase1_figure()
    make_multimap_figure()


if __name__ == "__main__":
    main()
