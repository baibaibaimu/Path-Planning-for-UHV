# Path Planning for a Valve Hall Steelwork Cleaning Robot Using a Node-Level Policy

Official code, map suites, CAD-derived area inputs, trained 3-seed checkpoints, and plotting scripts accompanying the manuscript submitted to *Robotica* (Cambridge University Press):

> **Path Planning for a Valve Hall Steelwork Cleaning Robot Using a Node-Level Policy**  
> Xuan Du*, Guanzheng Wang, and Xuxu Wang

---

## Repository Structure

```text
Path-Planning-for-UHV/
├── pure_rl_v4/                  # Main release: node-level pure-RL planner & multi-hall generalization
│   ├── phase1_edge_rl/          # 27-D candidate-edge features, Masked Dueling Double DQN, single-hall trainer & tests
│   ├── phase2_multimap_rl/      # Multi-hall trainer & held-out regression / stress evaluation scripts
│   ├── 04-算法设计与实现/         # Core beam-graph compression, physical timing, PER, and baseline planners (valve_rl)
│   ├── 06-论文写作/              # Prototype CAD area inputs, directed MILP solver, and synthetic/stress map suites
│   ├── runs/                    # Final 3-seed checkpoints & logs (phase1_final, run1a_v2_pure_rl, phase2_v2)
│   ├── scripts/                 # Python figure & CSV generator (generate_paper_figures.py)
│   └── plotting_matlab/         # Exported plotting CSV tables & MATLAB reproduction scripts
├── results/tables/              # Archived summary CSV tables from earlier node-based ablation runs
├── requirements.txt
└── README.md
```

---

## Key Results Summary

### 1. Single-Hall Prototype Benchmark (`prototype_354`, Normalized Simulation Units)
| Method | Tasks completed | Mean actions | Mean time (s) |
| :--- | :---: | :---: | :---: |
| Offline MILP reference (HiGHS 1.15.1) | 2/2 | 71.0 | 854.22 |
| **Proposed RL (seed 303, best)** | **2/2** | **71.0** | **854.22** |
| **Proposed RL (3-seed mean, best / final)** | **6/6** | **82.5 / 86.0** | **1,024.68 / 1,093.95** |
| Pure-RL w/o self-refinement (seed 101) | 2/2 | — | 1,339.26 |
| Nearest-neighbor coverage | 2/2 | 95.0 | 1,290.74 |
| $A^*$ coverage heuristic | 2/2 | 98.0 | 1,334.89 |
| Time-greedy coverage | 2/2 | 111.5 | 1,438.27 |
| Depth-first coverage | 2/2 | 148.0 | 2,033.72 |
| Baseline EdgeDQN (3-seed mean) | 6/6 | — | 2,084.05 |

### 2. CAD-Based Physical Operation Time (Field-Measured Prototype Parameters)
Evaluated on the SolidWorks prototype valve hall assembly using field-measured parameters: travel speed `v = 0.02 m/s`, cleaning rate `rho = 0.04 m²/s` (0.40 m brush sweeping at 0.10 m/s), parallel overlap `zeta = 0.5`, 90-degree junction turn `t_n = 140 s` (4 × 35 s), and direct reversing (`0 s`):

| Metric | Original 105-action route | 71-action optimized route |
| :--- | :---: | :---: |
| Travel distance (m) | 874.10 | 581.97 |
| Cumulative cleaning area (m²) | 3,257.79 | 2,009.97 |
| 90-degree turns (direct reversals) | 36 (14) | 22 (12) |
| Total physical operation time (s) | 110,265.54 (30.63 h) | **69,590.45 (19.33 h)** |

Total physical operation time decreases by **36.89%** (saving **11.30 h**). Detailed breakdown: [`cad_field_measured_summary.json`](pure_rl_v4/06-论文写作/2026-11-10-小论文实验验证/实验记录/面积栅格加权复算/cad_field_measured_summary.json).

### 3. Unseen Multi-Hall Generalization (3 Seeds)
- **Held-Out Regression Suite (9 unseen maps, 198 trials)**: **198/198 (100.0%)** completion, **1,607.69 s** mean time (`0.271 s` CPU/ep), outperforming nearest-neighbor (1,811.66 s), time-greedy (1,914.39 s), $A^*$ coverage (1,973.22 s), and Baseline EdgeDQN (2,215.19 s).
- **Independent Stress Suite (`STRESS16` / `STRESS32`, 4 maps, 672–835 cells)**: **48/48 (100.0%)** in **2,725.84 s** and **96/96 (100.0%)** in **2,726.85 s**, consistently outperforming all three heuristic baselines across **48/48** paired stress trials.

---

## Quick Start

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd pure_rl_v4

# Run Phase 1 unit & feature/network tests
..\.venv\Scripts\python.exe phase1_edge_rl	est_phase1.py

# Regenerate Figures 10 & 12 and CSV tables
..\.venv\Scripts\python.exe scripts\generate_paper_figures.py
```

See [`pure_rl_v4/README.md`](pure_rl_v4/README.md) for full training and evaluation commands.
