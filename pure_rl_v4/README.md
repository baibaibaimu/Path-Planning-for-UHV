# `pure_rl_v4`: Node-Level Pure-RL & Multi-Hall Generalization

Code, map suites, CAD area templates, 3-seed checkpoints, and figure-generation scripts for:

> **Path Planning for a Valve Hall Steelwork Cleaning Robot Using a Node-Level Policy**  
> Xuan Du*, Guanzheng Wang, and Xuxu Wang

## Directory Overview

| Path | Contents |
| :--- | :--- |
| `phase1_edge_rl/` | 27-D candidate-edge features (`rich_features.py`), Masked Dueling Double DQN (`dueling_edge_dqn.py`), `prototype_354` trainer (`train_prototype.py`), unit tests (`test_phase1.py`) |
| `phase2_multimap_rl/` | Multi-hall trainer (`train_multimap_v2.py`) and Held-Out Regression / Stress evaluation script (`eval_multimap_v2.py`) |
| `04-算法设计与实现/` | Core `valve_rl` environment, branch-free beam compression, time-aligned PBRS reward shaping, trajectory refinement, and heuristic planners |
| `06-论文写作/` | `prototype_354` CAD `area_templates.json`, `cad_field_measured_summary.json`, offline directed MILP solver (`solve_directed_route.py`), and synthetic/regression/stress map suites |
| `runs/` | Released 3-seed checkpoints and evaluation records (`phase1_final/`, `run1a_v2_pure_rl/`, `phase2_v2/`) |
| `scripts/` | Paper figure & CSV table generator (`generate_paper_figures.py`) |
| `plotting_matlab/` | Exported CSV tables (`data/*.csv`) and MATLAB reproduction scripts (`plot_fig10_prototype.m`, `plot_fig12_multihall.m`) |

## Reproduction Commands

Run from `pure_rl_v4/`:

```powershell
# 1. Unit and integration checks
python phase1_edge_rl/test_phase1.py

# 2. Single-hall pure-RL + OT-TD training (3 seeds, 60,000 steps)
python phase1_edge_rl/train_prototype.py --out runs/repro_phase1 --seeds 101 202 303 --steps 60000 --eval-every 5000 --self-refine --device cpu

# 3. Pure-RL ablation without self-refinement or margin loss (seed 101)
python phase1_edge_rl/train_prototype.py --out runs/repro_pure_ablation --seeds 101 --steps 60000 --eval-every 5000 --margin-max 0 --device cpu

# 4. Multi-hall training (3 seeds, 100,000 steps)
python phase2_multimap_rl/train_multimap_v2.py --out runs/repro_phase2 --seeds 101 202 303 --steps 100000 --validate-every 10000 --device cpu

# 5. Multi-hall evaluation on Held-Out Regression and Stress suites
python phase2_multimap_rl/eval_multimap_v2.py --run-dir runs/phase2_v2 --seeds 101 202 303 --tag repro

# 6. Regenerate Figures 10 & 12 and export CSV tables
python scripts/generate_paper_figures.py
```
