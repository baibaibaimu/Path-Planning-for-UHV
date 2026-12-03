# Pure-RL Node-Level Routing and Multi-Hall Generalization (`pure_rl_v4`)

Code, map suites, CAD-derived area templates, 3-seed checkpoints, and plotting scripts for the manuscript:

> **Path Planning for a Valve Hall Steelwork Cleaning Robot Using a Node-Level Policy**  
> Xuan Du\*, Guanzheng Wang, and Xuxu Wang

本目录包含节点级纯强化学习路径规划与多阀厅泛化实验的训练、评估代码及结果记录；仓库根目录保留早期节点示范学习归档版本。

## Directory Overview

| Path | Description |
| :--- | :--- |
| `phase1_edge_rl/` | 27-D candidate-edge features (`rich_features.py`), masked Dueling Double DQN (`dueling_edge_dqn.py`), and `prototype_354` training/evaluation (`train_prototype.py`) |
| `phase2_multimap_rl/` | Multi-hall training (`train_multimap_v2.py`) and held-out/stress suite evaluation (`eval_multimap_v2.py`) |
| `04-算法设计与实现/` | `valve_rl` environment, beam graph compression, reward shaping, trajectory refinement, and heuristic baselines |
| `06-论文写作/` | `prototype_354` CAD-derived `area_templates.json`, synthetic/regression/stress map suites (`stability_v2`), and directed MILP scripts |
| `runs/phase1_final/` | Single-hall 3-seed (`101, 202, 303`) checkpoints (`best_model.pt`, `final_model.pt`) and evaluation logs |
| `runs/run1a_v2_pure_rl/` | Pure-RL ablation without self-refinement (`seed_101`) |
| `runs/phase2_v2/` | Multi-hall 3-seed (`101, 202, 303`) checkpoints (`selected_model.pt`, `final_model.pt`) and summary tables (`phase2_final_summary.json`, `.csv`) |
| `scripts/` | Paper figure generator and CSV exporter (`generate_paper_figures.py`) |
| `plotting_matlab/` | Exported CSV tables (`data/*.csv`) and MATLAB scripts (`plot_fig10_prototype.m`, `plot_fig12_multihall.m`) |
| `run.py` / `requirements.txt` | Compatibility entry script and Python dependencies (`numpy`, `PyYAML`, `torch`, `highspy`) |

## Environment Setup

Python 3.12 (single-threaded CPU execution is set in the training and evaluation scripts):

```powershell
cd pure_rl_v4
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Experiments

Run from `pure_rl_v4/`:

```powershell
# Single-hall pure-RL + OT-TD training (3 seeds, 60,000 interactions)
.\.venv\Scripts\python.exe phase1_edge_rl\train_prototype.py --out runs\repro_phase1 --seeds 101 202 303 --steps 60000 --eval-every 5000 --self-refine --device cpu

# Pure-RL ablation without self-refinement or margin loss (seed 101)
.\.venv\Scripts\python.exe phase1_edge_rl\train_prototype.py --out runs\repro_pure_ablation --seeds 101 --steps 60000 --eval-every 5000 --margin-max 0 --device cpu

# Multi-hall training (3 seeds, 100,000 interactions)
.\.venv\Scripts\python.exe phase2_multimap_rl\train_multimap_v2.py --out runs\repro_phase2 --seeds 101 202 303 --steps 100000 --validate-every 10000 --device cpu

# Multi-hall evaluation on Held-Out Regression and Stress suites
.\.venv\Scripts\python.exe phase2_multimap_rl\eval_multimap_v2.py --run-dir runs\phase2_v2 --seeds 101 202 303 --tag repro

# Regenerate paper figures and CSV data tables
.\.venv\Scripts\python.exe scripts\generate_paper_figures.py
```
