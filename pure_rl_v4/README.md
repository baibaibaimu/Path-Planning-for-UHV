# Pure-RL Node-Level Routing & Multi-Hall Generalization (`pure_rl_v4`)

Official code, multi-map evaluation suites, CAD-derived area inputs, trained 3-seed checkpoints, and MATLAB/Python plotting assets for the revised *Robotica* manuscript:

> **Path Planning for a Valve Hall Steelwork Cleaning Robot Using a Node-Level Policy**  
> Xuan Du\*, Guanzheng Wang, and Xuxu Wang

*(中文说明：本目录为投稿修订稿配套的**纯强化学习节点决策与多阀厅泛化**完整代码、地图与模型发布版；仓库根目录仍保留早期示范学习版本以供历史对照。)*

---

## Directory Structure

| Path | Description |
| :--- | :--- |
| `phase1_edge_rl/` | 27-D candidate-edge feature extractor (`rich_features.py`), permutation-equivariant Masked Dueling Double DQN (`dueling_edge_dqn.py`), and prototype hall trainer (`train_prototype.py`) |
| `phase2_multimap_rl/` | Multi-hall curriculum trainer (`train_multimap_v2.py`) and frozen evaluation suite runner (`eval_multimap_v2.py`) |
| `04-算法设计与实现/` | Core `valve_rl` coverage simulation environment, layered modeling, branch-free beam graph compression, and conventional baselines |
| `06-论文写作/` | Prototype CAD-derived `area_templates.json`, synthetic training layouts, held-out development/regression/stress map suites (`stability_v2`), and directed MILP reference scripts |
| `runs/phase1_final/` | Final 3-seed (`101, 202, 303`) single-hall pure-RL + OT-TD checkpoints (`best_model.pt`, `final_model.pt`) and evaluation logs |
| `runs/run1a_v2_pure_rl/` | Pure-RL ablation without self-refinement / margin bootstrapping (`seed_101`) |
| `runs/phase2_v2/` | Final 3-seed (`101, 202, 303`) multi-hall generalization checkpoints (`selected_model.pt`, `final_model.pt`) and frozen benchmark summaries (`phase2_final_summary.json`, `.csv`) |
| `scripts/` | Vector figure generator and CSV exporter (`generate_paper_figures.py`) |
| `plotting_matlab/` | Exported CSV data tables (`data/*.csv`) and standalone MATLAB plotting scripts (`plot_fig10_prototype.m`, `plot_fig12_multihall.m`) |
| `run.py` / `requirements.txt` | Compatibility helper entry point and pinned Python dependencies (`numpy`, `PyYAML`, `torch`, `highspy`) |

---

## Environment Setup

Recommended: **Python 3.12** (CPU single-threaded execution is enforced automatically in training/evaluation scripts).

```powershell
cd pure_rl_v4
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## Reproducing Key Experiments

Run all commands from the `pure_rl_v4/` directory:

```powershell
# 1. Single-hall pure-RL + OT-TD training across 3 seeds (60,000 interactions each)
.\.venv\Scripts\python.exe phase1_edge_rl\train_prototype.py --out runs\repro_phase1 --seeds 101 202 303 --steps 60000 --eval-every 5000 --self-refine --device cpu

# 2. Pure-RL ablation without self-refinement or margin bootstrapping (seed 101)
.\.venv\Scripts\python.exe phase1_edge_rl\train_prototype.py --out runs\repro_pure_ablation --seeds 101 --steps 60000 --eval-every 5000 --margin-max 0 --device cpu

# 3. Multi-hall curriculum training across 3 seeds (100,000 interactions each)
.\.venv\Scripts\python.exe phase2_multimap_rl\train_multimap_v2.py --out runs\repro_phase2 --seeds 101 202 303 --steps 100000 --validate-every 10000 --device cpu

# 4. Evaluate trained multi-hall checkpoints on frozen Held-Out Regression & Stress suites
.\.venv\Scripts\python.exe phase2_multimap_rl\eval_multimap_v2.py --run-dir runs\phase2_v2 --seeds 101 202 303 --tag repro

# 5. Regenerate Figures 10 & 12 and plotting CSVs
.\.venv\Scripts\python.exe scripts\generate_paper_figures.py
```

For interactive MATLAB figure fine-tuning, open `plotting_matlab/plot_fig10_prototype.m` or `plotting_matlab/plot_fig12_multihall.m` in MATLAB (R2020b+).
