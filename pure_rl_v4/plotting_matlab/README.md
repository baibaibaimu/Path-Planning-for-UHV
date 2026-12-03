# 实验数据导出表与 MATLAB 独立绘图套件

本目录存放了论文 **图 10（原型阀厅收敛与规划器对比）** 与 **图 12（多阀厅泛化与推理耗时）** 的全部已核验原始导出数据（`data/*.csv`）以及可直接运行的原生 MATLAB 脚本。如你在 MATLAB / OriginPro 中微调样式后想替换论文插图，只需把导出的矢量 `.pdf` 按对应文件名覆写到 `..\阀厅清扫_v4\figures\` 并重新运行 `latexmk -pdf main.tex` 即可。

## 文件说明

### 1. MATLAB 绘图脚本
- `plot_fig10_prototype.m`：读取 `data/fig10a_prototype_learning.csv` 与 `data/fig10b_prototype_comparison.csv`，绘制论文图 10 并导出矢量文件 `fig_phase1_learning_matlab.pdf` / `.eps`。
- `plot_fig12_multihall.m`：读取 `data/fig12a_regression_by_map.csv`、`data/fig12b_stress_by_map.csv`、`data/fig12c_speed_vs_time.csv`，绘制论文图 12 并导出矢量文件 `fig_multimap_generalization_matlab.pdf` / `.eps`。

### 2. 数据表字段说明（可直接拖入 Origin / MATLAB / Excel）
- `data/fig10a_prototype_learning.csv`：训练曲线记录（`series`, `interactions`, `margin_weight`, `successes`, `trials`, `mean_completion_time_s`, `mean_steps`；注：作图仅连线 `successes == trials` 的全覆盖检查点）。
- `data/fig10b_prototype_comparison.csv`：原型阀厅各种规划器均耗时（`method`, `mean_completion_time_s`, `individual_seeds`）。
- `data/fig12a_regression_by_map.csv`：9 张留出回归测试图逐地图平均完工时间（单位 `s`）。
- `data/fig12b_stress_by_map.csv`：4 张压力测试图逐地图平均完工时间（单位 `s`）。
- `data/fig12c_speed_vs_time.csv`：单幕 CPU 推理壁钟时间与平均路径耗时散点数据（`suite`, `label`, `cpu_wall_s_per_ep`, `mean_completion_time_s`）。
