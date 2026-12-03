# 阀厅钢结构清扫机器人路径规划

> **[最新修订版发布]** 论文最新 **无 MILP 纯强化学习（27 维候选边特征 + 掩码决斗双 DQN + 自优化 OT-TD）与多阀厅泛化**完整代码、训练/评估地图套件、3 种子模型权重及 MATLAB 作图数据包已整理发布至 **[`pure_rl_v4/`](pure_rl_v4/README.md)**（对应 *Robotica* 修订稿）。下方内容为早期节点示范学习归档版本。

面向钢梁网络的节点决策覆盖路径规划研究代码。将无分支梁段压缩为节点间动作，按唯一目标编号统计覆盖，以移动、清扫重叠和节点操作耗时评价完整路线。训练采用卷积 Dueling DQN、多步优先经验回放、轨迹示范拟合和持续示范更新。

本仓库整理了已完成实验的代码、配置、轻量模型和原始结果。当前主研究对象为固定起点 `(0,49)` 的均匀面积、加权面积两项任务；其他18项任务的结果单独保留。所有时间均为声明参数下的**仿真作业时间**，不是实机测量。

## 主要结果

| 方法 | 完整主任务数 | 平均节点动作数 | 平均作业时间 / s |
|---|---:|---:|---:|
| 轨迹精炼后网络策略 | 2/2 | 135 | 1119.40 |
| 最近邻覆盖 | 2/2 | 131.5 | 1171.75 |
| A*覆盖启发式 | 2/2 | 134 | 1184.95 |
| 时间贪心覆盖 | 2/2 | 145 | 1236.40 |
| 深度优先覆盖 | 2/2 | 154 | 1426.45 |

- **决策粒度**：同一物理路线从603次逐格调用减少至135次节点调用。原30组配对测量中，CPU单线程累计推理时间减少77.56%，CUDA减少77.31%。单次网络规模保持相同。
- **轨迹精炼**：平均作业时间从1236.4 s降至1119.4 s，减少9.46%。135步路线先由训练期精炼及300次示范拟合获得，之后20000次在线交互保持该路线。
- **持续示范**：权重10在7次评价中保持原路线；权重1出现绕行后恢复；权重0末次两项任务均失败，平均覆盖率51.68%。
- **时间奖励**：四种时间项配置在已有策略及强示范条件下得到相同的135步路线，本轮没有观察到独立路线增益。

各学习分支采用种子101，从同源已有模型微调。完整20任务评价中，主策略完成4/20项；上述主任务成绩不能当作所有起点的泛化成绩。详细数据见[结果说明](results/README.md)与[汇总JSON](results/summary.json)。

![节点决策计算开销](results/figures/figure4.png)

![持续示范消融](results/figures/figure5.png)

## 安装和快速核验

实测环境为 Python 3.12.14、PyTorch 2.11.0+cu130，CPU为i5-12490F，GPU为RTX 3060 12 GB。工具同时支持CPU；不同软件和硬件下的运行时间可以不同。

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS 改用 source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python run_experiments.py doctor --config configs/quick.yaml
python tools/reproduce.py --device cpu --out outputs/reproduced
python -m pytest -q
```

若使用CUDA，可先安装与运行机器匹配的PyTorch版本，再安装其余依赖。快速复核直接运行保存的网络，检查8个实际训练分支的末次模型及四种传统方法；不会重新训练。`--all-tasks` 同时复核18项扩展任务，`--models ...` 可选择指定模型。失败任务保留实际覆盖率及尝试用时，完整作业时间为空。

## 训练和消融

所有命令在仓库根目录运行。每个配置使用独立的输出目录；中断后使用同一命令的 `--resume-auto` 续训。`outputs/` 不纳入版本控制。

```bash
# 轨迹精炼与未精炼对照：共同10万次来源，再拟合300次、交互2万次
python run_experiments.py suite --config configs/quick.yaml --out outputs/refinement --device auto --resume-auto
python run_experiments.py suite --config configs/control.yaml --out outputs/refinement_control --device auto --resume-auto

# 时间奖励消融：共同12万次来源，各再交互6000次
python run_experiments.py suite --config configs/full_time.yaml --out outputs/time_full --device auto --resume-auto
python run_experiments.py suite --config configs/no_travel_time.yaml --out outputs/time_no_travel --device auto --resume-auto
python run_experiments.py suite --config configs/no_node_time.yaml --out outputs/time_no_node --device auto --resume-auto
python run_experiments.py suite --config configs/no_time.yaml --out outputs/time_none --device auto --resume-auto

# 持续示范强度：权重10对应上面的full_time，历史实验复用了该结果
python run_experiments.py suite --config configs/weight_1.yaml --out outputs/demo_weight_1 --device auto --resume-auto
python run_experiments.py suite --config configs/weight_0.yaml --out outputs/demo_weight_0 --device auto --resume-auto

# 同一物理路线的决策粒度对照；有CUDA时可加 --devices cpu cuda
python tools/benchmark_decisions.py --devices cpu --repeats 30 --warmups 3 --out outputs/decision_benchmark
```

每个配置都是从仓库内对应的来源模型开始一个新阶段，并非从随机网络重做全部历史实验。精炼缓存与来源文件校验值绑定，发布时路径元数据规范化会使旧缓存键失效；首次精炼训练可重新搜索候选。搜索预算、拟合和在线交互分开记账。更多说明见[复现说明](docs/reproduction.md)。

## 文件位置

| 目录 | 内容 |
|---|---|
| `valve_rl/` | 动作、奖励、环境、网络、回放、精炼和训练代码；三项原工程共有的25个模块 |
| `configs/` | 主要训练对照、快速试跑和测试配置 |
| `maps/` | 梁网栅格和任务设置 |
| `assets/` | 8万、10万、12万次来源模型、原精炼缓存与来源登记 |
| `models/` | 8个实际分支的末次/最佳轻量模型及校验值 |
| `tools/` | 模型结果复核和决策开销对照入口 |
| `results/` | 方法对比、消融、失败记录、训练过程采样日志和图表 |
| `tests/` | 环境、奖励、网络、示范、回放及续训测试 |

完整经验回放续训状态、Python环境、临时文件和论文文档不在仓库中。轻量模型保留网络权重及训练计数；元数据中的本机绝对路径已规范化，所有网络张量均与原模型逐项比较一致。原始与发布文件校验值分别见 `assets/provenance.json`、`models/index.json` 和 `results/provenance.json`。生产训练源码保持原始字节，`.gitattributes` 禁止自动换行转换。发布副本使用新的配置指纹；归档结果中的旧指纹用于记录历史来源。
