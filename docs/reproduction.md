# 发布模型与结果复核

## 安装与一键回放

在发布目录运行以下命令。Python 3.12 为原实验使用版本；依赖见根目录的 `requirements.txt`。CPU 即可执行全部主任务回放。

```bash
python -m pip install -r requirements.txt
python tools/reproduce.py --device cpu --out outputs/reproduced
```

默认逐个加载 `models/index.json` 中的八个 final 模型，并运行最近邻、时间贪心、A* 覆盖启发式、DFS 四个传统方法。每种方法独立完成 `uniform_r0_c49`、`weighted_r0_c49` 两项主任务；主结果是两项等权算术平均。单模型参数量为 **320,965**。

工具核对发布文件 SHA-256，以轻量文件中的 `agent_config` 构造 `AgentConfig` 与 `DQNAgent`，严格加载 `online_state_dict`，采用确定性设置与 ε=0 的合法动作掩码贪心选择。每个动作均由网络在当前真实环境观测上选择；不调用示范路线、精炼器或训练过程。各模型使用其清单所指配置的真实奖励参数。四个传统方法通过同一环境的 `step` 执行，使用相同物理参数与 600 次决策上限。

输出文件：

- `replay.json`：运行信息、模型校验和、逐任务指标、物理路线、奖励分项、分组均值及断言结果。
- `tasks.csv`：逐任务指标；`summary.csv` 和 `summary.json`：各方法均值。
- `verification.json`：实际值与冻结参考值的逐项比较。匹配时程序返回 0，出现差异时返回 1；加载失败则直接报错。比较覆盖率、成功状态、决策次数及完整覆盖耗时，数值容差为绝对 1e-7、相对 1e-9。

指定模型或研究扩展任务：

```bash
python tools/reproduce.py --device cpu --models refinement_final demo_weight_0_final --out outputs/subset
python tools/reproduce.py --device cpu --models refinement_best demo_weight_0_best --out outputs/best
python tools/reproduce.py --device cpu --all-tasks --out outputs/all_tasks
```

模型 ID 以 `models/index.json` 为准。`--all-tasks` 增加其余 18 项任务，分别输出 `primary_two_tasks`、`extension_tasks`、`all_tasks_research_only` 三个范围。主任务断言始终只检查原两项任务；扩展范围不混入论文主均值。best 是训练时按声明的验证规则选择的模型，final 是预算结束模型。尤其权重 0 的 best 来自完整覆盖的早期模型，不等于其失败的 final。

## 主任务参考结果

这些值来自发布的证据记录；脚本先真实回放，再进行比较。物理作业耗时由声明的仿真速率计算，单位为秒，与计算机运行墙钟时间分别记录。

| 模型 / 方法 | 平均覆盖率 (%) | 平均决策次数 | 平均完整覆盖耗时 (s) |
| --- | ---: | ---: | ---: |
| `refinement_final` | 100 | 135 | 1119.4 |
| `refinement_control_final` | 100 | 145 | 1236.4 |
| `time_reward_full_final` | 100 | 135 | 1119.4 |
| `time_reward_no_travel_final` | 100 | 135 | 1119.4 |
| `time_reward_no_node_final` | 100 | 135 | 1119.4 |
| `time_reward_no_time_final` | 100 | 135 | 1119.4 |
| `demo_weight_1_final` | 100 | 135 | 1119.4 |
| `demo_weight_0_final` | 51.683727694803416 | 600 | N/A |
| `nearest` | 100 | 131.5 | 1171.75 |
| `astar_coverage` | 100 | 134 | 1184.95 |
| `time_greedy` | 100 | 145 | 1236.4 |
| `dfs` | 100 | 154 | 1426.45 |

135 次决策路线在两项任务上的耗时分别为 1058.5、1180.3 s；145 次对照路线为 1171.0、1301.8 s。权重 0 的 final 在两项任务上均达到 600 次决策上限，覆盖率分别为 19.2090395480226%、84.15841584158423%。失败尝试实际已消耗 5120.5、5863.3 s，记录在 `attempt_elapsed_seconds`；`completion_elapsed_seconds` 为 JSON `null`、CSV `N/A`。任一任务失败时，该组完整覆盖平均耗时亦为 N/A，绝不以 0 秒代表失败。

## 训练配置与来源预算

发布轻量权重支持结果回放和作为新训练的初始化；不包含经验回放池、优化器、随机数状态等完整续训状态。下列命令启动各配置声明的阶段训练，输出到新目录。它们是 **warm start 后的阶段训练**，不是从头训练，也不等于恢复原训练运行。

```bash
python run_experiments.py train --config configs/quick.yaml --out outputs/train_refinement --device cpu
python run_experiments.py train --config configs/control.yaml --out outputs/train_control --device cpu
python run_experiments.py train --config configs/full_time.yaml --out outputs/train_full_time --device cpu
python run_experiments.py train --config configs/no_travel_time.yaml --out outputs/train_no_travel --device cpu
python run_experiments.py train --config configs/no_node_time.yaml --out outputs/train_no_node --device cpu
python run_experiments.py train --config configs/no_time.yaml --out outputs/train_no_time --device cpu
python run_experiments.py train --config configs/weight_1.yaml --out outputs/train_weight_1 --device cpu
python run_experiments.py train --config configs/weight_0.yaml --out outputs/train_weight_0 --device cpu
```

具备对应 PyTorch CUDA 环境时可改为 `--device cuda`。不同硬件和依赖版本的新训练不保证位级一致；发布模型的确定性回放与重新训练是两个不同的复核范围。

| 阶段 | 来源在线交互 | 本阶段离线行为拟合 | 本阶段在线交互 | 累计在线交互 |
| --- | ---: | ---: | ---: | ---: |
| 精炼 / 无精炼对照 | 100,000 | 300 次更新 | 20,000 | 120,000 |
| 四组时间奖励消融 | 120,000 | 0 | 6,000 | 126,000 |
| 持续示范权重 1 / 0 | 120,000 | 0 | 6,000 | 126,000 |

来源 100,000 交互模型此前另有已知的 300 次离线拟合；精炼阶段结束的累计已知离线拟合为 600 次。持续示范权重 10 在时间奖励完整组复用，故默认模型清单不重复列出独立训练。运行均为种子 101 的研究阶段配置，原配置标注 `run_type: smoke`；不应改写为多种子正式统计。精炼阶段 135 步路线在本阶段第 0 次新增在线交互时已取得，来自训练期路线精炼及离线拟合，末次模型保持该路线。

## 发布文件与原始训练标记

发布过程中将模型及证据 metadata 中的本机绝对路径改为可发布的路径；网络参数张量保留原值。文件重写会改变文件 SHA-256，因此 `models/index.json` 同时保存原始文件 `source_sha256` 和发布文件 `sha256`。warm-start 配置使用发布初始化资产的 SHA-256。

轻量模型保留的历史 `fingerprint` 表示原训练来源。路径、metadata 或发布配置校验和改写后，它不应被当作当前发布目录的训练完成证明。`tools/reproduce.py` 不调用 `validate_completed_run`，不伪造新指纹，也不改写完成标记；它核验发布文件 SHA-256、模型结构与实际回放结果。原训练 CLI 的完成标记验证只适用于其原始完整运行目录；请用本工具评价发布轻量模型。

## 研究结论边界与决策粒度记录

地图为仿真二维可通行栅格；长度、面积与实物米制或 CAD 表面积没有隐含标定。A* 在此是逐个连接未服务目标的覆盖启发式，不保证全局覆盖最优。时间奖励四组在既有时间偏好来源和持续示范下均保持同一路线，这不能单独证明从头训练时奖励的因果效果。

历史粒度实验在固定物理路线、固定网络权重下比较节点决策 135 次与逐格决策 603 次，网络输出在每个观测上计算，实际执行动作由同一条路线给定。它研究决策调用次数和计算耗时，不是独立训练的逐格策略质量或收敛速度比较。本复核工具没有 `--benchmark` 选项，也不重新测量或声称重现历史 CPU/CUDA 30 对计时数据；相关历史记录的硬件、重复次数和运行范围应以发布证据为准。

仓库另提供独立计时入口，用保存的网络生成物理路线，再按原协议进行节点/逐格配对测量。它不依赖原计算机的输出目录。使用新输出目录执行：

```bash
python tools/benchmark_decisions.py --devices cpu --repeats 30 --warmups 3 --out outputs/decision_benchmark
```

CUDA可使用 `--devices cpu cuda`；快速检查可设 `--repeats 2 --warmups 1`。新测时间按当前硬件记录，与 `results/` 中的历史30对数据分别保存。
