# 机器人模仿学习 · Lift 与三维 Push-T

我们使用动作分块 Transformer（ACT）从人类或专家示范中学习机器人操作。Lift 研究单臂抓取后能否保持抬升，Push-T 研究双臂能否将 T 形物体推到指定位置并完成回位。两项任务分别训练、部署和评价。

| | [Lift 运行指南](docs/lift/RUN.md) | [Push-T 运行指南](docs/pusht/RUN.md) |
|---|---|---|
| 仿真与机器人 | robosuite、MuJoCo、Panda | RoboDojo、Isaac Sim、双 ARX X5 |
| 观测 | 双路 RGB、9 维末端与夹爪状态 | 三路 RGB、14 维关节状态 |
| 动作 | 7 维末端增量与夹爪指令 | 14 维关节与夹爪目标 |
| 控制频率与预测长度 | 20 Hz，每次预测 20 步 | 25 Hz，每次预测 50 步 |
| 训练数据 | RoboMimic Lift PH 的 20 或 50 条示范 | RoboDojo 官方固定划分的 20 或 50 条示范 |
| 开发评测 | 100 个固定随机初态，每轮 100 步 | 布局 0–9，每轮最多 600 步 |

## 方法与对照

ACT 根据当前图像和机器人状态生成一段连续动作。执行长度 H 控制何时重新预测，整轮步数控制评测时长。Decoder 输出层决定动作头读取哪一层表示。Lift 默认取首层（`0`），Push-T 默认取末层（`-1`）。推理时使用与训练记录一致的层号。

- **Lift** 用纯 ACT（`act`）作对照。`act_hold` 根据仿真物体高度和连续达标步数触发保持规则。比较时固定权重、初态和 H，分别报告两种策略。
- **Push-T** 在固定示范划分上训练 ACT，用验证集选择权重。[fixed92 单示范](experiments/pusht/fixed_layout92_act_v1/README.md)与[多布局混合控制](docs/pusht/DIVERSE_TRAINING_AND_INFERENCE.md)另有训练资源和控制逻辑。解释结果时注明专家示范、接触模板、视觉反馈与回位控制的使用情况。

## 环境要求

| 环境 | 验证过的版本与限制 |
|---|---|
| [Lift](env/lift/README.md) | Linux / WSL2 Ubuntu 22.04、Python 3.11、robosuite 1.5.1、MuJoCo 3.3.0、Mink 0.0.13。训练与 ACT 推理需要 CUDA，相机渲染需要可用的 OpenGL 后端。 |
| [Push-T](env/pusht/README.md) | 仿真端使用 Ubuntu 24.04、Python 3.11、Isaac Sim 5.1 和配套 Isaac Lab、CuRobo。策略服务使用独立的 Python 3.10 环境。标准双端闭环需要两张不同的 GPU，仿真需要 Vulkan / RTX。 |

两套 ACT 使用同名上游模块 `detr`，请在独立 Python 进程中运行。各环境的依赖限制见[环境索引](env/README.md)。

## 公共准备

小组提交使用 `submission` 分支。已有提交包时，从 `01_代码与README` 打开终端，保留隐藏的 `.git` 目录和 `.gitmodules`。从 GitHub 获取时，在准备存放提交材料的父目录执行以下命令。

```bash
git clone --branch submission --single-branch https://github.com/Hrmys3/MachineLearning-FinalPJ.git 01_代码与README
cd 01_代码与README
```

训练会记录当前提交，Push-T 还会核对子模块版本。运行完整 Push-T 实验前执行 `git submodule update --init --recursive -- third_party/pusht/RoboDojo`，再按 [Push-T 运行指南](docs/pusht/RUN.md#第三方源码与设备)应用补丁。后续 Bash 命令均从仓库根目录执行。在每个运行环境中分别注册源码，需要 setuptools 64 或以上版本。

```bash
git rev-parse HEAD
python -m pip install --no-deps --no-build-isolation -e .
```

仓库提供划分、配置和 Lift 训练统计量。原始示范、场景资产、权重与历史日志需要另备。安装好对应环境的依赖后，可用 `python 脚本路径 --help` 查看 `scripts/` 下各 Python 入口的参数。

两个 `run_experiment.py` 均可追加 `--dry-run` 预览命令。Push-T 预览也要按下文设置解释器与设备变量。预览不会读取训练数据或验证 GPU。实际运行请选择新的输出目录，检查 `run.json` 中的阶段、退出码和对应指标。

### 使用随附的模型与实验记录

权重和实验记录单独随课程提交包提供。将 `01_代码与README`、`02_模型权重` 和 `04_实验结果与可视化` 放在同一层。以下命令在全新代码目录下运行，复核时保留原始模型目录结构。已存在的文件不会被覆盖，最后一步会检查同名文件是否匹配。早期对照 E1–E4 的安装方式见权重包内说明。

```bash
cp -Rn ../02_模型权重/outputs ../02_模型权重/data . &&
  grep -E '  (data|outputs)/' ../02_模型权重/SHA256SUMS | sha256sum --check --quiet -
```

### 用提交记录快速复核

以下命令不启动仿真。抬升判据、训练种子和执行长度从可视化目录读取 CSV。跨物体分析和教师命令检查使用上一步放好的数值文件。完整视觉训练还需另备图像。

```bash
python experiments/lift/success_criteria/analyze.py ../04_实验结果与可视化/04_实验指标与配置/Lift/17_逐步达标标志.csv
python experiments/lift/height_sensitivity/analyze.py data/lift/height_sensitivity/height.npz
python experiments/lift/seed_comparison/analyze.py ../04_实验结果与可视化/01_Lift/02_示范数量/训练种子对照/异机对照_逐初态.csv
python experiments/lift/execution_horizon/analyze.py ../04_实验结果与可视化/01_Lift/03_执行长度/补图2_六档执行长度逐回合.csv
python -m experiments.pusht.teacher_replay check --weights
python -m experiments.pusht.teacher_replay plan
```

## Lift

1. 依次做[物理、相机与模型检查](docs/lift/RUN.md#基础检查)。
2. 按[数据来源](docs/lift/RUN.md#数据来源)下载社区转换数据和官方仿真状态。程序按[示范划分](data/lift/lift_act/splits.json)准备缓存，归一化统计量只取当前训练预算。
3. 执行以下命令完成数据准备、训练和开发评测。示例使用 50 条示范、2,000 次更新、种子 42，显式将 [YAML](configs/lift/default.yaml) 的默认 H 从 5 调为 2。

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=1 python scripts/lift/tools/run_experiment.py \
  --budget 50 --decoder-output-layer 0 --policy act_hold --execution-horizon 2 \
  --output outputs/lift/ph50_h2_new
```

已有上述训练产物时，在相同随机初态上运行纯 ACT 对照。其他模型可参照[分步训练](docs/lift/RUN.md#分步训练-lift)和[独立评测](docs/lift/RUN.md#推理与评测)。

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py \
  --config outputs/lift/ph50_h2_new/parameters.yaml \
  --checkpoint outputs/lift/ph50_h2_new/train/checkpoint.pt \
  --policy act --execution-horizon 2 --output outputs/lift/ph50_act_h2_new
```

检查各评测目录的 `process_status.json` 与 `metrics.json`。按计划初态数同时报告任意成功、连续成功、末步成功和首次有效抬升后保持 2 秒的成功率。单列未确认抬升、保持中断与观察窗口不足。固定随机开发集、20 个示范验证初态和未调参测试初态应分开报告。

## Push-T

1. 按[源码与设备](docs/pusht/RUN.md#第三方源码与设备)准备子模块和补丁，按[场景准备](docs/pusht/ASSETS_AND_PLANNER.md#新检出的场景准备)准备仿真资产。只做 Lift 可跳过这一步。
2. 根据[固定划分](configs/pusht/splits_v1.json)选择 [train20 的 40 条](docs/pusht/DATA_AND_ACT.md#下载-train20)或 [train50 的 70 条](docs/pusht/DATA_AND_ACT.md#下载-train50)示范，两种预算都含 20 条验证示范。完成[训练前检查](docs/pusht/RUN.md#push-t-训练前检查)。
3. 按[解释器与 GPU 设置](docs/pusht/RUN.md#选择解释器和-gpu)设置下方变量，保持同一个 Bash 会话。示例训练 10,000 次更新，每 500 次验证，选择验证集有效动作 L1 最小的 `best`，随后运行全部开发布局。

```bash
python scripts/pusht/tools/run_experiment.py \
  --policy-python "${POLICY_PYTHON:?}" --sim-python "${SIM_PYTHON:?}" \
  --policy-gpu "${POLICY_GPU_UUID:?}" --sim-gpu "${SIM_GPU_UUID:?}" --sim-index "${SIM_GPU_INDEX:?}" \
  --budget train20 --decoder-output-layer -1 --updates 10000 --val-every 500 \
  --execution-horizon 50 --output outputs/pusht/act20_new
```

训练与开发评测分别写入 `train/result.json` 和 `development/result.json`。服务端 H=50 时可复用整个预测块，仿真客户端每次请求并执行一个动作。按[评价协议](configs/pusht/eval_protocol_v1.yaml)同时报告原生成功、持续覆盖和两者同时成功，异常布局保留在分母中。

已有模型时按[双端评测协议](docs/pusht/EVAL_PROTOCOL.md#开发组与最终测试组)单独运行开发组。冻结模型、执行长度和评分方案后，才运行[布局 10–29 的最终测试](docs/pusht/RUN.md#闭环评测)。布局编号与示范编号相互独立。延时诊断与 600 步正式评测分别统计。

## 小组实验运行方法

各专题说明给出完整命令和输入约定。离线复核与新训练的输出要分开保存，使用新的输出目录。

| 实验 | 输入、运行方式与结果 |
|---|---|
| [抬升判据](experiments/lift/success_criteria/README.md) | 用 L1 重跑 20 个验证初态，或按上文读取 V20 记录，分别统计任意、连续 10 步及末步达标。 |
| [跨物体阈值](experiments/lift/height_sensitivity/README.md) | 使用 L2 的 300 轮高度记录复算 48 组判据。重新生成轨迹见[跨物体评测](docs/lift/OBJECT_GENERALIZATION.md)。 |
| [种子与保持开关](experiments/lift/seed_comparison/README.md) | 使用 L2 与配对的方块初态。复核已有对照直接读表。另训种子 43 时用 `make_configs.py --with-seed43`，保留原数据划分。 |
| [六档执行长度](experiments/lift/execution_horizon/README.md) | 复用种子对照的配置生成器，固定 L2 和纯 ACT，依次评测 H=1、2、3、5、7、10。 |
| [时间集成](experiments/lift/temporal_ensemble/README.md) | G2–G4 的重训、开关对照、保留集初态和配对分析。开发集使用 `random`，冻结后用 `heldout`。 |
| [双侧接触诊断](experiments/lift/contact_diagnostics/README.md) | 用 G3 的开发初态 1 运行两次 `--phase-diagnostics`，分析规则接管前的闭合、接触和抬升步。 |
| [教师重放与自主推动](experiments/pusht/teacher_replay/README.md) | 使用三条教师数值示范复核命令，G5、G6 对照两个训练节点。G7–G10 保留采样与代理标签训练对照。 |

### Lift 时间集成与接触诊断示例

按 [Lift 分步准备](docs/lift/RUN.md#分步准备-lift)准备开发初态及环境。下面在同一初态分别关闭和开启时间集成，输出两次诊断。全开发集与保留集的批量对照、动作平滑度统计见[时间集成说明](experiments/lift/temporal_ensemble/README.md)。

```bash
out=outputs/lift/te_contact_1
for mode in off on; do
  flag=--no-temporal-ensemble
  if [ "$mode" = on ]; then flag=--temporal-ensemble; fi
  MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py \
    --checkpoint outputs/lift/temporal_ensemble/50demos_seed42/checkpoint.pt \
    --initial-states random --episode-ids 1 --policy act_hold --execution-horizon 5 \
    --steps 100 --phase-diagnostics "$flag" --te-window 10 --te-m 0.01 --te-gripper average \
    --output "$out/$mode" || break
  python scripts/lift/eval/analyze_phase_diagnostics.py \
    --input "$out/$mode" --output "$out/analysis_$mode" || break
done
```

### Push-T 教师指令与三示范训练示例

本实验使用单卡本地客户端。先按[专题说明](experiments/pusht/teacher_replay/README.md)配置同时具备 ACT 依赖的仿真环境。从 `nvidia-smi -L` 核对空闲设备，下面假设编号为 0，`GPU_UUID` 已设为对应 UUID。重放不加载 ACT。自主评测示例用随包的 G6，执行长度为 50。

```bash
unset CUDA_VISIBLE_DEVICES
python -m experiments.pusht.teacher_replay replay --device-id 0 --gpu-uuid "${GPU_UUID:?}" --output outputs/replay_05
python -m experiments.pusht.teacher_replay eval --device-id 0 --gpu-uuid "${GPU_UUID:?}" \
  --model G6 --layout 5 --steps 1000 --horizon 50 --output outputs/act_05_1000
```

另行训练需要三路 RGB 原始 HDF5，数值示范包仅能复核指令。完成教师重放核验并备好原始数据后，在策略环境执行下列命令。评测新权重时给上面的 `eval` 命令追加 `--root outputs/teacher_new --retrained`，并更换输出目录。

```bash
PYTHONHASHSEED=0 python -m experiments.pusht.teacher_replay train --model G6 \
  --data data/pusht/teacher_replay/stage03i --output outputs/teacher_new
```

G7–G10 的历史固定场景闭环与中间节点筛选未迁移。原主线的[固定布局 92](experiments/pusht/fixed_layout92_act_v1/README.md)、[混合控制](docs/pusht/DIVERSE_TRAINING_AND_INFERENCE.md)及[姿态先验消融](experiments/README.md)各有独立入口和数据条件。

## 自动化测试

从项目根目录分别运行以下命令。Push-T 的设备路由测试需先应用规划器补丁。单元测试、物理仿真和真实策略闭环分别验证。

```bash
python -m pytest -q tests/common
python -m pytest -q tests/lift
python -m pytest -q -rs tests/pusht
```

## 代码导航

| 环节 | Lift | Push-T |
|---|---|---|
| 训练 | [数据与损失](src/mlpj/lift/train/train_act_lift.py) | [固定划分训练](src/mlpj/pusht/trainer.py) |
| 推理 | [单轮控制与保持规则](src/mlpj/lift/eval/eval_act_one.py) | [策略服务](src/mlpj/pusht/policy_server.py) · [仿真客户端](scripts/pusht/checks/check_act_eval_link.py) |
| 评测 | [批量汇总](src/mlpj/lift/eval/run_act_validation.py) | [批量评测](src/mlpj/pusht/eval_batch.py) |
| 进一步实验 | [跨物体测试](docs/lift/OBJECT_GENERALIZATION.md) | [单示范与混合控制](experiments/pusht/fixed_layout92_act_v1/README.md) |

[仓库结构](docs/REPOSITORY_LAYOUT.md)列出配置、数据与代码位置。[实验入口](experiments/README.md)说明实验依赖和复核范围。

## 成员与分工

| 成员 | 分工与复核入口 | 模型或数据 |
|---|---|---|
| 林烨涵 | Lift 与三维 Push-T 基线、固定布局 92、混合控制、实验汇总与整合 | L1–L2、P1–P5、A1–A5、E1–E4 |
| 黄格 | 仿真与相机检查、[抬升判据](experiments/lift/success_criteria/README.md) | L1 验证记录 |
| 杨娇 | [跨物体高度阈值与保持时长](experiments/lift/height_sensitivity/README.md) | L2 的 300 轮轨迹 |
| 朱雨桐 | 保持规则、[训练种子](experiments/lift/seed_comparison/README.md)与[执行长度](experiments/lift/execution_horizon/README.md) | L2 与异机逐轮记录 |
| 张庭润 | [时间集成及保留集评测](experiments/lift/temporal_ensemble/README.md)、[接触诊断](experiments/lift/contact_diagnostics/README.md) | 独立训练的 G2–G4 |
| 赵炜霖 | [教师命令重放、三示范训练与自主推动](experiments/pusht/teacher_replay/README.md)、采样与代理标签对照 | G5–G10，指令重放无需模型 |

时间集成默认关闭。异机记录、独立训练与主线评测分别统计。重放教师指令和模型自主推动使用不同控制源。模型路径与校验值见权重包的 `模型与实验对应表.csv`。分析脚本包含依据论文判据和归档记录重新整理的实现。整理时使用 Codex 辅助适配代码、编写说明与测试。

本项目由多名成员协作完成，各成员的实验基于不同开发阶段的代码开展。提交前已统一整理项目目录、运行入口及配置文件，并对成员实验代码进行了兼容性适配。部分分析脚本根据原始实验记录重新整理。

由于计算资源及时间限制，整理后未重新执行全部训练与仿真实验。部分历史实验在不同运行环境下复现时，可能仍需进行少量路径、依赖或配置调整。论文中的实验结果均以原始实验记录为准。

## 来源与引用

模型基于 [ACT](https://github.com/tonyzhaozh/act) 和 [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)。数据来自 [RoboMimic](https://huggingface.co/datasets/robomimic/robomimic_datasets)、[社区 PH 转换](https://huggingface.co/datasets/chaoqi-liu/robomimic_mt4_ph) 和 [RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)。适配范围、上游版本及许可文件见[第三方来源说明](THIRD_PARTY_NOTICES.md)。
