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

请从包含课程版本的 Git 仓库检出 `submission` 分支或对应提交。训练会记录当前提交，Push-T 还会核对子模块版本。普通源码 ZIP 缺少这些 Git 元数据。从仓库根目录执行以下命令，在每个运行环境中分别注册源码。需要 setuptools 64 或以上版本，命令只注册本项目。

```bash
git rev-parse HEAD
python -m pip install --no-deps --no-build-isolation -e .
```

仓库提供划分、配置和 Lift 训练统计量。原始示范、场景资产、权重与历史日志需要另备。安装好对应环境的依赖后，可用 `python 脚本路径 --help` 查看 `scripts/` 下各 Python 入口的参数。

两个 `run_experiment.py` 均可追加 `--dry-run` 预览命令。Push-T 预览也要按下文设置解释器与设备变量。预览不会读取训练数据或验证 GPU。实际运行请选择新的输出目录，检查 `run.json` 中的阶段、退出码和对应指标。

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

成员名单与分工待项目组确认。

## 来源与引用

模型基于 [ACT](https://github.com/tonyzhaozh/act) 和 [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)。数据来自 [RoboMimic](https://huggingface.co/datasets/robomimic/robomimic_datasets)、[社区 PH 转换](https://huggingface.co/datasets/chaoqi-liu/robomimic_mt4_ph) 和 [RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)。适配范围、上游版本及许可文件见[第三方来源说明](THIRD_PARTY_NOTICES.md)。
