# 机器人模仿学习：Lift 与 Push-T

本项目用 ACT（Action Chunking Transformer）学习两种机器人操作任务。先完成[公共准备](#公共准备)，再进入 [Lift](#lift) 或 [Push-T](#push-t)。两条路线各自使用配套的模型、数据和运行环境。

| 项目 | Lift | Push-T |
|---|---|---|
| 任务 | 单臂抓取并抬升物体 | 双臂将 T 形物体推至目标区域 |
| 仿真与机器人 | MuJoCo、robosuite、Panda | RoboDojo、Isaac Sim、双 ARX X5 |
| 示范与策略 | RoboMimic PH、仓库内的适配版 ACT | RoboDojo 官方示范、XPolicyLab ACT |
| 输入与输出 | 双路 RGB、9 维末端及夹爪状态、7 维末端增量和夹爪动作 | 三路 RGB、14 维关节状态、14 维关节动作 |
| 控制与评价 | 20 Hz，抬升高度、持续保持、首次抬升步数 | 25 Hz，原生任务成功、持续覆盖、两项同时成功 |
| 参数与划分 | [Lift 参数](configs/lift/default.yaml) · [示范划分](data/lift/lift_act/splits.json) | [Push-T 参数](configs/pusht/default.yaml) · [示范划分](configs/pusht/splits_v1.json) · [布局与评测](configs/pusht/eval_protocol_v1.yaml) |

## 代码导航

| 要查看的环节 | Lift | Push-T |
|---|---|---|
| 数据与训练 | [划分与归一化](src/mlpj/lift/data/prepare_lift_splits.py) → [训练与掩码损失](src/mlpj/lift/train/train_act_lift.py) | [同索引动作与数据集](src/mlpj/pusht/act_dataset.py) → [固定划分训练](src/mlpj/pusht/trainer.py) |
| 推理与评分 | [单轮控制与保持规则](src/mlpj/lift/eval/eval_act_one.py) → [批量汇总](src/mlpj/lift/eval/run_act_validation.py) | [策略服务](src/mlpj/pusht/policy_server.py) → [仿真客户端](scripts/pusht/checks/check_act_eval_link.py) → [批量评测](src/mlpj/pusht/eval_batch.py) |
| 运行与检查 | [完整运行](#完整运行-lift) · [分步训练](#分步训练-lift) · [推理与评测](#推理与评测) | [完整运行](#完整运行-push-t) · [分步训练](#分步训练-push-t) · [闭环评测](#闭环评测) |

Lift 的 `act` 使用纯 ACT，`act_hold` 在满足条件后由规则接管。Push-T 的固定划分训练、[fixed92 单示范与混合控制](experiments/pusht/fixed_layout92_act_v1/README.md)使用不同的训练数据、模型和运行入口。对照时请记录策略、权重、初态来源和每次执行长度。

## 目录结构

```text
src/mlpj/        # Python包：common共享工具、lift/pusht任务实现
scripts/         # 按lift/pusht分开的运行入口；common放共享入口
tests/           # 按common/lift/pusht分开的自动化测试
configs/         # lift/default.yaml、pusht/default.yaml 和 Push-T 固定划分与评测协议
experiments/     # lift/pusht的小型实验记录
docs/            # 公共结构说明及lift/pusht任务文档
env/             # lift/pusht环境要求与历史快照
archive/         # lift/pusht历史辅助材料
data/            # lift/pusht原始数据、划分与缓存
outputs/         # lift/pusht权重、日志、评测结果和动画
third_party/     # lift/pusht第三方源码及适配副本
```

详细说明见 [仓库结构](docs/REPOSITORY_LAYOUT.md)。[Lift 交接](HANDOFF_LIFT.md) 与 [Push-T 交接](HANDOFF_PUSHT.md) 分别维护各自任务的进度、验证和待办；影响两项任务的更改同时记录在两份交接中。

## 环境要求

- [Lift 环境](env/lift/README.md) 已验证 Linux / WSL2 Ubuntu 22.04、Python 3.11、MuJoCo 3.3.0、robosuite 1.5.1、Mink 0.0.13、PyTorch 2.14.1+cu130、torchvision 0.29.1+cu130 和 NumPy 2.4.6。数据与可视化依赖见环境清单。训练与 ACT 推理要求 CUDA，相机渲染另需可用的 OpenGL 后端。
- [Push-T 环境](env/pusht/README.md) 的历史仿真组合为 Linux x86_64、Ubuntu 24.04、Python 3.11、Isaac Sim 5.1、配套 Isaac Lab 和 CuRobo，渲染需要 Vulkan / RTX。独立策略服务使用 Python 3.10 和配套 PyTorch。
- 两套 ACT 均导入名为 `detr` 的上游包，请分环境、分进程运行。各环境的版本限制见[环境索引](env/README.md)。

## 公共准备

请使用 Git 克隆，保留 `.git` 和子模块记录。训练与评测会读取提交号。首次获取代码可以在 Bash 中执行以下命令。

```bash
git clone https://github.com/Hrmys3/MachineLearning-FinalPJ.git
cd MachineLearning-FinalPJ
git rev-parse HEAD
```

后续命令都在仓库根目录执行。先准备所选任务的依赖，再用每个运行环境自己的 Python 注册当前检出的 `mlpj` 源码包。需要 setuptools 64 或更高版本，此命令不会安装仿真框架或升级模型依赖。

```bash
python -m pip install --no-deps --no-build-isolation -e .
```

Git 只提供代码、配置、固定划分和小型记录。示范、场景资产、已训练权重和历史运行目录需要另外准备。下文两条主线都能从本地示范训练新模型，只有历史复核才依赖原实验产物。只做 Lift 可以跳过 Push-T 子模块。

| 目标 | 运行顺序 | 完成后先看 |
|---|---|---|
| Lift | [基础检查](#基础检查) → [获取数据](#数据来源) → [完整运行 Lift](#完整运行-lift) | `eval/metrics.json`、`eval/process_status.json` |
| Push-T | [源码与仿真资产](#第三方源码与设备) → [下载示范](#示范与-act-数据接口) → [训练前检查](#push-t-训练前检查) → [完整运行 Push-T](#完整运行-push-t) → 冻结方案后[最终测试](#闭环评测) | `train/result.json`、`development/result.json` 以及单独的最终测试 `result.json` |

两个 `run_experiment.py` 都支持追加 `--dry-run` 预览参数和命令。预览不启动子进程、不创建目录，也不会验证数据、渲染或 CUDA。正式运行请为 `--output` 选择新目录。根目录的 `run.json` 记录每个阶段的命令、状态和退出码。出现异常会停止后续阶段，保留已有结果。`completed` 只表示流程正常结束，任务成功率看对应评测汇总。需要单独重跑某阶段时请用下文分步入口和新输出目录。

### ACT Decoder 输出层

两项任务各自选择动作头和填充预测头读取的 Decoder 层。`0` 表示首层，`-1` 表示末层。这个下标沿网络深度取值，与动作块内执行几步的 `--execution-horizon` 无关。

| 任务 | 新训练的默认值 | 训练和完整流程的入口 | 独立评测 |
| --- | --- | --- | --- |
| Lift | `0`，4 层中的第 1 层 | [默认 YAML](configs/lift/default.yaml) 的 `model.decoder_output_layer`，可用 `--decoder-output-layer 0` 覆盖 | `eval.decoder_output_layer: null` 跟随 checkpoint，历史无标注权重按 `0` 读取 |
| Push-T | `-1`，7 层中的第 7 层 | [独立 YAML](configs/pusht/default.yaml) 的 `model.decoder_output_layer`，可用 `--decoder-output-layer -1` 覆盖 | 从训练目录的 `parameters.yaml` 或[历史训练快照](docs/pusht/DATA_AND_ACT.md#decoder末层输出修复)读取 |

两项任务的独立评测都可加 `--decoder-output-layer` 核对预期层，和训练记录冲突会报错。做首层与末层对照时，请换新输出目录重新训练。两种取层方式下的权重形状相同，直接改旧模型的取层会改变动作预测。

## Lift

### 基础检查

在 Lift 环境中先检查依赖，再依次验证无相机仿真、相机渲染和模型计算。

```bash
python scripts/lift/checks/check_environment.py
python scripts/lift/checks/test_lift.py
MUJOCO_GL=glfw python scripts/lift/checks/test_lift_camera.py --output outputs/lift/checks/camera_new
ACT_PRETRAINED=0 python scripts/lift/checks/test_act_model.py
```

环境检查可指定 `--stage prepare`、`--stage train` 或 `--stage eval` 单查一段。相机检查将保存原图和上下翻转图，已有图片需要换目录。`MUJOCO_GL=glfw` 指定图形后端，需要可用的显示环境。无显示服务器应根据驱动和系统条件配置适合的离屏渲染方式。

### 数据准备

#### 数据来源

- [社区 RoboMimic PH 数据](https://huggingface.co/datasets/chaoqi-liu/robomimic_mt4_ph)：图像、状态、动作与轨迹索引。
- [官方 RoboMimic 数据](https://huggingface.co/datasets/robomimic/robomimic_datasets)：环境配置、模型与仿真状态。

首次获取数据时，在有网络的环境中按需执行以下命令。已有相同版本和路径的数据可跳过。示例中的 `revision` 对应制作当前划分和缓存所用的源文件版本。

```bash
python - <<'PY'
from huggingface_hub import snapshot_download, hf_hub_download

snapshot_download(
    repo_id="chaoqi-liu/robomimic_mt4_ph",
    revision="b8dea1c1325e538d8989a16d5efaf7d25d8fcaca",
    repo_type="dataset",
    local_dir="data/lift/robomimic_mt4_ph",
    max_workers=2,
)
hf_hub_download(
    repo_id="robomimic/robomimic_datasets",
    revision="74fa018461f479cd9fd15b924a16103012096203",
    repo_type="dataset",
    filename="v1.5/lift/ph/demo_v15.hdf5",
    local_dir="data/lift/robomimic_source",
)
PY
```

### 完整运行 Lift

示例训练 50 条示范，采用默认的 2,000 次更新和种子 42。模型每次预测 20 步，执行 2 步后重新预测。`act_hold` 表示 ACT 加规则保持。改用 `--policy act` 可运行纯 ACT。

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=1 python scripts/lift/tools/run_experiment.py \
  --budget 50 --decoder-output-layer 0 --policy act_hold --execution-horizon 2 \
  --output outputs/lift/ph50_h2_new
```

入口先检查原始文件路径、依赖和 CUDA，再核对固定划分与训练统计量，建立或验证轨迹缓存，准备随机初态，训练并评测本次权重。首次启用 ImageNet 初始化时，torchvision 可能下载骨干权重。离线复现实验请预先准备相应缓存。`ACT_PRETRAINED=0` 训练会改变初始化条件。推理时入口自动禁用预训练初始化。

```bash
python -m json.tool outputs/lift/ph50_h2_new/run.json
python -m json.tool outputs/lift/ph50_h2_new/eval/metrics.json
```

检查 `n = attempted = completed = 100` 和 `process_failures = worker_failures = 0`，再查看 `counts`、`rates`、`hold_status_counts` 和 `lift_latency`。默认视频在 `eval/episode_XXXX/rollout.gif`，总览从 `eval/grid_001.gif` 开始。实验根目录保存启动参数 `parameters.yaml`。`train/` 保存本次训练配置、`checkpoint.pt` 和性能记录，`eval/` 保存实际评测参数和汇总。

### 分步准备 Lift

已用完整入口跑通时可跳过以下分步操作。需要逐步检查时，两条诊断命令分别回放官方源轨迹、核对社区数据并导出图像预览。诊断输出需使用新文件或新目录。

```bash
python scripts/lift/checks/check_environment.py --stage prepare --inputs
python scripts/lift/data/replay_lift_source.py --output outputs/lift/source_replay_new.json
python scripts/lift/data/inspect_lift_dataset.py --output outputs/lift/dataset_check_new
```

训练与随机评测的准备顺序如下。生成随机初态需要 `data/lift/robomimic_source/v1.5/lift/ph/demo_v15.hdf5`。

```bash
python scripts/lift/data/prepare_lift_splits.py
python scripts/lift/data/cache_lift_data.py
python scripts/lift/data/prepare_random_lift_states.py --config configs/lift/default.yaml --reuse-existing
```

`data/lift/lift_act/` 中已跟踪的固定示范划分和统计量会与重新计算的值核对，差异会中止流程。`episodes/` 缓存 50 条训练示范和 20 条验证示范。随机集及其同名 JSON 均不存在时生成新集。指定 `--reuse-existing` 时仅复用通过校验的已有集，缺失其中一份时停止。省略该参数会拒绝已有文件。

### ACT 源码

适配版本 `third_party/lift/act_lift/` 已随仓库提供，上游提交为 `742c753c0d4a5d87076c8f69e5628c79a8cc5488`。正常训练和评测直接使用它。仅维护适配代码时才需要可选的上游副本和 `scripts/lift/tools/adapt_act.py`，该工具拒绝覆盖已有适配目录。保留第三方许可证和来源说明。

### 分步训练 Lift

训练样本、模型逐层张量、动作执行和评价的完整关系见 [ACT数据流说明](docs/lift/ACT50_H2_DATAFLOW.md)，其中区分历史实验记录与新采集的内部量。

第一条命令可选，用于短训练检查。第二条命令使用默认 20 条示范和 YAML 的输出目录。

```bash
ACT_PRETRAINED=0 python scripts/lift/train/train_act_smoke.py --output outputs/lift/smoke_new
ACT_PRETRAINED=1 python scripts/lift/train/train_act_lift.py
```

`ACT_PRETRAINED=1` 在创建模型时加载 ImageNet 视觉骨干权重；`0` 表示不加载该初始化。训练参数和输出目录统一在 `configs/lift/default.yaml`，也可通过 `--config configs/lift/your_experiment.yaml` 指定配置副本。

训练入口拒绝复用已有输出目录。`--budget 20|50` 和 `--output DIR` 可覆盖 YAML，实际值写入训练目录的 `parameters.yaml` 和 `config.json`。只训练 50 条示范时，可直接使用下方命令，跳过默认 20 条训练。

```bash
ACT_PRETRAINED=1 python scripts/lift/train/train_act_lift.py \
  --budget 50 --decoder-output-layer 0 --output outputs/lift/act_lift50_s42_v1
```

接着用新训练目录中的参数副本进行 H=2 评测。

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py \
  --config outputs/lift/act_lift50_s42_v1/parameters.yaml \
  --policy act_hold --execution-horizon 2 \
  --output outputs/lift/act_lift50_s42_h2_random100_v1
```

### 推理与评测

默认 `eval.checkpoint: null` 会解析为 `train.output/checkpoint.pt`。按原始默认 YAML 训练后，路径为 `outputs/lift/act_lift20_config_v1/checkpoint.pt`。只给训练命令传 `--output` 不会改写原 YAML。独立评测的查找顺序为命令行 `--checkpoint`、所选 YAML 的显式权重路径、该 YAML 的训练目录。建议直接传 `--config <训练目录>/parameters.yaml`，确保跟随本次训练。

本节未显式指定模型的命令以默认 20 条训练为前提。若使用完整入口的 50 条模型，请追加 `--config outputs/lift/ph50_h2_new/train/parameters.yaml`，或使用对应权重路径。

统一修改 [configs/lift/default.yaml](configs/lift/default.yaml) 中的参数：

| 配置分组 | 可调整内容 |
| --- | --- |
| `random_set` | 固定随机初态数量 `count`、主种子 `seed`、数据集路径 `path` |
| `eval` | 总步数 `steps`、执行长度 `execution_horizon`、策略 `policy`、初始化来源 `initial_states`、checkpoint、保持触发高度/连续步数、位姿反馈增益、评价确认步数/保持秒数 |
| `model` | 预测长度 `chunk_size`、Decoder 输出层 `decoder_output_layer`、Transformer维度/层数/注意力头、骨干、dropout、输入图像尺寸；用于下一次训练 |
| `train` | 示范预算20/50、种子、更新次数、batch size、学习率、损失权重、预训练、缓存/数据加载与独立输出目录 |
| `performance` | 阶段计时、可选CUDA事件、硬件采样、训练Profiler与CPU线程数 |
| `video` | 单轮GIF保存、保存帧间隔和自动总览；不改变模型观测或控制频率 |

模型结构和输入图像尺寸在推理时读取 checkpoint，修改配置的 `model` 不会改造已有模型。训练预算自动对应相应划分和统计量。PH数据的20Hz控制频率固定；时间集成目前未实现。命令行的 `--policy`、`--steps`、`--checkpoint`、`--initial-states`、`--execution-horizon` 可覆盖配置。批量运行开始时将实际配置冻结为实验目录的 `parameters.yaml`，后续编辑原配置不会影响已启动的子进程。读取器仍兼容旧实验的可信 `.py` 配置快照；分析历史实验时以其冻结配置和源码快照为准，不用当前YAML替代当时参数。

默认使用 100 个固定随机开发初态，生成顺序见[分步准备 Lift](#分步准备-lift)。数据集保存完整模型XML、逐轮仿真状态和采样种子，并校验每个初态可准确恢复；不执行策略或筛掉困难样本。主种子确定一个固定模型，随后使用原生Lift reset采样方块xy位置、yaw和机器人初始化噪声；这是固定几何条件下的开发评测，不等同于所有模型尺寸/场景的泛化或独立最终测试。数据和同名JSON清单位于 `random_set.path`；清单的小型记录见 `experiments/lift/random_dev100/`。数据文件不随普通Git提供，重复生成会拒绝覆盖；调整数量/种子时必须使用新路径建立新版本。

随机初态评测不依赖对应示范缓存，双相机采用已验证的上下翻转、RGB和checkpoint输入尺寸约定。恢复时核对完整仿真状态，运行前核对数据集SHA256、数量和种子。旧20个验证示范初态仍可通过 `--initial-states valid` 使用，并保留缓存首帧图像方向核对。

单初态推理、批量开发评测与动画总览：

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/eval_act_one.py --output outputs/lift/act_random_single_v2
python scripts/lift/eval/run_act_validation.py --output outputs/lift/act_random100_v2
# 已完成的实验可单独拼接；若批量入口已自动生成，则不必重复执行
python scripts/lift/eval/make_eval_grid.py --input outputs/lift/act_random100_v2 --output outputs/lift/act_random100_v2_grid.gif
```

推理时设置 `ACT_PRETRAINED=0` 是为避免重复下载初始化权重，之后仍会加载 checkpoint 中的完整模型参数。

评测必须通过 `--output` 指定新实验目录。批量入口拒绝已有实验目录，单轮入口拒绝已有逐轮目录；包括失败运行在内均不自动覆盖。默认配置的策略以 `eval.policy` 为准，评测100步、100个随机开发初态；`--index 0` 为单轮在所选初态集中的索引。旧验证集使用 `--initial-states valid`。

执行长度H可用 `--execution-horizon 1` 覆盖 `eval.execution_horizon`，不传时沿用YAML。H须为正整数且不超过checkpoint预测长度K；不会改变20Hz或整轮步数。H=1/2/5对照时只改变该参数并分别使用新输出目录，例如：

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py \
  --policy act_hold --execution-horizon 1 --output outputs/lift/h_compare_v1/h1
```

最终生效的H会写入冻结的 `parameters.yaml` 和 `config.json`。

启用额外保持规则：

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py --policy act_hold --output outputs/lift/act_hold_random100_v2
```

`act_hold` 默认连续10步满足配置高度条件后，从下一步开始固定当前末端世界系位姿，并持续发送夹爪闭合命令；使用 OSC_POSE 当前缩放生成位置/旋转反馈增量，不直接锁定关节。`eval.hold_trigger_height` 为方块中心相对桌面的高度差，默认0.04米；只改变规则切换时机，原生成功高度仍固定为0.04米。切换依赖仿真物体高度真值，切换后不返回 ACT，必须标为“ACT＋保持控制器”。持续闭合不保证夹持牢固；抬升后掉落也需检查夹持姿态和滑动，不能一律归因为主动松手。规则结果不能视作纯ACT学会保持。

两种策略均记录通用 `first_lift_hold_success`；默认2秒时同时保留 `first_lift_hold_2s_success`：首次连续10步确认的抬升回溯到起点，累计连续40步（20Hz下约2秒）原生高度达标。确认时间计入40步，首次高度条件中断后重抓不抵消失败；达标40步之后的掉落不撤销已完成的2秒保持，但仍记录首次高度条件中断与最终成功。评价确认步数和保持秒数由 `eval.metric_confirmation_steps`、`eval.metric_hold_seconds` 控制；修改后应显式记录协议，指标字段不再冒称2秒。该指标只衡量高度保持，不证明稳定接触。100步内第61步为最后一个能完整观察40步的起点；更晚起点若未观察满，记为 `insufficient_window`，主成功率仍计失败，不删除分母。

每轮 `episode_XXXX/` 保存 `config.json`、`steps.csv`、`result.json` 和 `performance.json`，启用视频保存时另有 `rollout.gif`；CSV 的 `action_source` 标注 ACT 或规则动作。批量实验根目录保存日志、`config.json`、`process_status.json`、`metrics.json` 和性能汇总；汇总成功率以全部预定初态为分母，未完成与异常轮次不计成功，并单独报告。配置记录 checkpoint SHA256、代码提交与工作区状态、数据划分校验值、训练种子和评测协议。配置同时保存评测源码文本快照，以便追溯尚未提交的代码；训练种子读取checkpoint记录；旧checkpoint仅对校验值匹配的已知基线记录为42，其余缺少记录时为null。

查看某次实验汇总与进程状态（将目录替换为实际输出目录）：

```bash
python -m json.tool outputs/lift/act_hold_random100_v2/metrics.json
python -m json.tool outputs/lift/act_hold_random100_v2/process_status.json
```

`metrics.json` 的 `n`、`attempted`、`completed` 分别为计划、已尝试、正常完成轮数；`process_failures` 为未正常完成的轮数，`worker_failures` 为异常worker数，`counts`、`rates` 为各指标成功数和成功率。复用模型时，同组先完成的有效结果不会因后续轮次崩溃而被丢弃；日志路径记录在 `process_status.json` 的 `worker_log` 中。汇总在worker结束后更新，多轮复用时不一定每轮结束就立即刷新。运行中成功率仍以全部计划轮数为分母，等所有轮次结束后再作为最终结果使用。

`hold_status_counts` 区分成功、首次确认后高度条件中断、观察窗口不足和未确认抬升。`insufficient_window` 表示尚未观察满要求时长，不等于已发生掉落；即使 `success_final` 为真也不能补算保持成功。`no_confirmed_lift` 不自动等于抓空，应继续查看 `success_any`、高度、夹爪及视频。不同策略应使用同一组初态作配对比较；不同初态集上的百分比不能直接解释为优化收益。

批量推理全部结束后自动按本次实验的初态顺序，每20轮生成一份4行×5列同步动画，保存在实验目录的 `grid_001.gif`、`grid_002.gif` 等。最后一组不足20轮保留空格，失败或缺失轮次在原位标记 `MISSING/FAILED`；较短动画结束后保持末帧。标签 `H`、`S`、`F` 分别表示首次抬升保持配置时长、连续10步和最终成功，旧结果缺少H时显示 `-`。拼接不改变评测数据，拒绝覆盖已有总览。

已有实验可手动拼接，无需重新推理：

```bash
python scripts/lift/eval/make_eval_grid.py --input outputs/lift/act_hold_random100_v2 --output outputs/lift/manual_overview.gif
```

可选 `--output outputs/lift/overview.gif` 自定义文件名，多组时自动命名为 `overview_001.gif` 等。读取本次 `config.json` 的 `episode_ids`，旧实验回退到 `process_status.json` 或已有 episode 目录，不依赖当前数据划分。批量进程若尚未退出，手动拼接可能包含尚未完成的位置，应等待推理结束。

无需仿真即可检查指标边界：

```bash
python tests/lift/test_lift_protocol.py
python tests/lift/test_project_config.py
```

批量 `metrics.json` 的 `lift_latency` 汇总抬升所需控制步数：`first_success_step` 是首次原生高度达标，`first_lift_step` 是首次连续确认抬升的回溯起点，`first_lift_confirmation_step` 是确认完成步。各项报告已观测轮数、未观测或未完成轮数、均值/中位数/最小/最大步数及均值/中位秒数（20Hz下步数除20）；无观测时统计为null。均值只针对达到对应条件的轮次，必须连同成功率解读，不能将其当全部初态的平均完成时间。逐轮字段已存在，新增汇总仅适用于新评测；旧结果可离线复算，不必重跑或改写原文件。

### 性能测量与加速

速度选项也在 `configs/lift/default.yaml`：训练支持内存缓存、DataLoader预取、固定页内存、异步传输、混合精度；评测支持有限轮次模型复用、多worker、inference_mode和视频保存开关。当前默认使用FP32及完整视频；worker数、模型复用与inference_mode以YAML为准，计时单独输出为 `performance.json`，不修改成功指标。编译为实验选项，效果需要另测。

正式训练/评测直接运行原入口，不经过测速脚本。可先在现有YAML分组中修改以下字段（其余训练与评测参数保留）：

```yaml
train:
  output: outputs/lift/act_lift20_cached_v1  # 新目录；使用缓存前确认内存充足
  cache_mode: processed_ram
  num_workers: 0                      # 内存缓存不与多worker同时开启
  pin_memory: true
  non_blocking_transfer: true
  precision: fp32

eval:
  precision: fp32
  episodes_per_worker: 5              # 复用模型；每轮仍重建环境
  num_workers: 1                      # 可单独比较2；复用＋并行组合需另测
  episode_limit: null                 # 正式随机开发评测使用全部100初态

video:
  save_rollout: true
  auto_make_grids: true
```

训练运行 `ACT_PRETRAINED=1 python scripts/lift/train/train_act_lift.py`；评测运行 `MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py --policy act_hold --output outputs/lift/act_hold_optimized_v1`。评测checkpoint路径仍须指向希望评价的实际模型；纯ACT使用 `--policy act`。以上配置示例没有自动修改默认值，混合精度和编译需单独核对效果。

自动对照使用相同任务、独立输出与交替顺序：

```bash
ACT_PRETRAINED=0 python scripts/lift/tools/benchmark_speed.py --kind train --variants baseline,cache,workers --updates 200 --repeats 3 --output outputs/lift/speed_train_v1
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/tools/benchmark_speed.py --kind eval --policy act_hold --variants baseline,reuse --episodes 10 --repeats 3 --no-video --output outputs/lift/speed_eval_check_v1
```

测速专用的方案、重复次数、更新数、初态数量和输出目录仍在命令行指定，不写入统一YAML；测速脚本会为各方案生成实际配置，不能用当前YAML推断测速时的最终参数。

查看各测速目录的 `comparison.json`；速度比是“基线总耗时中位数÷该方案总耗时中位数”，大于1表示更快。1.276倍对应约21.6%的耗时减少，不能把两者混用。同时核对完成情况、训练实际更新数与验证误差、推理配对指标及动作差异；总耗时包含启动和输出，不等于纯模型前向时间。`--no-video` 对两侧共同关闭保存，仍保留双相机观测和全部仿真步数。对并行方案同时报告批量吞吐和单轮延迟，重叠阶段的累计时间不能直接相加。重复同一批初态用于测速度稳定性，不会增加独立初态数量。可先小规模测速，再用100初态验证正确性。选项、硬件监控、计时含义及限制见 [性能对照说明](docs/lift/PERFORMANCE.md)。

### 可选的脚本专家

`scripts/lift/experts/` 中的历史专家有独立入口，默认将报告与动画写到 `outputs/lift/experts/<脚本名>/`。可用 `--output` 指定新目录。`collect_lift.py` 另接受 `--data-dir`，默认 `data/lift/lift_aligned_v1`，已有数据需另选路径。自采示范的状态为 7 维关节与 2 维夹爪，不可用于上文的 PH 训练。这些脚本不会随完整入口启动。

### 单物体跨类型评测

可用本次 50 条示范的训练产物，通过 `--checkpoint outputs/lift/ph50_h2_new/train/checkpoint.pt` 显式选择自训模型。每轮物体固定为方块、圆柱或球，测试零样本泛化。独立生成配对初态、恢复后核验真实几何，同时保留原生高度指标与新增最低点离桌指标；用法和边界见 [跨物体评测](docs/lift/OBJECT_GENERALIZATION.md)。

### 阶段转换诊断

在现有评测命令上添加 `--phase-diagnostics --episode-ids 11,56`，可仅重放指定初态并保存完整动作块和物理状态。`--episode-ids` 是所选random/valid集合的实际编号，顺序保留；不能同时设置 `eval.episode_limit`。单轮入口的 `--index` 则是筛选后列表中的索引。默认关闭诊断，不改变控制和评价协议。

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py \
  --policy act_hold --execution-horizon 2 \
  --checkpoint outputs/lift/act_lift50_s42_v1/checkpoint.pt \
  --episode-ids 11,56,13,75,94,99,0,2,3 --phase-diagnostics \
  --output outputs/lift/phase_diagnostics50_h2_new
```

每轮额外保存 `predictions.jsonl`（完整归一化/反归一化/裁剪后K×7动作和本轮选中偏移）、`physical_states.jsonl`（步前/步后姿态、夹爪速度/内部目标、手指/指垫与方块及桌面接触）、`diagnostics_metadata.json`（精确几何映射和采样口径）。`t` 表示预测前已执行步数，预测第 `k` 行对应控制步 `t+k+1`；规则动作不伪装成预测块。接触仅控制步边界采样，不能代表全部物理子步或证明夹稳。数据逐条落盘，异常时保留已记录内容；输出必须为新目录。

```bash
python scripts/lift/eval/analyze_phase_diagnostics.py \
  --input outputs/lift/phase_diagnostics50_h2_new \
  --reference outputs/lift/act_lift50_s42_h2_random100_v1 \
  --output outputs/lift/phase_diagnostics50_h2_new_analysis
```

分析生成预测夹爪热图、闭合偏移与物理时序图及 `summary.json`，并核对记录动作与实际执行动作一致。可选 `--reference` 逐字段检查与历史CSV及result的一致性，不传则只分析当前记录。按失败现象选择的子集用于诊断，不能据其计算总体成功率；诊断开销也不能作为推理速度结论。

### 50 条示范与 H=2 的历史诊断

[参数对照汇总](docs/lift/EXPERIMENT_SUMMARY.md)与 [H=5 对照](experiments/lift/budget50_h5_v1/REPORT.md)按各自的评测初态和保持协议解读。查看内部量时，先读[数据流](docs/lift/ACT50_H2_DATAFLOW.md)，再查[张量索引](docs/lift/ACT50_H2_TENSOR_INDEX.md)。

`scripts/lift/tools/inspect_act_dataflow.py` 是专用于历史 H=2 权重的诊断入口。新训练的同名目录无法替代历史归档。它校验指定 checkpoint 的 SHA256，需要该轮冻结配置和配套的训练缓存、原始日志、随机初态、CUDA 与相机环境。准备齐全后使用新目录采集 0、11、75 号样本和训练副本的单步诊断。

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/tools/inspect_act_dataflow.py \
  --config outputs/lift/act_lift50_s42_h2_random100_v1/parameters.yaml \
  --output outputs/lift/act50_h2_diagnostic_new
```

## Push-T

### 第三方源码与设备

完整的三维环境需要 RoboDojo 及其嵌套子模块。新检出时按仓库固定版本初始化，已有检出先检查本地补丁状态。

```bash
git submodule update --init --recursive -- third_party/pusht/RoboDojo
git submodule status --recursive
```

子模块指针只固定上游提交，补丁和仿真资产需另外准备。请依次完成以下准备。

1. 用仿真环境按 [Isaac Lab 兼容性](docs/pusht/ISAACLAB_COMPATIBILITY.md)、[CuRobo](docs/pusht/CUROBO_SETUP.md) 和 [设备与客户端](docs/pusht/DEVICE_AND_CLIENT.md) 核对依赖和补丁。设备路由补丁与 Isaac Lab 依赖补丁均需应用，已有补丁用文档中的反向检查确认。策略服务使用独立环境。运行以下源码检查时无需载入 Isaac。
2. 按[资产与规划器](docs/pusht/ASSETS_AND_PLANNER.md)准备官方场景、`Assets` 链接和本机 X5 规划配置。移动目录后需重新核对 `curobo.yml` 的路径。
3. 保留固定的 XPolicyLab 检出即可。项目入口会[按模型选择 Decoder 层](docs/pusht/DATA_AND_ACT.md#decoder末层输出修复)。源码检查识别原版和已有历史末层补丁，策略服务另行核对实际权重与训练配置。

```bash
python scripts/pusht/checks/check_environment.py --role sources
```

### 选择解释器和 GPU

下面以训练和仿真共用 Python 3.11、策略服务使用 Python 3.10 为例。分别在两个环境中完成[公共准备](#公共准备)，用 `python -c 'import sys; print(sys.executable)'` 查看各自的解释器路径。回到训练与仿真环境，在同一个 Bash 中设置变量。策略和仿真要用两张不同的 GPU，默认要求各自显存占用不超过 9 MiB，利用率为 0%。

```bash
SIM_PYTHON=$(python -c 'import sys; print(sys.executable)')
read -r -p "策略环境的 Python 可执行文件路径 " POLICY_PYTHON
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
read -r -p "策略卡完整 UUID " POLICY_GPU_UUID
read -r -p "仿真卡完整 UUID " SIM_GPU_UUID
read -r -p "仿真卡同一行的物理编号 " SIM_GPU_INDEX
```

策略服务启动时要求 torch 缓存已有 `checkpoints/resnet18-f37072fd.pth`。若尚未准备，可在允许联网的机器上用以下命令准备 torchvision 的初始化缓存。离线机器请将缓存放到对应解释器的 `torch.hub.get_dir()` 下。训练与服务若使用不同缓存目录，两侧都要准备。

```bash
"$POLICY_PYTHON" -c 'from torchvision.models import resnet18, ResNet18_Weights; resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)'
```

仿真进程需要保留物理设备编号，请在没有预设 `CUDA_VISIBLE_DEVICES` 重映射的 Shell 中操作。录像依赖支持 libx264 的 ffmpeg。仅物理仿真卡 0 可以选用 `--isolate-cuda`，还需 vulkaninfo。依次检查各环境。`--role sim` 默认检查开发布局，可追加 `--group final_test` 检查最终组场景路径。检查不启动仿真或策略服务，不读取训练示范。

```bash
python scripts/pusht/checks/check_environment.py --role train --gpu-uuid "${POLICY_GPU_UUID:?}"
"${POLICY_PYTHON:?}" scripts/pusht/checks/check_environment.py --role policy --gpu-uuid "${POLICY_GPU_UUID:?}"
"${SIM_PYTHON:?}" scripts/pusht/checks/check_environment.py --role sim \
  --gpu-uuid "${SIM_GPU_UUID:?}" --sim-index "${SIM_GPU_INDEX:?}"
```

### 仿真与通信检查

以下诊断按需运行。沿用上节设置的变量，先用 `nvidia-smi` 检查空闲 GPU。请使用新的输出目录。

```bash
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
"${SIM_PYTHON:?}" scripts/pusht/checks/check_task_interfaces.py \
  --output outputs/pusht/checks/task_interfaces_new \
  --device-id "${SIM_GPU_INDEX:?}" --gpu-uuid "${SIM_GPU_UUID:?}"
```

入口检查 GPU 身份和占用，并拒绝已有输出目录。诊断包含三次固定布局重置、静置记录和左右臂与夹爪的小幅动作。结果只用于接口检查，具体条件见[检查协议](docs/pusht/TASK_INTERFACE_CHECK.md)。

在独立的 XPolicyLab 策略环境中，用确定性假策略检查本机 WebSocket、RGB 与 14 维动作传输。

```bash
"${POLICY_PYTHON:?}" scripts/pusht/checks/check_policy_transport.py --output outputs/pusht/checks/ws_transport_new
```

需要接入 Isaac EvalEnv 时，配对运行 `scripts/pusht/checks/serve_dummy_policy.py` 和 `scripts/pusht/checks/check_eval_link.py`。双进程命令及 GPU 约束见[设备与客户端说明](docs/pusht/DEVICE_AND_CLIENT.md)。单步通信检查无需 ACT 权重。

### 示范与 ACT 数据接口

**训练示范和仿真资产分开准备。** [场景资产](docs/pusht/ASSETS_AND_PLANNER.md#新检出的场景准备)放在 `data/pusht/robodojo_assets/`，供 Isaac 加载机器人、物体和布局。下表的 HDF5 示范放在 `data/pusht/robodojo_demos/`，供训练和验证读取。只做离线训练时可以先准备示范，完整闭环需要两类资源。

选择一行，打开对应下载命令，在仓库根目录执行。命令直接读取[固定划分](configs/pusht/splits_v1.json)和数据版本，无需手抄编号。

| 目标 | 所需示范 | 下载命令 |
|---|---|---|
| 正式训练 `train20` | 20 条训练 + 20 条验证 | [下载 40 条](docs/pusht/DATA_AND_ACT.md#下载-train20) |
| 正式训练 `train50` | 50 条训练 + 20 条验证 | [下载 70 条](docs/pusht/DATA_AND_ACT.md#下载-train50) |
| 仅调试接口或短训练 | 训练池中的 0、1 号 | [下载 2 条](docs/pusht/DATA_AND_ACT.md#仅下载调试示范) |

`train50` 包含 `train20`，两者共用 `valid20`。准备好 70 条后即可使用两种预算。两种训练都不使用 `heldout20`。正式训练请继续做[训练前检查](#push-t-训练前检查)。

<details>
<summary>可选检查 0、1 号示范的状态和动作形状</summary>

`mlpj.pusht.act_data` 按指定编号读取示范，使用同索引动作块和官方 RGB 解码。`mlpj.pusht.act_dataset.PushTACTDataset` 返回图像、状态、动作和填充掩码。下面用训练池的两条示范检查状态与动作形状，同时把 XPolicyLab 源码根加入该进程的导入路径。

```bash
PYTHONPATH="third_party/pusht/RoboDojo/XPolicyLab${PYTHONPATH:+:$PYTHONPATH}" python - <<'PY'
from mlpj.pusht.act_data import load_joint_episodes
base = "data/pusht/robodojo_demos/1127bda94f17/data/RoboDojo/push_T/arx_x5/data"
for episode_id, (state, action) in load_joint_episodes(base, [0, 1]).items():
    print(episode_id, state.shape, action.shape)
PY
```

每条示范的状态和动作形状都应为 `(T, 14)`，同一条示范的帧数 `T` 应相同。

</details>

### Push-T 训练前检查

在准备好 XPolicyLab 源码和训练依赖的 Python 环境中，**只执行与训练预算对应的一组命令**。`--prepare-only` 可以在 CPU 上运行，无需传 GPU UUID。`--updates 1` 和 `--val-every 1` 是训练入口要求的参数，此模式不会更新模型。每次检查都需使用新目录。

**检查 train20 的 40 条示范**

```bash
check_dir=outputs/pusht/checks/train20_prepare_new
python scripts/pusht/train/train_act.py --budget train20 --prepare-only \
  --updates 1 --val-every 1 --output "$check_dir" &&
  python -m json.tool "$check_dir/result.json"
```

**检查 train50 的 70 条示范**

```bash
check_dir=outputs/pusht/checks/train50_prepare_new
python scripts/pusht/train/train_act.py --budget train50 --prepare-only \
  --updates 1 --val-every 1 --output "$check_dir" &&
  python -m json.tool "$check_dir/result.json"
```

命令正常退出后，确认 `result.json` 中的 `ok` 和 `prepared` 均为 `true`，`budget` 与所选预算相同，`train_count` 为 20 或 50，`valid_count` 为 20，`train_frames` 大于 0。出现 `缺少episode` 时，按[缺失文件处理](docs/pusht/DATA_AND_ACT.md#检查失败时如何处理)补齐后，换一个 `check_dir` 重试。

该检查覆盖所选示范的关节状态和动作，记录本地 SHA256，未与官方哈希比对，也未逐帧解码三路图像。[具体检查范围](docs/pusht/DATA_AND_ACT.md#训练前检查的范围)列出了各项限制。`check_environment.py` 和 `--dry-run` 都不读取训练示范，完整入口也不会单独执行这次 CPU 预检。

### 完整运行 Push-T

完成[对应预算的训练前检查](#push-t-训练前检查)并准备好场景资产后，使用[上面设置的变量](#选择解释器和-gpu)。下面选择 20 条示范、10,000 次更新、每 500 次更新验证一次，使用绝对关节动作和 H=50。训练结束后，选用 `valid20` 有效动作平均 L1 最低的 `best` 模型，依次运行全部 10 个开发布局。正式运行前可在命令末尾加 `--dry-run`。

```bash
pusht_devices=(
  --policy-python "${POLICY_PYTHON:?}" --sim-python "${SIM_PYTHON:?}"
  --policy-gpu "${POLICY_GPU_UUID:?}" --sim-gpu "${SIM_GPU_UUID:?}"
  --sim-index "${SIM_GPU_INDEX:?}"
)
python scripts/pusht/tools/run_experiment.py "${pusht_devices[@]}" \
  --budget train20 --decoder-output-layer -1 --updates 10000 --val-every 500 --execution-horizon 50 \
  --output outputs/pusht/act20_new
```

入口先分别检查训练、策略和仿真环境。默认用当前 Python 和策略卡训练，训练进程退出后再启动策略服务与仿真客户端。可通过 `--train-python` 和 `--train-gpu` 改用独立训练环境与设备。`--budget train50` 需要相应示范和另一输出目录。该入口只运行开发组。

```bash
python -m json.tool outputs/pusht/act20_new/run.json
python -m json.tool outputs/pusht/act20_new/train/result.json
python -m json.tool outputs/pusht/act20_new/development/result.json
```

先检查训练 `ok` 和 `training_complete`，再看 `best_update`、`best_valid_l1`。开发组预期 `planned_denominator = attempted = completed = 10`。关注 `native_success_rate`、`coverage_success_rate` 和 `joint_success_rate`。异常时查 `failed_layouts`、`unattempted_layouts` 与 `layout_XX/server.log`、`layout_XX/client.log`。可在对应的 `layout_XX/client/head.mp4` 查看头部相机视频。

### 分步训练 Push-T

用 `scripts/pusht/checks/check_act_batch.py` 检查单批次计算。下方短训练用示范 0 训练并计算统计量，用示范 1 做固定帧检查。两条示范都在正式训练池，不能据此报告 valid20 成绩。运行前重新核对空闲 GPU 的 UUID。

```bash
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
python scripts/pusht/train/train_act_smoke.py \
  --gpu-uuid "${POLICY_GPU_UUID:?}" --output outputs/pusht/act_smoke_new \
  --updates 20 --val-every 10
```

短训练脚本冻结配置和源码、固定验证帧和随机数，按有效动作元素计算平均 L1，并检查 checkpoint 保存和重载。

正式训练选择与[训练前检查](#push-t-训练前检查)相同的预算，设置实际的更新次数、验证间隔、全新输出目录和 `--gpu-uuid`。按[训练说明](docs/pusht/DATA_AND_ACT.md)选择相应的动作表示与 Decoder 输出层。仅用选定训练示范的真实帧计算统计量，动作与状态使用同一帧索引。`valid20` 用于选模，`heldout20` 保留。上游 ACT 训练入口使用不同的数据索引及统计约定。

只做训练时可单独执行下方命令，再按[双端评测协议](docs/pusht/EVAL_PROTOCOL.md)指定该训练目录。已用完整入口训练时无需重复执行。

```bash
python scripts/pusht/train/train_act.py --budget train20 --decoder-output-layer -1 --updates 10000 --val-every 500 \
  --gpu-uuid "${POLICY_GPU_UUID:?}" --output outputs/pusht/train/act20_new
```

训练默认每 100 次更新报告窗口平均损失和梯度范数。每次验证后更新 `training_curves.png`，逐次指标保存在 `metrics.jsonl`。补图使用 `scripts/pusht/train/plot_act_metrics.py --run-dir outputs/pusht/act20_new/train`。`scripts/pusht/train/overfit_act_batch.py` 用于首层与末层的单批次对照，详见[过拟合检查](docs/pusht/DATA_AND_ACT.md#固定单batch过拟合对照入口)。

### 闭环评测

调参期间只运行开发布局 0–9。待模型、H 和评分协议冻结后，在同一 Bash 中沿用 `pusht_devices`，显式启动最终测试。以下命令使用完整入口产生的训练目录。若已换终端，先重新设置解释器、GPU 和数组。执行前重新确认两张 GPU 空闲。

```bash
"${SIM_PYTHON:?}" scripts/pusht/checks/check_environment.py --role sim --group final_test
"${SIM_PYTHON:?}" scripts/pusht/eval/eval_act_final.py "${pusht_devices[@]}" \
  --checkpoint-dir outputs/pusht/act20_new/train --execution-horizon 50 \
  --output outputs/pusht/act20_final_new
python -m json.tool outputs/pusht/act20_final_new/result.json
```

最终入口固定按顺序运行布局 10–29，使用 `best`，每轮最多 600 步，不接受布局子集。正式分母固定为 20，出现进程异常会停止并保留未运行布局。布局和示范独立编号，备用布局 30–54 留给独立诊断。已有训练目录可按[开发组与最终测试组](docs/pusht/EVAL_PROTOCOL.md#开发组与最终测试组)单独启动任一组。

用 `scripts/pusht/checks/check_act_deployment.py` 对比项目推理与 XPolicyLab 适配器，精度约束见[部署对照](docs/pusht/ACT_DEPLOYMENT_CHECK.md)。[真实策略短回合](docs/pusht/ACT_EVAL_LINK.md)配对运行 `scripts/pusht/checks/serve_act_policy.py` 和 `scripts/pusht/checks/check_act_eval_link.py`。默认执行一个动作。若要跨越 50 步预测块边界，服务端传 `--max-actions 51`，仿真端传 `--steps 51`。

正式单布局入口为 `scripts/pusht/eval/eval_act_one.py`。依照[双端运行命令与评分协议](docs/pusht/EVAL_PROTOCOL.md)启动独立服务和仿真客户端。两端显式选择同一 `--checkpoint best`，核对权重和统计量哈希。服务端设置 `--evaluation --max-actions 600`，并显式给出 `--execution-horizon`。模型预测 50 个动作，客户端每次请求并执行 1 个动作。服务端 H=1 时逐步重预测，H=50 时可复用整个动作块。

开发组入口 `scripts/pusht/eval/eval_act_development.py` 需要分别指定两个解释器和两个不同的 GPU。布局编号独立于示范编号。开发布局为 0–9，最终测试布局为 10–29，备用布局为 30–54。

持续覆盖要求连续 10 个动作后覆盖率均至少为 80%，且物体相对初始高度的抬升均不超过 10 mm。分别报告原生成功、持续覆盖和两者同时成功。原生提前结束造成的观察窗口不足需单列。

### 其他实验协议

- [固定布局 92](experiments/pusht/fixed_layout92_act_v1/README.md) 使用单示范权重。入口默认定位仓库子模块。历史训练需要原始 373 帧示范，部分融合实验还依赖历史离线报告和预测缓存。
- [多布局混合策略](docs/pusht/DIVERSE_TRAINING_AND_INFERENCE.md)的 1,000 / 1,500 步延时诊断与 600 步评测分开统计。
- [ACT 姿态先验配对消融](experiments/pusht/act_prior_ablation_v1/FROZEN_PLAN.md)比较同一布局下开启和关闭先验的影响。冻结表引用的运行清单位于原实验机，仓库提供[诊断输入校验清单](configs/pusht/diverse_diagnostic_inputs.json)。

## 自动化测试

在所选环境注册源码包后，从仓库根目录分别运行。Push-T 设备路由检查需要先核对 [RoboDojo 补丁](env/pusht/README.md)，其余依赖见[分任务测试](docs/REPOSITORY_LAYOUT.md#分任务测试)。

```bash
python -m pytest -q tests/common
python -m pytest -q tests/lift
python -m pytest -q -rs tests/pusht
```

每条命令使用独立 Python 进程。单元测试检查数据、控制、指标与错误处理。真实相机、训练和闭环验证分别按对应任务的步骤执行。

## 文件管理

代码、配置、数据划分和小型结果记录使用 Git 管理。下载数据与训练缓存按任务放在 `data/lift/` 和 `data/pusht/`，权重、逐轮日志和视频分别写入 `outputs/lift/` 和 `outputs/pusht/`。这些大文件默认由 `.gitignore` 排除。

需要共享模型和完整评测附件时，可单独发布资源，并在文档中记录下载地址、对应代码版本及文件校验值。
