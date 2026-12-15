# Lift 运行指南

先完成[公共准备](../../README.md#公共准备)。下列命令均从仓库根目录运行。请依次检查物理、相机和模型，再准备示范。使用完整入口时可以跳过单独列出的分步训练与开发评测。

## 基础检查

在 Lift 环境中先检查依赖，再依次验证无相机仿真、相机渲染和模型计算。

```bash
python scripts/lift/checks/check_environment.py
python scripts/lift/checks/test_lift.py
MUJOCO_GL=glfw python scripts/lift/checks/test_lift_camera.py --output outputs/lift/checks/camera_new
ACT_PRETRAINED=0 python scripts/lift/checks/test_act_model.py
```

环境检查可指定 `--stage prepare`、`--stage train` 或 `--stage eval` 单查一段。相机检查将保存原图和上下翻转图，已有图片需要换目录。`MUJOCO_GL=glfw` 指定图形后端，需要可用的显示环境。无显示服务器应根据驱动和系统条件配置适合的离屏渲染方式。

## 数据准备

### 数据来源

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

## 完整运行 Lift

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

## 分步准备 Lift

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

## ACT 源码

适配版本 `third_party/lift/act_lift/` 已随仓库提供，包含 Panda 任务使用的模型文件、许可证和上游说明。训练和评测直接使用它。[来源说明](../../THIRD_PARTY_NOTICES.md#act)列出修改范围。

仅复核适配过程时，需要将 [ACT 上游](https://github.com/tonyzhaozh/act) 的 `742c753c0d4a5d87076c8f69e5628c79a8cc5488` 检出到 `third_party/lift/act/`。下方命令另建副本，拒绝覆盖已有目录。训练仍读取仓库提供的版本。

```bash
python scripts/lift/tools/adapt_act.py --output outputs/lift/checks/act_lift_new
```

## 分步训练 Lift

训练样本、模型逐层张量、动作执行和评价的完整关系见 [ACT数据流说明](ACT50_H2_DATAFLOW.md)，其中区分历史实验记录与新采集的内部量。

第一条命令可选，用于短训练检查。第二条命令使用默认 20 条示范和 YAML 的输出目录。

```bash
ACT_PRETRAINED=0 python scripts/lift/train/train_act_smoke.py --output outputs/lift/smoke_new
ACT_PRETRAINED=1 python scripts/lift/train/train_act_lift.py
```

`ACT_PRETRAINED=1` 在创建模型时加载 ImageNet 视觉骨干权重。`0` 表示不加载该初始化。训练参数和输出目录统一在 `configs/lift/default.yaml`，也可通过 `--config configs/lift/your_experiment.yaml` 指定配置副本。

训练入口拒绝复用已有输出目录。`--budget 20|50` 和 `--output DIR` 可覆盖 YAML，实际值写入训练目录的 `parameters.yaml` 和 `config.json`。只训练 50 条示范时，可直接使用下方命令，跳过默认 20 条训练。

```bash
ACT_PRETRAINED=1 python scripts/lift/train/train_act_lift.py \
  --budget 50 --decoder-output-layer 0 --output outputs/lift/ph50_train_new
```

接着用新训练目录中的参数副本进行 H=2 评测。

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py \
  --config outputs/lift/ph50_train_new/parameters.yaml \
  --policy act_hold --execution-horizon 2 \
  --output outputs/lift/ph50_eval_h2_new
```

## 推理与评测

默认 `eval.checkpoint: null` 会解析为 `train.output/checkpoint.pt`。按原始默认 YAML 训练后，路径为 `outputs/lift/act_lift20_config_v1/checkpoint.pt`。只给训练命令传 `--output` 不会改写原 YAML。独立评测的查找顺序为命令行 `--checkpoint`、所选 YAML 的显式权重路径、该 YAML 的训练目录。建议直接传 `--config <训练目录>/parameters.yaml`，确保跟随本次训练。

本节未显式指定模型的命令以默认 20 条训练为前提。若使用完整入口的 50 条模型，请追加 `--config outputs/lift/ph50_h2_new/train/parameters.yaml`，或使用对应权重路径。

统一修改 [configs/lift/default.yaml](../../configs/lift/default.yaml) 中的参数：

| 配置分组 | 可调整内容 |
| --- | --- |
| `random_set` | 固定随机初态数量 `count`、主种子 `seed`、数据集路径 `path` |
| `eval` | 总步数 `steps`、执行长度 `execution_horizon`、策略 `policy`、初始化来源 `initial_states`、checkpoint、保持触发高度/连续步数、位姿反馈增益、评价确认步数/保持秒数 |
| `model` | 预测长度 `chunk_size`、Decoder 输出层 `decoder_output_layer`、Transformer维度/层数/注意力头、骨干、dropout、输入图像尺寸。用于下一次训练 |
| `train` | 示范预算20/50、种子、更新次数、batch size、学习率、损失权重、预训练、缓存/数据加载与独立输出目录 |
| `performance` | 阶段计时、可选CUDA事件、硬件采样、训练Profiler与CPU线程数 |
| `video` | 单轮GIF保存、保存帧间隔和自动总览。不改变模型观测或控制频率 |

模型结构和输入图像尺寸在推理时读取 checkpoint，修改配置的 `model` 不会改造已有模型。训练预算自动对应相应划分和统计量。PH数据的20Hz控制频率固定。命令行的 `--policy`、`--steps`、`--checkpoint`、`--initial-states`、`--execution-horizon` 可覆盖配置。批量运行开始时将实际配置冻结为实验目录的 `parameters.yaml`，后续编辑原配置不会影响已启动的子进程。读取器仍兼容旧实验的可信 `.py` 配置快照。分析历史实验时以其冻结配置和源码快照为准，不用当前YAML替代当时参数。

默认使用 100 个固定随机开发初态，生成顺序见[分步准备 Lift](#分步准备-lift)。数据集保存完整模型XML、逐轮仿真状态和采样种子，并校验每个初态可准确恢复。不执行策略或筛掉困难样本。主种子确定一个固定模型，随后使用原生Lift reset采样方块xy位置、yaw和机器人初始化噪声。这是固定几何条件下的开发评测，不等同于所有模型尺寸/场景的泛化或独立最终测试。数据和同名JSON清单位于 `random_set.path`。数据文件不随普通Git提供，重复生成会拒绝覆盖。调整数量/种子时必须使用新路径建立新版本。

随机初态评测不依赖对应示范缓存，双相机采用已验证的上下翻转、RGB和checkpoint输入尺寸约定。恢复时核对完整仿真状态，运行前核对数据集SHA256、数量和种子。`--initial-states valid` 选取 20 个验证示范初态，并核对缓存首帧的图像方向。`--initial-states heldout` 仅在参数冻结后选取 20 个保留示范初态。它读取官方 HDF5 和示范编号映射，检查训练与归一化编号，无需为保留集生成训练缓存。

时间集成默认关闭。单轮和批量评测均支持 `--temporal-ensemble --te-window 10 --te-m 0.01 --te-gripper average`，或用 `--no-temporal-ensemble` 关闭。每个 worker 读取冻结配置，跨回合复用模型时会清空预测历史。规则接管后不再融合。详见[时间集成与保留集对照](../../experiments/lift/temporal_ensemble/README.md)与[接管前双指垫接触诊断](../../experiments/lift/contact_diagnostics/README.md)。

单初态推理、批量开发评测与动画总览：

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/eval_act_one.py --output outputs/lift/act_random_single_v2
python scripts/lift/eval/run_act_validation.py --output outputs/lift/act_random100_v2
# 已完成的实验可单独拼接。若批量入口已自动生成，则不必重复执行
python scripts/lift/eval/make_eval_grid.py --input outputs/lift/act_random100_v2 --output outputs/lift/act_random100_v2_grid.gif
```

推理时设置 `ACT_PRETRAINED=0` 是为避免重复下载初始化权重，之后仍会加载 checkpoint 中的完整模型参数。

评测必须通过 `--output` 指定新实验目录。批量入口拒绝已有实验目录，单轮入口拒绝已有逐轮目录。包括失败运行在内均不自动覆盖。默认配置的策略以 `eval.policy` 为准，评测100步、100个随机开发初态。`--index 0` 为单轮在所选初态集中的索引。旧验证集使用 `--initial-states valid`。

执行长度H可用 `--execution-horizon 1` 覆盖 `eval.execution_horizon`，不传时沿用YAML。H须为正整数且不超过checkpoint预测长度K。不会改变20Hz或整轮步数。H=1/2/5对照时只改变该参数并分别使用新输出目录，例如：

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py \
  --policy act_hold --execution-horizon 1 --output outputs/lift/h_compare_v1/h1
```

最终生效的H会写入冻结的 `parameters.yaml` 和 `config.json`。

启用额外保持规则：

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py --policy act_hold --output outputs/lift/act_hold_random100_v2
```

`act_hold` 默认连续10步满足配置高度条件后，从下一步开始固定当前末端世界系位姿，并持续发送夹爪闭合命令。使用 OSC_POSE 当前缩放生成位置/旋转反馈增量，不直接锁定关节。`eval.hold_trigger_height` 为方块中心相对桌面的高度差，默认0.04米。只改变规则切换时机，原生成功高度仍固定为0.04米。切换依赖仿真物体高度真值，切换后不返回 ACT，必须标为“ACT＋保持控制器”。持续闭合不保证夹持牢固。抬升后掉落也需检查夹持姿态和滑动，不能一律归因为主动松手。规则结果不能视作纯ACT学会保持。

两种策略均记录通用 `first_lift_hold_success`。默认2秒时同时保留 `first_lift_hold_2s_success`：首次连续10步确认的抬升回溯到起点，累计连续40步（20Hz下约2秒）原生高度达标。确认时间计入40步，首次高度条件中断后重抓不抵消失败。达标40步之后的掉落不撤销已完成的2秒保持，但仍记录首次高度条件中断与最终成功。评价确认步数和保持秒数由 `eval.metric_confirmation_steps`、`eval.metric_hold_seconds` 控制。修改后应显式记录协议，指标字段不再冒称2秒。该指标只衡量高度保持，不证明稳定接触。100步内第61步为最后一个能完整观察40步的起点。更晚起点若未观察满，记为 `insufficient_window`，主成功率仍计失败，不删除分母。

每轮 `episode_XXXX/` 保存 `config.json`、`steps.csv`、`result.json` 和 `performance.json`，启用视频保存时另有 `rollout.gif`。CSV 的 `action_source` 分别用 `act`、`act_te`、`hold_rule` 标注原始 ACT、时间集成和规则动作。批量实验根目录保存日志、`config.json`、`process_status.json`、`metrics.json` 和性能汇总。汇总成功率以全部预定初态为分母，未完成与异常轮次不计成功，并单独报告。配置记录 checkpoint SHA256、代码提交与工作区状态、数据划分校验值、训练种子和评测协议。配置同时保存评测源码文本快照，以便追溯尚未提交的代码。训练种子读取checkpoint记录。旧checkpoint仅对校验值匹配的已知基线记录为42，其余缺少记录时为null。

查看某次实验汇总与进程状态（将目录替换为实际输出目录）：

```bash
python -m json.tool outputs/lift/act_hold_random100_v2/metrics.json
python -m json.tool outputs/lift/act_hold_random100_v2/process_status.json
```

`metrics.json` 的 `n`、`attempted`、`completed` 分别为计划、已尝试、正常完成轮数。`process_failures` 为未正常完成的轮数，`worker_failures` 为异常worker数，`counts`、`rates` 为各指标成功数和成功率。复用模型时，同组先完成的有效结果不会因后续轮次崩溃而被丢弃。日志路径记录在 `process_status.json` 的 `worker_log` 中。汇总在worker结束后更新，多轮复用时不一定每轮结束就立即刷新。运行中成功率仍以全部计划轮数为分母，等所有轮次结束后再作为最终结果使用。

`hold_status_counts` 区分成功、首次确认后高度条件中断、观察窗口不足和未确认抬升。`insufficient_window` 表示尚未观察满要求时长，不等于已发生掉落。即使 `success_final` 为真也不能补算保持成功。`no_confirmed_lift` 不自动等于抓空，应继续查看 `success_any`、高度、夹爪及视频。不同策略应使用同一组初态作配对比较。不同初态集上的百分比不能直接解释为优化收益。

批量推理全部结束后自动按本次实验的初态顺序，每20轮生成一份4行×5列同步动画，保存在实验目录的 `grid_001.gif`、`grid_002.gif` 等。最后一组不足20轮保留空格，失败或缺失轮次在原位标记 `MISSING/FAILED`。较短动画结束后保持末帧。标签 `H`、`S`、`F` 分别表示首次抬升保持配置时长、连续10步和最终成功，旧结果缺少H时显示 `-`。拼接不改变评测数据，拒绝覆盖已有总览。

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

批量 `metrics.json` 的 `lift_latency` 汇总抬升所需控制步数：`first_success_step` 是首次原生高度达标，`first_lift_step` 是首次连续确认抬升的回溯起点，`first_lift_confirmation_step` 是确认完成步。各项报告已观测轮数、未观测或未完成轮数、均值/中位数/最小/最大步数及均值/中位秒数（20Hz下步数除20）。无观测时统计为null。均值只针对达到对应条件的轮次，必须连同成功率解读，不能将其当全部初态的平均完成时间。逐轮字段已存在，新增汇总仅适用于新评测。旧结果可离线复算，不必重跑或改写原文件。

### 单个示范初态调试

完成[完整运行](#完整运行-lift)后，可用下方命令检查纯 ACT 的动作与画面。调试入口固定选取 `splits.json` 中第一个验证示范的初态，执行长度为 5，共 200 步，保存 `rollout.gif` 和 `result.json`。该协议与 100 步随机开发集评测分开使用。

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/eval_act_debug.py \
  --config outputs/lift/ph50_h2_new/train/parameters.yaml \
  --checkpoint outputs/lift/ph50_h2_new/train/checkpoint.pt --output outputs/lift/debug_new
```

## 性能测量与加速

速度选项也在 `configs/lift/default.yaml`：训练支持内存缓存、DataLoader预取、固定页内存、异步传输、混合精度。评测支持有限轮次模型复用、多worker、inference_mode和视频保存开关。当前默认使用FP32及完整视频。worker数、模型复用与inference_mode以YAML为准，计时单独输出为 `performance.json`，不修改成功指标。编译为实验选项，效果需要另测。

正式训练/评测直接运行原入口，不经过测速脚本。可先在现有YAML分组中修改以下字段（其余训练与评测参数保留）：

```yaml
train:
  output: outputs/lift/act_lift20_cached_v1  # 新目录。使用缓存前确认内存充足
  cache_mode: processed_ram
  num_workers: 0                      # 内存缓存不与多worker同时开启
  pin_memory: true
  non_blocking_transfer: true
  precision: fp32

eval:
  precision: fp32
  episodes_per_worker: 5              # 复用模型。每轮仍重建环境
  num_workers: 1                      # 可单独比较2。复用＋并行组合需另测
  episode_limit: null                 # 正式随机开发评测使用全部100初态

video:
  save_rollout: true
  auto_make_grids: true
```

训练运行 `ACT_PRETRAINED=1 python scripts/lift/train/train_act_lift.py`。评测运行 `MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py --policy act_hold --output outputs/lift/act_hold_optimized_v1`。评测checkpoint路径仍须指向希望评价的实际模型。纯ACT使用 `--policy act`。以上配置示例没有自动修改默认值，混合精度和编译需单独核对效果。

自动对照使用相同任务、独立输出与交替顺序：

```bash
ACT_PRETRAINED=0 python scripts/lift/tools/benchmark_speed.py --kind train --variants baseline,cache,workers --updates 200 --repeats 3 --output outputs/lift/speed_train_v1
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/tools/benchmark_speed.py --kind eval --policy act_hold --variants baseline,reuse --episodes 10 --repeats 3 --no-video --output outputs/lift/speed_eval_check_v1
```

测速专用的方案、重复次数、更新数、初态数量和输出目录仍在命令行指定，不写入统一YAML。测速脚本会为各方案生成实际配置，不能用当前YAML推断测速时的最终参数。

查看各测速目录的 `comparison.json`。速度比是“基线总耗时中位数÷该方案总耗时中位数”，大于1表示更快。1.276倍对应约21.6%的耗时减少，不能把两者混用。同时核对完成情况、训练实际更新数与验证误差、推理配对指标及动作差异。总耗时包含启动和输出，不等于纯模型前向时间。`--no-video` 对两侧共同关闭保存，仍保留双相机观测和全部仿真步数。对并行方案同时报告批量吞吐和单轮延迟，重叠阶段的累计时间不能直接相加。重复同一批初态用于测速度稳定性，不会增加独立初态数量。可先小规模测速，再用100初态验证正确性。选项、硬件监控、计时含义及限制见 [性能对照说明](PERFORMANCE.md)。

## 单物体跨类型评测

可用上方 50 条示范示例的训练产物，通过 `--checkpoint outputs/lift/ph50_h2_new/train/checkpoint.pt` 显式选择自训模型。每轮物体固定为方块、圆柱或球，测试零样本泛化。独立生成配对初态、恢复后核验真实几何，同时保留原生高度指标与新增最低点离桌指标。用法和边界见 [跨物体评测](OBJECT_GENERALIZATION.md)。

## 阶段转换诊断

下例使用[分步训练](#分步训练-lift)生成的 `ph50_train_new` 和 `ph50_eval_h2_new`。若使用[完整入口](#完整运行-lift)，请将权重和参考目录分别换成 `outputs/lift/ph50_h2_new/train/checkpoint.pt` 与 `outputs/lift/ph50_h2_new/eval`。

在现有评测命令上添加 `--phase-diagnostics --episode-ids 11,56`，可仅重放指定初态并保存完整动作块和物理状态。`--episode-ids` 是所选 random、valid 或 heldout 集合的实际编号，顺序保留。不能同时设置 `eval.episode_limit`。单轮入口的 `--index` 则是筛选后列表中的索引。默认关闭诊断，不改变控制和评价协议。

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py \
  --policy act_hold --execution-horizon 2 \
  --checkpoint outputs/lift/ph50_train_new/checkpoint.pt \
  --episode-ids 11,56,13,75,94,99,0,2,3 --phase-diagnostics \
  --output outputs/lift/phase_diagnostics50_h2_new
```

每轮额外保存 `predictions.jsonl`（完整归一化/反归一化/裁剪后K×7动作和本轮选中偏移）、`physical_states.jsonl`（步前/步后姿态、夹爪速度/内部目标、手指/指垫与方块及桌面接触）、`diagnostics_metadata.json`（精确几何映射和采样口径）。`t` 表示预测前已执行步数，预测第 `k` 行对应控制步 `t+k+1`。规则动作不伪装成预测块。接触仅控制步边界采样，不能代表全部物理子步或证明夹稳。数据逐条落盘，异常时保留已记录内容。输出必须为新目录。

```bash
python scripts/lift/eval/analyze_phase_diagnostics.py \
  --input outputs/lift/phase_diagnostics50_h2_new \
  --reference outputs/lift/ph50_eval_h2_new \
  --output outputs/lift/phase_diagnostics50_h2_new_analysis
```

分析会先核对计划中的每轮结果、动作和物理记录。若缺少诊断文件，请检查评测时是否启用了 `--phase-diagnostics`，需要重跑时使用新目录。分析生成预测夹爪热图、闭合偏移与物理时序图及 `summary.json`，并核对记录动作与实际执行动作一致。可选 `--reference` 逐字段检查与历史 CSV 及结果的一致性，不传则只分析当前记录。按失败现象选择的子集用于诊断，不能据其计算总体成功率。诊断开销也不能作为推理速度结论。

## 50 条示范与 H=2 的历史诊断

`scripts/lift/tools/inspect_act_dataflow.py` 是专用于历史 H=2 权重的诊断入口。新训练的同名目录无法替代历史归档。它校验指定 checkpoint 的 SHA256，需要该轮冻结配置和配套的训练缓存、原始日志、随机初态、CUDA 与相机环境。准备齐全后使用新目录采集 0、11、75 号样本和训练副本的单步诊断。

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/tools/inspect_act_dataflow.py \
  --config outputs/lift/act_lift50_s42_h2_random100_v1/parameters.yaml \
  --output outputs/lift/act50_h2_diagnostic_new
```
