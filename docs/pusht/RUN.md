# Push-T 运行指南

先完成[公共准备](../../README.md#公共准备)。下列命令均从仓库根目录运行。正式闭环需要策略服务和仿真客户端，二者使用各自的解释器。使用完整入口时可以跳过单独列出的分步训练与开发评测。

## 第三方源码与设备

完整的三维环境需要 RoboDojo 及其嵌套子模块。新检出时按仓库固定版本初始化，已有检出先检查本地补丁状态。

```bash
git submodule update --init --recursive -- third_party/pusht/RoboDojo
git submodule status --recursive
```

子模块指针只固定上游提交，补丁和仿真资产需另外准备。请依次完成以下准备。

1. 用仿真环境按 [Isaac Lab 兼容性](ISAACLAB_COMPATIBILITY.md)、[CuRobo](CUROBO_SETUP.md) 和 [设备与客户端](DEVICE_AND_CLIENT.md) 核对依赖和补丁。设备路由补丁与 Isaac Lab 依赖补丁均需应用，已有补丁用文档中的反向检查确认。策略服务使用独立环境。运行以下源码检查时无需载入 Isaac。
2. 按[资产与规划器](ASSETS_AND_PLANNER.md)准备官方场景、`Assets` 链接和本机 X5 规划配置。移动目录后需重新核对 `curobo.yml` 的路径。
3. 保留固定的 XPolicyLab 检出即可。项目入口会[按模型选择 Decoder 层](DATA_AND_ACT.md#decoder末层输出修复)。源码检查识别原版和已有历史末层补丁，策略服务另行核对实际权重与训练配置。

```bash
python scripts/pusht/checks/check_environment.py --role sources
```

## 选择解释器和 GPU

下面以训练和仿真共用 Python 3.11、策略服务使用 Python 3.10 为例。分别在两个环境中完成[公共准备](../../README.md#公共准备)，用 `python -c 'import sys; print(sys.executable)'` 查看各自的解释器路径。回到训练与仿真环境，在同一个 Bash 中设置变量。策略和仿真要用两张不同的 GPU，默认要求各自显存占用不超过 9 MiB，利用率为 0%。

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

## 仿真与通信检查

以下诊断按需运行。沿用上节设置的变量，先用 `nvidia-smi` 检查空闲 GPU。请使用新的输出目录。

```bash
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
"${SIM_PYTHON:?}" scripts/pusht/checks/check_task_interfaces.py \
  --output outputs/pusht/checks/task_interfaces_new \
  --device-id "${SIM_GPU_INDEX:?}" --gpu-uuid "${SIM_GPU_UUID:?}"
```

入口检查 GPU 身份和占用，并拒绝已有输出目录。诊断包含三次固定布局重置、静置记录和左右臂与夹爪的小幅动作。结果只用于接口检查，具体条件见[检查协议](TASK_INTERFACE_CHECK.md)。

在独立的 XPolicyLab 策略环境中，用确定性假策略检查本机 WebSocket、RGB 与 14 维动作传输。

```bash
"${POLICY_PYTHON:?}" scripts/pusht/checks/check_policy_transport.py --output outputs/pusht/checks/ws_transport_new
```

需要接入 Isaac EvalEnv 时，配对运行 `scripts/pusht/checks/serve_dummy_policy.py` 和 `scripts/pusht/checks/check_eval_link.py`。双进程命令及 GPU 约束见[设备与客户端说明](DEVICE_AND_CLIENT.md)。单步通信检查无需 ACT 权重。

## 示范与 ACT 数据接口

**训练示范和仿真资产分开准备。** [场景资产](ASSETS_AND_PLANNER.md#新检出的场景准备)放在 `data/pusht/robodojo_assets/`，供 Isaac 加载机器人、物体和布局。下表的 HDF5 示范放在 `data/pusht/robodojo_demos/`，供训练和验证读取。只做离线训练时可以先准备示范，完整闭环需要两类资源。

选择一行，打开对应下载命令，在仓库根目录执行。命令直接读取[固定划分](../../configs/pusht/splits_v1.json)和数据版本，无需手抄编号。

| 目标 | 所需示范 | 下载命令 |
|---|---|---|
| 正式训练 `train20` | 20 条训练 + 20 条验证 | [下载 40 条](DATA_AND_ACT.md#下载-train20) |
| 正式训练 `train50` | 50 条训练 + 20 条验证 | [下载 70 条](DATA_AND_ACT.md#下载-train50) |
| 仅调试接口或短训练 | 训练池中的 0、1 号 | [下载 2 条](DATA_AND_ACT.md#仅下载调试示范) |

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

## Push-T 训练前检查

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

命令正常退出后，确认 `result.json` 中的 `ok` 和 `prepared` 均为 `true`，`budget` 与所选预算相同，`train_count` 为 20 或 50，`valid_count` 为 20，`train_frames` 大于 0。出现 `缺少episode` 时，按[缺失文件处理](DATA_AND_ACT.md#检查失败时如何处理)补齐后，换一个 `check_dir` 重试。

该检查覆盖所选示范的关节状态和动作，记录本地 SHA256，未与官方哈希比对，也未逐帧解码三路图像。[具体检查范围](DATA_AND_ACT.md#训练前检查的范围)列出了各项限制。`check_environment.py` 和 `--dry-run` 都不读取训练示范，完整入口也不会单独执行这次 CPU 预检。

## 完整运行 Push-T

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

## 分步训练 Push-T

用 `scripts/pusht/checks/check_act_batch.py` 检查单批次计算。下方短训练用示范 0 训练并计算统计量，用示范 1 做固定帧检查。两条示范都在正式训练池，不能据此报告 valid20 成绩。运行前重新核对空闲 GPU 的 UUID。

```bash
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
python scripts/pusht/train/train_act_smoke.py \
  --gpu-uuid "${POLICY_GPU_UUID:?}" --output outputs/pusht/act_smoke_new \
  --updates 20 --val-every 10
```

短训练脚本冻结配置和源码、固定验证帧和随机数，按有效动作元素计算平均 L1，并检查 checkpoint 保存和重载。

正式训练选择与[训练前检查](#push-t-训练前检查)相同的预算，设置实际的更新次数、验证间隔、全新输出目录和 `--gpu-uuid`。按[训练说明](DATA_AND_ACT.md)选择相应的动作表示与 Decoder 输出层。仅用选定训练示范的真实帧计算统计量，动作与状态使用同一帧索引。`valid20` 用于选模，`heldout20` 保留。上游 ACT 训练入口使用不同的数据索引及统计约定。

只做训练时可单独执行下方命令，再按[双端评测协议](EVAL_PROTOCOL.md)指定该训练目录。已用完整入口训练时无需重复执行。

```bash
python scripts/pusht/train/train_act.py --budget train20 --decoder-output-layer -1 --updates 10000 --val-every 500 \
  --gpu-uuid "${POLICY_GPU_UUID:?}" --output outputs/pusht/train/act20_new
```

训练默认每 100 次更新报告窗口平均损失和梯度范数。每次验证后更新 `training_curves.png`，逐次指标保存在 `metrics.jsonl`。补图使用 `scripts/pusht/train/plot_act_metrics.py --run-dir outputs/pusht/act20_new/train`。`scripts/pusht/train/overfit_act_batch.py` 用于首层与末层的单批次对照，详见[过拟合检查](DATA_AND_ACT.md#固定单batch过拟合对照入口)。

## 闭环评测

调参期间只运行开发布局 0–9。待模型、H 和评分协议冻结后，在同一 Bash 中沿用 `pusht_devices`，显式启动最终测试。以下命令使用完整入口产生的训练目录。若已换终端，先重新设置解释器、GPU 和数组。执行前重新确认两张 GPU 空闲。

```bash
"${SIM_PYTHON:?}" scripts/pusht/checks/check_environment.py --role sim --group final_test
"${SIM_PYTHON:?}" scripts/pusht/eval/eval_act_final.py "${pusht_devices[@]}" \
  --checkpoint-dir outputs/pusht/act20_new/train --execution-horizon 50 \
  --output outputs/pusht/act20_final_new
python -m json.tool outputs/pusht/act20_final_new/result.json
```

最终入口固定按顺序运行布局 10–29，使用 `best`，每轮最多 600 步，不接受布局子集。正式分母固定为 20，出现进程异常会停止并保留未运行布局。布局和示范独立编号，备用布局 30–54 留给独立诊断。已有训练目录可按[开发组与最终测试组](EVAL_PROTOCOL.md#开发组与最终测试组)单独启动任一组。

用 `scripts/pusht/checks/check_act_deployment.py` 对比项目推理与 XPolicyLab 适配器，精度约束见[部署对照](ACT_DEPLOYMENT_CHECK.md)。[真实策略短回合](ACT_EVAL_LINK.md)配对运行 `scripts/pusht/checks/serve_act_policy.py` 和 `scripts/pusht/checks/check_act_eval_link.py`。默认执行一个动作。若要跨越 50 步预测块边界，服务端传 `--max-actions 51`，仿真端传 `--steps 51`。

正式单布局入口为 `scripts/pusht/eval/eval_act_one.py`。依照[双端运行命令与评分协议](EVAL_PROTOCOL.md)启动独立服务和仿真客户端。两端显式选择同一 `--checkpoint best`，核对权重和统计量哈希。服务端设置 `--evaluation --max-actions 600`，并显式给出 `--execution-horizon`。模型预测 50 个动作，客户端每次请求并执行 1 个动作。服务端 H=1 时逐步重预测，H=50 时可复用整个动作块。

开发组入口 `scripts/pusht/eval/eval_act_development.py` 需要分别指定两个解释器和两个不同的 GPU。布局编号独立于示范编号。开发布局为 0–9，最终测试布局为 10–29，备用布局为 30–54。

持续覆盖要求连续 10 个动作后覆盖率均至少为 80%，且物体相对初始高度的抬升均不超过 10 mm。分别报告原生成功、持续覆盖和两者同时成功。原生提前结束造成的观察窗口不足需单列。

## 可选诊断

以下入口用于复核数据、模型或已有的实验记录。诊断结果与正式闭环指标分开报告。

| 入口 | 用途和必要输入 |
|---|---|
| `scripts/pusht/checks/replay_demo_layout0.py` | 用 `--data-dir` 和 `--episode` 选择 train50 内的一条示范。加 `--check-only` 可离线检查动作读取。实际在布局 0 回放还要准备仿真环境、`--gpu-uuid` 和 `--output`。 |
| `scripts/pusht/checks/audit_act_dense.py` | 用 `--runs` 指定已有训练目录，在 valid20 上密集检查固定权重，需要验证示范和新 `--output`。使用 CUDA 时提供 `--gpu-uuid`。 |
| `scripts/pusht/checks/audit_act_latent.py` | 用 `--run-dir` 指定训练目录，检查模型在训练示范上对隐变量的使用。需要 `--gpu-uuid` 和新 `--output`。 |
| `scripts/pusht/checks/audit_contact_windows.py` | 离线核对接触窗口。用 `--data`、`--cache`、`--model-dir` 指定官方示范、窗口缓存和含 `report.json`、`head.npz` 的模型目录。用 `--expert-run` 或 `PUSHT_FIXED92_EXPERT_RUN` 指定含 `replay/step_events.jsonl` 的专家运行目录。 |
| `scripts/pusht/checks/audit_release_decisions.py` | 离线复核多布局决策。用 `--previous` 指定 1,000 步汇总 JSON，`--extended` 指定 1,500 步结果目录，`--bank` 指定配套的 `head.npz`。原始逐步日志需要另备。 |

## 其他实验协议

- [固定布局 92](../../experiments/pusht/fixed_layout92_act_v1/README.md) 使用单示范权重。入口默认定位仓库子模块。历史训练需要原始 373 帧示范，部分融合实验还依赖历史离线报告和预测缓存。
- [多布局混合策略](DIVERSE_TRAINING_AND_INFERENCE.md)的 1,000 / 1,500 步延时诊断与 600 步评测分开统计。
- [ACT 姿态先验配对消融](../../experiments/pusht/act_prior_ablation_v1/FROZEN_PLAN.md)比较同一布局下开启和关闭先验的影响。冻结表引用的运行清单位于原实验机，仓库提供[诊断输入校验清单](../../configs/pusht/diverse_diagnostic_inputs.json)。
