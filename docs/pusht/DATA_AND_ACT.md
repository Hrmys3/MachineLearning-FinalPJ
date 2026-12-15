# Push-T 示范与 ACT 数据适配

## 数据来源与下载

官方示范来自 [RoboDojo-Benchmark/RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)。[固定划分](../../configs/pusht/splits_v1.json)指定数据版本 `1127bda94f172d757386945af3eb3a6754d1a4e6`。该版本双 X5 的 Push-T 示范共 100 个 HDF5 文件，按元数据合计约 27.9 GB。一次正式实验只需下面两组中的一组。

在已安装 `huggingface_hub` 的 Python 环境中，从仓库根目录执行所选命令。两组均按划分文件中的实际编号逐条下载，包含 `valid20`，不含 `heldout20`。两个预算共用同一目录，已准备 `train50` 的 70 条示范时无需另下 `train20`。已有对应示范可直接进行[训练前检查](../../README.md#push-t-训练前检查)。

| 资源 | 仓库内路径 | 用途 |
|---|---|---|
| 示范 | `data/pusht/robodojo_demos/1127bda94f17/data/RoboDojo/push_T/arx_x5/data/` | 训练和验证读取 `episode_0000000.hdf5` 等文件 |
| [场景资产](ASSETS_AND_PLANNER.md#新检出的场景准备) | `data/pusht/robodojo_assets/1127bda94f17/Assets/` | 仿真加载 X5、物体、材质和布局 |

下载命令的 `local_dir` 只填到版本目录，Hugging Face 会在其中保留远端子目录结构。示范编号与评测布局编号相互独立。

### 下载 train20

下载 20 条训练示范和 20 条验证示范，共 40 条。

```bash
python - <<'PY'
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

split = json.loads(Path("configs/pusht/splits_v1.json").read_text())
for episode_id in split["train20"] + split["valid20"]:
    print(hf_hub_download(
        repo_id=split["dataset"], repo_type="dataset", revision=split["revision"],
        filename=f"data/RoboDojo/push_T/arx_x5/data/episode_{episode_id:07d}.hdf5",
        local_dir="data/pusht/robodojo_demos/1127bda94f17",
    ), flush=True)
PY
```

下载结束后运行 [train20 的 CPU 检查](../../README.md#push-t-训练前检查)。

### 下载 train50

下载 50 条训练示范和 20 条验证示范，共 70 条。

```bash
python - <<'PY'
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

split = json.loads(Path("configs/pusht/splits_v1.json").read_text())
for episode_id in split["train50"] + split["valid20"]:
    print(hf_hub_download(
        repo_id=split["dataset"], repo_type="dataset", revision=split["revision"],
        filename=f"data/RoboDojo/push_T/arx_x5/data/episode_{episode_id:07d}.hdf5",
        local_dir="data/pusht/robodojo_demos/1127bda94f17",
    ), flush=True)
PY
```

下载结束后运行 [train50 的 CPU 检查](../../README.md#push-t-训练前检查)。

### 仅下载调试示范

只做接口调试或[短训练](../../README.md#分步训练-push-t)时可选这组。0、1 号均在训练池内，正式训练还需其余训练示范和验证集。

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download
for episode_id in [0, 1]:
    print(hf_hub_download(
        repo_id="RoboDojo-Benchmark/RoboDojo", repo_type="dataset",
        revision="1127bda94f172d757386945af3eb3a6754d1a4e6",
        filename=f"data/RoboDojo/push_T/arx_x5/data/episode_{episode_id:07d}.hdf5",
        local_dir="data/pusht/robodojo_demos/1127bda94f17",
    ))
PY
```

## 训练前检查的范围

使用 [README 中与预算对应的命令](../../README.md#push-t-训练前检查)单独执行 `train_act.py --prepare-only`。这一步需要当前项目和 XPolicyLab 的 Git 检出及训练依赖，无需仿真资产或 GPU。程序会读取整批 HDF5 计算哈希，大文件较多时需要等待。检查后请保留输出目录，正式训练另选新目录。

| 检查项 | 已有入口执行的操作 |
|---|---|
| 划分 | 核对配置中的数据来源、版本、任务、机器人、所选训练与验证数量，以及三个集合之间的交叉编号 |
| 示范文件 | 一次列出全部缺失编号。齐全后逐个打开 HDF5，检查 25 Hz、双臂和夹爪字段、非空的 14 维状态与动作、帧数一致性和有限值 |
| 训练统计量 | 仅用所选训练示范的真实帧计算，写入 `dataset_stats.pkl`。验证集和保留集均不参与统计 |
| 文件记录 | 在 `parameters.yaml` 的 `data_sha256` 中记录本地各示范的 SHA256，便于对照后续运行 |

**通过标准**为进程退出码 0，`result.json` 中 `ok`、`prepared` 均为 `true`，`budget` 和 `train_count` 对应所选的 `train20` / 20 或 `train50` / 50，`valid_count` 为 20，`train_frames` 大于 0。满足这些条件后可继续[完整实验](../../README.md#完整运行-push-t)或[单独训练](../../README.md#分步训练-push-t)。

该步骤没有与官方文件逐个比对哈希，也没有解码相机图像。训练和验证取样时才会解码对应帧的三路 RGB。仅通过 CPU 检查仍可能在后续取样时遇到图像问题。

## 检查失败时如何处理

| 现象 | 处理方式 |
|---|---|
| `FileNotFoundError: 缺少episode: [...]` | 先核对版本目录和文件名。若几乎全部缺失，检查是否多嵌套了一层 `data/RoboDojo/...`。路径正确后，将报错中的编号列表替换到上方调试命令的 `[0, 1]` 处，只补下缺少的示范 |
| HDF5 无法打开、字段缺失、频率或形状异常 | 核对文件与固定版本、双 X5 任务和示范编号是否匹配。保留异常文件与日志，确认原因后再从固定版本重新获取对应文件。不要从划分中删除失败编号 |
| `ModuleNotFoundError` 或 Git 报错 | 确认当前 Python 已完成[公共准备](../../README.md#公共准备)，再检查训练依赖和 [XPolicyLab 子模块](../../README.md#第三方源码与设备)。依赖导入失败时可能还没有 `result.json` |
| `FileExistsError` | 检查入口会在读取示范之前创建输出目录。即使上次失败，也要换新的 `check_dir`，例如 `outputs/pusht/checks/train20_prepare_retry1` |

处理后重新检查同一预算。若生成了失败的 `result.json`，可查看其 `error` 字段和终端报错。不要将检查目录传给评测入口，检查阶段不会产生模型权重。

## 固定划分训练入口

[训练入口](../../scripts/pusht/train/train_act.py)负责解析参数。[训练实现](../../src/mlpj/pusht/trainer.py)负责固定划分、统计量、优化、验证和续训。新任务在 `sources/` 中同时保留 `train_act.py` 和 `trainer.py`。续训逐项比较 `source_sha256`，旧任务需在原始版本和环境中继续，不能直接用新源码接续。

`scripts/pusht/train/train_act.py`读取`configs/pusht/splits_v1.json`，支持train20和train50，分别以对应训练集全部真实帧计算14维状态/动作统计量；valid20只用于固定帧验证和按有效动作元素平均L1选模，heldout20不进入此流程。默认均匀选训练 episode 和起点；启用早期帧采样时按该轮参数执行；动作标签保持同索引，预测块50，三路相机顺序为头部、右腕、左腕。验证固定为valid20每条示范的首、中、末帧；验证随机状态与训练隔离。每次运行保存源文件快照、数据/划分SHA256、配置、统计量、逐次指标和best/last checkpoint，已有输出目录拒绝覆盖。

每次valid20验证写入`metrics.jsonl`后，入口更新`training_curves.png`；四个面板显示训练与验证L1、KL、总损失，以及训练梯度范数，红色虚线标记按valid20 L1选出的最佳checkpoint更新数。训练完成后再保存一次最终图。绘图从日志读取，先写临时PNG再替换已有图；不修改指标或checkpoint。对于绘图功能加入前已结束的运行，可在仓库根目录用CPU补图：

```bash
python scripts/pusht/train/plot_act_metrics.py --run-dir outputs/pusht/act20_new/train
```

已启动的训练应继续使用其启动时的脚本，结束后再执行补图命令，不在运行中修改其源码。

正式训练时移除 `--prepare-only`，按[设备选择](../../README.md#选择解释器和-gpu)设置 `POLICY_GPU_UUID`，传入 `--gpu-uuid "${POLICY_GPU_UUID:?}"`、正式的更新次数、验证间隔和全新输出目录。可按实验方案指定 `--batch-size` 和 `--seed`。脚本在初始化 CUDA 前再次检查目标卡 UUID、显存占用与利用率。

训练入口默认每100次更新向终端输出最近窗口的L1、KL、总损失和裁剪前梯度范数均值；可用`--log-every`只调整输出频率，不改变训练或`metrics.jsonl`逐次记录。每次valid20验证后输出当前L1/KL/总损失、历史最低valid20 L1对应的best更新数、是否保存新best、已用时间与粗略剩余时间；启动时输出数据预算、帧数、GPU UUID和输出路径。剩余时间是根据当前平均耗时估计，包含验证开销，早期可能不稳定。完整数据以`metrics.jsonl`和运行目录下的`parameters.yaml`为准；已有train20_v1使用其启动时的源码快照，不回填终端输出。

## 已训练的模型与权重来源

项目使用 RoboDojo 配套 XPolicyLab 的 ACT 实现，训练入口负责数据切片、统计量和选模。下表取对应 `outputs/pusht/train/<运行名>/result.json` 的 `best_valid_l1`，为验证起点上归一化的动作误差。

| 训练运行 | 更新数 | 最低 valid20 L1 |
| --- | ---: | ---: |
| train20_v1 / train50_v1（历史首层） | 各 10,000 | 0.51186 / 0.48699 |
| train20_decoder_final_v1 / train50_decoder_final_v1（末层） | 各 10,000 | 0.45545 / 0.47021 |
| train50_absolute_early_b8_v1 | 10,000 | 0.24389 |
| train50_high_budget_v1 | 100,000 | 0.23470 |

旧模型需匹配训练时的 Decoder 输出层。抽样、批量或训练预算不同的行不能用于单独归因。开发布局成功须读取物理回合结果。fixed92 使用独立采集的成功专家轨迹训练，权重、统计量与复现条件见[单示范实验说明](../../experiments/pusht/fixed_layout92_act_v1/README.md)。

## 早期两条示范的检查范围

以下为2026-11-07用户按指导执行并反馈的结果；文档更新时只复核源码和必要的CPU检查，不把终端反馈写成新的GPU实验。

| episode | 字节数 | 时间点数 | SHA256 |
| --- | ---: | ---: | --- |
| 0 | 296260537 | 359 | `bd4907829ffd6f26c16f099233224282e3f52284023ca7ec11af41a46d623966` |
| 1 | 432310016 | 512 | `3984f2223c4ac57946dd9cbf38c8457ebd9c5f80267583c9b406d1e410bd2a3f` |

两条文件大小和官方SHA256相符。第0条另确认HDF5格式、data_format_version=v1.0，以及指令“Push the T-shaped block to align it precisely with the gray T-shaped pad.”；两条frequency均为25Hz，joint状态和动作分别为(T,14)，全部有限。第0条还逐项检查了state/action全部关节及位姿字段的有限性；第1条尚未同样检查全部位姿字段。

两条joint数据在所有可比较位置均满足`action[:-1] == state[1:]`，逐值最大差为0。第0/1条末动作与末状态最大差分别约1.8672e-5、1.0431e-5；末动作缺少文件内下一帧可供比较，不能据变化小认定为填充。当前组件保留末动作，截断动作块之后的位置才标记为padding。这个数值关系不证明动作等于原始控制命令，也不独立证明图像与状态的物理时间完全同步；示范物理回放待做。

第0条三路相机在0、179、358帧均经官方`decode_image_bit`解码为480×640×3 uint8；用户生成`outputs/pusht/checks/demo0_contact_sheet.png`并反馈图片正常。第1条三路首末帧解码正常且有变化，尚无该条图像目视反馈。未检查两条示范的每一帧，也未核验其余98条示范内容。

## 固定划分

唯一配置为[configs/pusht/splits_v1.json](../../configs/pusht/splits_v1.json)。固定种子20261107，0、1号用于接口调试，显式放入训练池；其余2—99号打乱后取58条补足训练池，随后20条验证、20条保留测试。`train20 == train50[:20]`、`train50 == train60[:50]`；train60、valid20、heldout20互斥并覆盖0—99。已检查过的0、1号不得改称独立测试数据。

2026-11-29 验收的 train50、valid20、heldout20 合计 90 条，25,093,548,020 字节，长度 155–772 帧。90 条数值检查通过；按首、中、末帧抽查三路相机，810 张图像全部可解码且有像素变化。train20 与 train50 分别使用 7,123、16,696 个真实帧计算各自统计量。详见[数据验收清单](../../experiments/pusht/data_train_ready_20261129/summary.json)。保留集在冻结模型与协议后使用，正式划分不可随模型成败调整。

## 上游 ACT 审计

固定XPolicyLab为`5d0be1499634d3176258c8f2e31f5fe816497b0a`。原`policy/ACT/utils.py`在`__getitem__`内设`is_sim=None`，因此从`action[max(0,t-1):]`开始取块；对于已检查数据，t>0时首标签等于当前state[t]。用户在第0条t=12、第1条t=125实测旧首标签与当前状态差为0，同索引动作与当前状态最大差约0.13201344和0.15263975。

原`load_data`随机80/20划分后，仍以全部num_episodes计算统计量；`get_norm_stats`将短轨迹末帧重复到最长轨迹再计算均值和样本标准差。这会混入验证数据并改变末态权重。原转换器还按连续编号0到num_episodes-1读取，不匹配本项目非连续的预算清单。上游源码保留，项目组件尚未接入原train.sh/imitate_episodes.py，不能直接用其默认训练入口宣称遵循本项目协议。

## 项目内的数据契约

实现为[src/mlpj/pusht/act_data.py](../../src/mlpj/pusht/act_data.py)和[act_dataset.py](../../src/mlpj/pusht/act_dataset.py)。

- 14维顺序：左臂6、左夹爪1、右臂6、右夹爪1；夹爪使用文件内归一化值。与Lift的9维末端状态和7维增量动作无关。
- 图像顺序：`cam_head`、`cam_right_wrist`、`cam_left_wrist`；使用固定XPolicyLab官方解码，不额外换色。每次只解码一个时间点三路图像，返回float32 RGB、[0,1]、(3,3,480,640)。ACTPolicy内部仍会进行ImageNet标准化。
- 输入图像/state[t]与action[t:]配对，不再额外移位。动作块长度由horizon指定，检查使用50；部署重预测间隔另由服务端 execution_horizon 控制，具体运行值见该轮 protocol.json。
- `compute_norm_stats(episodes, train_ids)`仅拼接指定编号的真实帧，以float64计算，样本标准差ddof=1，下限1e-2，输出float32的qpos/action mean/std。各真实帧等权，不做末帧重复填充。
- `slice_action_chunk`返回float32动作和布尔is_pad；True为填充。组合样本归一化后将填充动作置零，必须在损失中使用掩码。
- `PushTACTDataset`按传入episode列表定义长度；训练采样每次在所选episode中随机取时间点。`get_at(id,t)`用于确定性检查；`FixedPushTACTDataset`按显式(episode_id,timestep)列表取样。短训练诊断固定验证帧，并在fork_rng内重设随机种子、验证后恢复随机状态。固定划分训练默认验证 valid20 的 60 个起点，具体位置写入 parameters.yaml。
- 当前函数要求调用方传入统计量和编号，尚未自动加载/校验固定划分或核对所有HDF5校验值；正式入口读取固定清单并记录输入哈希；官方文件完整性另依数据验收清单核对。

用户已完成合成数据上的动作索引/掩码和训练范围统计检查；真实两条轨迹读取、图像、组合样本、反归一化和CPU Dataset/DataLoader检查通过。t=12动作块有50项有效；第0条t=358有1项有效、49项padding。batch=2输出为images(2,3,3,480,640)、qpos(2,14)、actions(2,50,14)、is_pad(2,50)，前三者float32，掩码bool，均在CPU。

从仓库根目录使用图像接口时，先按README注册mlpj，并让固定XPolicyLab源码可导入：

```bash
export PYTHONPATH="third_party/pusht/RoboDojo/XPolicyLab${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
from mlpj.pusht.act_data import load_joint_episodes, compute_norm_stats
from mlpj.pusht.act_dataset import PushTACTDataset
base = "data/pusht/robodojo_demos/1127bda94f17/data/RoboDojo/push_T/arx_x5/data"
episodes = load_joint_episodes(base, [0, 1])
stats = compute_norm_stats(episodes, train_ids=[0, 1])  # 仅两条诊断统计量
sample = PushTACTDataset(base, episodes, [0, 1], stats).get_at(0, 12)
print([(tuple(x.shape), str(x.dtype), str(x.device)) for x in sample])
PY
```

## 早期训练接口验收（2026-11）

本节数值来自单批次与短训练诊断。每次使用GPU前重新检查实时UUID、显存和利用率，历史快照不可复用。

用户已执行`scripts/pusht/checks/check_act_batch.py`，证据`outputs/pusht/checks/act_batch_ukd37nn7/`为ok:true：单样本、三路原尺寸图像、50步动作块，完成一次优化器更新和(1,50,14)推理；参数变化约1e-5，PyTorch峰值1513.5MiB。使用0/1两条诊断统计量，没有保存checkpoint；记录中的config.batch_size=2是未使用的解析器默认值，实际batch size为1。此样本没有padding，因此不受下面损失修正影响。

`src/mlpj/pusht/act_training.py`的`valid_act_losses`将固定上游ACT的masked L1从包含填充位置的分母换算为有效元素平均；必须只转换一次，掩码长度必须匹配模型动作块。合成CPU检查中，50个/1个有效动作的相同误差均得到L1=2，填充梯度为0。

`scripts/pusht/train/train_act_smoke.py`现已创建，默认20次更新、batch size 1、有效元素平均L1、KL权重10、梯度裁剪1、无AMP。仅episode 0参与训练/统计量，episode 1是诊断验证，仍属于正式训练池。验证使用固定帧与fork_rng种子1000；保存parameters.yaml、源码、逐次指标、best/last模型及统计量，并计划检查最后模型重载的推理一致性。best允许在第0次更新被选中；该目录没有用于断点续训的优化器状态。2026-11-19已完成20次更新的GPU诊断和last模型/统计量重载：退出码0、ok:true，推理输出(1,50,14)重载最大差0。证据`outputs/pusht/act_smoke_20261119_v1/`，小型记录见[实验摘要](../../experiments/pusht/act_smoke_20261119/summary.json)。诊断验证总损失100.66808→66.99278，但L1 9.41976→9.46229略升，主要是KL下降；不能据此声称动作预测泛化改善。运行命令见根README。

真实模型部署的离线对照已在显式FP32下通过三帧检查；默认设置的内存布局相关差异和一次夹爪越界被单独保留，详情见[部署对照](ACT_DEPLOYMENT_CHECK.md)。真实模型服务与EvalEnv的单动作联动已通过，并完成固定布局0的51动作跨块短回合，实际网络前向2次、物理步510次，T未移动且无任务成功，详见[联通与短回合说明](ACT_EVAL_LINK.md)。后续固定划分训练与单布局闭环见[评测协议](EVAL_PROTOCOL.md)。

Push-T不导入Lift代码；独立维护机器人、25Hz控制、相机、14维动作、环境依赖与实验资源。mlpj包壳、common、根文档和Git历史仍共享。`pusht`分支隔离开发历史，不能隔离本机Python环境、资源文件或GPU，细则见[结构说明](../REPOSITORY_LAYOUT.md)。


## 固定训练样本的隐变量与动作分布审计

`scripts/pusht/checks/audit_act_interventions.py`对训练目录中的best权重做离线诊断；示范79、93须属于该次训练划分。先检查GPU实时空闲，从仓库根目录运行并指定新目录：

```bash
python scripts/pusht/checks/audit_act_interventions.py \
  --run-dir outputs/pusht/train/train50_v1 \
  --gpu-uuid "${POLICY_GPU_UUID:?}" --output outputs/pusht/checks/act_interventions_new
```

输出包含133种z干预的完整动作、有限差分敏感度、每条训练示范首/中/末150位置的Active Units、全部真实帧及非重叠动作块分布，并保存来源哈希和脚本快照。μ±3σ与单维±3属于放大诊断，不能当部署输入。静止比例以相邻动作绝对差阈值定义，臂单位rad、夹爪为归一化值；跨episode不计算差分。原始14维L1与范数混合关节/夹爪量纲，须结合逐维指标，不与归一化验证L1直接比较。常值中位数基线误差低不能证明闭环有效。


## 动作时间查询审计

固定train50 best、训练示范79/93首帧与z=0，保存原始、反转、重复query的逐层Decoder隐状态和动作头输入：

```bash
python scripts/pusht/checks/audit_act_queries.py \
  --run-dir outputs/pusht/train/train50_v1 \
  --gpu-uuid "${POLICY_GPU_UUID:?}" --output outputs/pusht/checks/act_queries_new
```

运行前确认GPU实时空闲，输出目录须不存在。反转/重复查询只用于机制诊断；反转后再还原顺序的误差用于检查置换关系，不能把干预L1当正常模型成绩。该脚本重复原始前向验证确定性，保存源码/输入/权重哈希。读取结果时必须核对实际action_head输入来自哪一层，不能假定7层Decoder的最终一层被用于动作预测。


### ACT 分层梯度诊断

在已验证的策略环境、仓库根目录执行；入口在CUDA初始化前核查GPU UUID、显存小于10MiB且利用率为0，输出目录必须不存在：

```bash
python scripts/pusht/checks/audit_act_gradients.py \
  --run-dir outputs/pusht/train/train50_v1 \
  --gpu-uuid "${POLICY_GPU_UUID:?}" \
  --output outputs/pusht/checks/act_gradients_new
```

入口固定训练示范79的首帧、50个动作与seed0，用train模式分别审计重建L1、KL和总损失的逐参数梯度，记录裁剪前后范数、优化器参数组及一次内存更新差值。保存输入、脚本和资源SHA256，不保存或覆盖更新后的模型。使用新AdamW，不能重放历史优化器动量；零梯度与无梯度分别报告，参数变化须结合权重衰减解释。当前实测后六层108个参数张量动作梯度及单步变化均为0；完整结果和历史源码核验见`outputs/pusht/checks/act_gradients_train50_v1/`。该发现需要独立修复训练对照，不能直接解释全部闭环失败。


### Decoder末层输出修复

Push-T 新训练读取[独立 YAML](../../configs/pusht/default.yaml) 的 `model.decoder_output_layer`，默认值为 `-1`。`train_act.py`、`train_act_smoke.py` 和 `scripts/pusht/tools/run_experiment.py` 均可用 `--decoder-output-layer 0` 训练首层对照，须另选新输出目录。开发组、最终组、策略服务和诊断默认读取训练记录。核对指定权重时可额外传入期望层号，冲突会中止运行。fixed92 使用自己的训练目录和[双模型核对规则](../../experiments/pusht/fixed_layout92_act_v1/README.md)。

**为什么要记录层号**

固定版本 XPolicyLab 的 Transformer 返回 `[7, B, 50, 512]`，按层、批次、动作查询和隐藏特征排列。原版 DETRVAE 取 `[0]`，历史末层补丁取 `[-1]`。两者都交给动作头和填充预测头一个 `[B, 50, 512]` 张量。权重键和形状相同，`load_state_dict` 无法识别层号，Git 提交号也不包含未提交的补丁。

设第 $i$ 层的输出为 $h_i$，动作预测为 $W h_i + b$。仅从首层读取时，第 2 至第 7 个 Decoder 块不参与该预测，动作损失对这些块的参数梯度为零。末层输出依赖前六个块，梯度可以传回全部七层。这只说明动作监督能传到哪些层，无法保证末层的闭环成功率更高。[历史记录](#已训练的模型与权重来源)中各训练 10,000 次更新的首层和末层对照，20 条示范的最佳验证 L1 从 0.51186 降到 0.45545，50 条从 0.48699 降到 0.47021，分别降低约 11.02% 和 3.45%。Lift 独立保留历史首层配置。

**从训练到服务的核对步骤**

1. [选择器](../../src/mlpj/pusht/decoder.py)核对 `detr_vae.py` 和 `transformer.py` 的 SHA256，支持固定检出的原版及仅应用[历史补丁](../../env/pusht/xpolicylab-act-final-layer.patch)的版本。无需手工应用补丁。每个模型实例通过 Transformer 的前向钩子仅向两个头提供选定层，形状为 `[1, B, 50, 512]`。子模块和参数键保持原样。`decoder_source.native_output_layer` 是上游原生下标，实际计算看 `decoder_output_layer`。
2. 正式和短训练将有效层、上游版本、源码与差异哈希写入 `parameters.yaml`，保存 `sources/decoder.py` 和 `sources/xpolicylab.diff`。正式续训核对取层和训练来源。完成训练的 `result.json` 保存有效层、参数文件、统计量和两份权重的 SHA256。`checkpoint_sha256` 对应 `last`，`best_checkpoint_sha256` 对应 `best`。
3. 服务启动时核对训练记录、选择器源码、当前上游实现和实际权重。`protocol.json` 记录生效层。分组评测还将该层写入 `parameters.json`，逐布局核对服务端返回的配置。校验失败请找回配套源码或训练目录，保留原冻结文件。
4. 旧正式训练若没有显式层号，按固定提交及训练时的 `sources/xpolicylab.diff` 或其哈希识别。空差异对应首层，完全匹配历史补丁对应末层，未知差异会报错。缺少取层证据时，须先核实历史源码，再用 `--decoder-output-layer` 声明，程序会发出警告。旧结果缺少 `best` 哈希时还须用原始清单单独核对，不能用 `last` 哈希替代。

在已注册项目源码、检出 XPolicyLab 并具备 PyTorch 依赖的环境中，可用 CPU 合成数据核对两个头和各层梯度。与 Lift 测试分进程运行。

```bash
python -m unittest tests.pusht.test_act_decoder_output -v
```

### 固定单batch过拟合对照入口

`scripts/pusht/train/overfit_act_batch.py`仅诊断训练样本拟合，不使用valid20或heldout选模。默认从train50正式运行读取模型配置与训练统计量，固定episode79、t=0、50动作、batch1、seed0，两个版本分别更新500次；第一层版与末层版共用逐字节一致的初始state_dict（新建ACT与ImageNet骨干，不加载正式训练checkpoint）、全损失L1+10×KL、原优化器、裁剪范数1.0。通过临时forward hook选择层，不修改第三方文件。每次更新重置相同种子，评估使用隔离的固定随机数；后验评估是固定随机数采样重建，不是后验均值，先验为z=0。该入口需要CUDA，CPU仅提供数据准备与小模型测试。

先做不占GPU的输入验收，新输出目录不得已存在：

```bash
python scripts/pusht/train/overfit_act_batch.py \
  --prepare-only \
  --output outputs/pusht/checks/overfit_batch_prepare_new
```

实时查询空闲GPU后填写完整UUID，再运行独立对照（此处只提供命令，不自动启动）：

```bash
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
python scripts/pusht/train/overfit_act_batch.py \
  --reference-run outputs/pusht/train/train50_v1 \
  --episode 79 --timestep 0 --updates 500 \
  --eval-every 50 --log-every 10 --seed 0 \
  --gpu-uuid "${POLICY_GPU_UUID:?}" \
  --output outputs/pusht/checks/overfit_batch_first_final_v1
```

入口在CUDA初始化前再次核查显存小于10MiB且利用率为0。按顺序执行first/final，两者更新数相同；终端打印训练和评估L1/KL/总损失。输出包含parameters.yaml、源码快照/上游diff/资源哈希、同一输入batch与统计量、两版metrics.jsonl（逐更新裁剪前总梯度与逐层梯度）、原始14维动作轨迹NPZ、逐维原始及归一化误差、有效相邻动作变化误差、最终诊断权重和comparison.png。图中对比损失与左/右第2关节、左夹爪末次先验/后验轨迹；完整14维保存在NPZ中。first权重必须配合首层选择才能复现，诊断权重不能直接当正式部署模型。训练结束result.json核验初始参数哈希相同，并记录最终指标与checkpoint哈希；失败不得解释成训练通过。

CPU小模型集成检查命令：

```bash
python -m unittest tests.pusht.test_act_batch_overfit tests.pusht.test_act_decoder_output -v
```

小模型检查覆盖两版各2次更新、首次层版后六层零梯度、末层版七层非零梯度、钩子移除、保存与绘图；其数值不作为真实Push-T训练结果。
