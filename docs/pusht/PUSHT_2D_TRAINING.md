# 二维 ACT 训练入口与训练前验收

2026-12-04：数据接入、配置冻结、真实数据诊断、闭环和恢复验收完成；当时20k正式基线尚未启动，后续结果见[实验路线](PUSHT_2D_ROADMAP.md)。使用已验证的二维环境，从仓库根目录执行；环境与源码注册要求见[环境说明](../../env/pusht/pusht2d/README.md)及根README。以下均为二维任务，不操作X5训练。

## 实现与固定配置

- `src/mlpj/pusht/pusht2d/data.py`：只允许train/validation两种角色，按固定清单加载对应轨迹，PyAV解码RGB到uint8内存缓存。动作块从同索引开始、末尾重复末动作并设置padding，不读取done/success标签作为截断条件。每份实际加载文件核对已审计SHA256。
- `runtime.py`：直接使用LeRobot原生ACTPolicy、归一化和动作队列，补充训练循环、固定验证、checkpoint、恢复及闭环记录。没有修改第三方模型实现。GPU入口在导入torch前检查空闲设备并按UUID隔离，此检查不是跨进程资源锁。
- [模型配置](../../configs/pusht/pusht2d/act_v1/config.json)：ResNet18/ImageNet1K_V1；单帧96×96 RGB＋二维位置；Transformer维度512、编码器4层、解码器1层、FFN3200、8头；VAE4层、latent32、dropout0.1、KL10；预测100步、执行16步，无时序集成。
- [诊断配置](../../configs/pusht/pusht2d/diagnostic_v1.json)：batch64、累计200更新、seed1001；AdamW学习率及骨干学习率均1e-5，weight_decay1e-4、betas(0.9,0.999)、eps1e-8、梯度裁剪10。无scheduler、无AMP、确定性计算、关闭TF32；真实帧起点均匀有放回采样。
- [正式基线配置](../../configs/pusht/pusht2d/baseline20k_v1.json)：同一模型和训练设置，预算20k更新，每500更新验证、每1000更新保存阶段状态。仅准备，没有执行；不能从200更新诊断恢复为该基线，配置签名不同，正式基线应从头初始化。

RGB、状态、动作全部使用166条训练示范的统计，RGB/255后逐通道归一化，不使用ImageNet默认统计或上游全206条统计。ImageNet初始化权重复用本机缓存，文件名与完整SHA256已冻结；检查失败即退出，不隐式联网下载替代文件。无图像增强。

正式资源要求为固定数据目录、训练统计JSON及 `data/pusht/pusht2d/pusht_v21_manifest.json`。最后一项为已核验的逐文件清单，由数据审计的 `files.json`复制而来；新机器须先按[数据审计](PUSHT_2D_DATA.md)完成下载和审计，再将该次 `files.json`复制到此路径。它不是手工修改过的原始数据元信息。

## 损失与验证协议

原生训练L1将padding元素置零后，仍对整个batch×100×2取均值，保留这一实现；KL按原生定义计算。训练日志记录L1、KL、总损失、裁剪前梯度范数、有效帧占比和全部采样位置。padding不产生直接L1监督，但长短轨迹对原生均值的影响不同。

验证固定为20条validation示范的首/中/末共60个位置，不读取heldout。使用先验z=0、关闭dropout，计算按训练动作标准差归一化后、仅有效动作元素加权的L1，共6,568个有效元素。它与训练日志原生masked L1不是同一分母，也不是任务成功率。初始模型也记录验证值；以最低验证误差选best，严格改善才替换，同分保留较早权重。当前不是全验证帧评估。

每次运行冻结 `parameters.yaml`、模型/数据/划分/统计配置快照、源码快照、依赖及文件哈希、Git基线、GPU预检记录。训练checkpoint包含模型、归一化缓冲区、优化器、累计更新、采样器及Python/NumPy/Torch/CUDA随机状态。恢复要求配置、源码和关键依赖签名一致，不静默更换训练设置。加载对象限本项目可信本地checkpoint。每次输出目录必须新建。

若恢复后尚未超过先前best，先前best仍在原运行目录，来源记录于 `inherited_best_source`；恢复不覆盖原实验。当前入口使用项目checkpoint格式，不应直接当作LeRobot Hub预训练模型目录。

## 已完成验收

小型摘要和来源：[training_readiness_v1](../../experiments/pusht/pusht2d/training_readiness_v1/summary.json)。源码基线 `b271475` 加本次未提交实现；逐阶段源码哈希随运行记录，不能只用HEAD推断实现。

| 检查 | 实测结果 |
| --- | --- |
| 数据适配 | train20,482帧、validation2,668帧；与原生读取器8处首/末位置的状态、动作、padding及RGB一致；训练归一化缓冲区核对通过 |
| batch64容量 | 完整前向、反向、梯度裁剪与优化器更新通过，峰值allocated2,484.85MiB；200更新入口含验证的峰值约2,886.52MiB |
| 单批拟合 | episode0的0/10/20/30帧，100次独立诊断更新；先验有效动作L1从0.813141降至0.499133 |
| 严格恢复 | 真实数据batch4，连续4更新对照2＋2恢复；参数最大差0，损失、采样、优化器与随机状态一致，重载推理逐值一致 |
| 执行队列 | 逐步输出等于预测块前16步，队列耗尽与reset通过 |
| 200更新短训练 | batch64，前100次训练后新进程恢复到200；日志更新号连续，全部12,800个采样起点来自train；固定验证L1从0.877881→0.626559→0.593364 |
| 跨进程恢复 | 新进程恢复后的初始验证结果与第100更新保存前完全一致；200更新累计结果完整 |
| 成功/超时边界 | 专用物理检查将T放到目标姿态，覆盖1且成功；覆盖阈值0.95/0.950001用mock分别验证严格大于；原生TimeLimit在第300步截断 |
| 完整开发闭环 | 200更新last权重，seed800000/800001，共2/2回合各300步；0成功、2超时、0异常、0动作裁剪；两段视频各301帧 |

两个闭环最大覆盖分别为0与0.109575，最后覆盖均0。此结果仅说明链路能完整运行，不是任务能力验收，更不能推广为正式基线成绩。专用目标姿态和mock阈值检查不是策略成功。最终500初态及数据heldout未使用。

首次 `training_v1` 在配置反序列化阶段失败：直接使用 `ACTConfig.from_pretrained` 不能解析保存的type字段；已改用 `PreTrainedConfig.from_pretrained`。失败日志保留，`training_v2`诊断通过。此后补充完整配置/源码快照和视频异常记录，实际200更新与闭环使用最终版本；各次provenance保留区别。未改变核心模型、更新或恢复算法。

## 运行命令

诊断输出路径均为示例新路径；不覆盖本次已有产物。

```bash
python -m unittest discover -s tests/pusht/pusht2d -v
python scripts/pusht/checks/pusht2d/check_training.py --output outputs/pusht/pusht2d/checks/training_new

python scripts/pusht/train/pusht2d/train_act.py \
  --config configs/pusht/pusht2d/diagnostic_v1.json \
  --stop-after-update 100 \
  --output outputs/pusht/pusht2d/train/diagnostic_part1_new

python scripts/pusht/train/pusht2d/train_act.py \
  --config configs/pusht/pusht2d/diagnostic_v1.json \
  --resume-from outputs/pusht/pusht2d/train/diagnostic_part1_new/last.pt \
  --output outputs/pusht/pusht2d/train/diagnostic_part2_new

python scripts/pusht/eval/pusht2d/eval_act.py \
  --config configs/pusht/pusht2d/diagnostic_v1.json \
  --checkpoint outputs/pusht/pusht2d/train/diagnostic_part2_new/last.pt \
  --seeds 800000 800001 \
  --output outputs/pusht/pusht2d/eval/diagnostic_new
```

训练前置检查本身包含1次batch64容量更新、100次固定小批拟合及4＋2次恢复对照更新，均与200更新训练隔离，不将其权重作为正式初始化。

正式20k命令已具备，**本次未执行**：

```bash
python scripts/pusht/train/pusht2d/train_act.py \
  --config configs/pusht/pusht2d/baseline20k_v1.json \
  --output outputs/pusht/pusht2d/train/baseline20k_v1
```

评测入口只允许开发种子800000—800099；[种子清单](../../configs/pusht/pusht2d/evaluation_seeds_v1.json)另保留900000—900499供未来冻结方案后最终测试。评测使用原生10Hz/300步、coverage>0.95，不以源数据success标签判断；动作限定到环境边界[0,512]且记录原始/执行动作及裁剪次数，没有专家接管。每轮保存逐步状态、reward、原始coverage、终止标志、完整视频及结果；异常保留计划分母。评测结果不是GPU性能基准。

## 本次产物

- `outputs/pusht/pusht2d/checks/training_v1/`、`training_v2/`：失败及通过的准备检查。
- `outputs/pusht/pusht2d/train/diagnostic200_part1_v1/`、`diagnostic200_part2_v1/`：前100及恢复到200的配置、日志、权重和完整状态。
- `outputs/pusht/pusht2d/eval/diagnostic200_v1/`：两回合完整结果与视频。

checkpoint、缓存、日志和视频均不进入普通Git。当前只完成训练准备与诊断，未commit/push/发布本次实现。

## 100回合回放拼接

完成开发seed800000—800099评测后，可使用以下入口生成每20回合一组、4行×5列的5段视频。两组模型分别调用，使用各自新的输出目录：

```bash
python scripts/pusht/tools/pusht2d/make_rollout_mosaics.py \
  --evaluation outputs/pusht/pusht2d/eval/decoder1_last_dev100_v1 \
  --label decoder1 \
  --output outputs/pusht/pusht2d/visualizations/decoder_last_dev100_new/decoder1
```

模型、初态编号、当前覆盖率和回合状态随画面显示，按编号从左到右、从上到下排列；原始10fps播放，不裁剪场景，提前结束时保持末帧并标注HELD，这部分不是新增仿真。工具拒绝覆盖输出，核对模型哈希、全部逐步记录及视频帧数，保存manifest与源码副本。

2026-12-05已完成的100初态结果为decoder1末轮9/100、decoder7末轮12/100，无异常；小型汇总和10段视频索引见experiments/pusht/pusht2d/decoder_last_dev100_v1。两组均为开发结果，未使用最终500初态。
