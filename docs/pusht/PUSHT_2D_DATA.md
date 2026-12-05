# 二维 PushT 数据固定与审计

2026-12-04；本次只准备数据，不训练。源码基线为 `f20c2ba932e550b37f349d04b3a839c3c248c9e3`，运行于 `pusht_2d` 分支未提交工作区；审计脚本哈希见实验摘要。环境为 LeRobot 0.3.3，配套版本见[环境说明](../../env/pusht/pusht2d/README.md)。

## 固定来源

采用官方 [lerobot/pusht 的固定提交](https://huggingface.co/datasets/lerobot/pusht/tree/6e1d9c95aaf8abb19342e723935b6af7c54b5903)，完整 revision 为 `6e1d9c95aaf8abb19342e723935b6af7c54b5903`，对应查询时的 `v2.1` 标签。后续下载使用 SHA，不跟随 main 或可移动标签。

配置见 [dataset_v1.json](../../configs/pusht/pusht2d/dataset_v1.json)。实际 `meta/info.json` 为 v2.1，与安装的 LeRobot 读取器一致；数据卡内嵌示例仍写 v2.0，以实际元数据和读取检查为准。数据卡标注 MIT，原文件保留。

完整下载包含 418 文件、9,493,572 字节；逐文件与 Hub 的 LFS SHA256 或 Git blob SHA1 校验一致，另生成本地 SHA256 清单。资源存放于 `data/pusht/pusht2d/lerobot_pusht_v21_6e1d9c95aaf8/`，不进入普通 Git 历史。

## 数据与划分

206 条示范、25,650 帧，10Hz；轨迹最短49帧、中位122帧、最长246帧。RGB 为96×96，源视频为AV1；状态与动作均为二维。依据 gym-pusht 0.1.6 源码，状态是推点位置，动作是 `[0,512]` 范围内的绝对 xy 目标，由环境PD控制器执行，不是位移增量或关节角。

[固定划分](../../configs/pusht/pusht2d/splits_v1.json) 使用 NumPy `default_rng(20261204).permutation(206)`，按前166、后20、后20切分并分别排序，不按轨迹质量筛选：

| 用途 | 示范数 | 真实帧数 |
| --- | ---: | ---: |
| train | 166 | 20,482 |
| validation | 20 | 2,668 |
| heldout | 20 | 2,500 |

总资源超过200条，但当前训练预算为166条。上游 `splits.train=0:206` 不能直接当作本项目训练划分。heldout 仅做完整性检查，没有用于选模或人工挑选视觉结果；可视化及动作块诊断均来自训练池。公共数据的项目内保留集不代表此前研究从未使用。

## 已完成检查与发现

- 全部 parquet：帧数、连续全局索引、episode及帧索引、任务索引、10Hz时间戳、二维形状、有限数值、状态/动作范围及reward范围通过。
- 全部206个视频、25,650帧经PyAV完整解码；每帧尺寸、视频帧数和时间戳与表格一致。全部418个文件完成远端哈希核验。
- LeRobot原生读取器在离线模式读取6条训练示范的首/中/末位置，共18处；100步动作块等于同索引源动作。越界部分重复末动作且 `action_is_pad=True`，不能当作真实监督帧。
- 上述18处TorchCodec图像与PyAV RGB结果在1/255容差内一致；训练图像拼图人工检查通过。蓝色推点与状态投影的平均误差0.716像素，上下翻转对照为15.599像素，支持当前RGB方向无需翻转。此为抽样诊断，不能声称证明全部帧的物理因果对齐。
- **全部 `next.success=False`**；全部206条的最后两帧均 `next.done=True`，但没有轨迹的最后两帧状态相同。保留源数据，不按首次done裁剪，不据success标签判定示范无效或计算成功率。
- 每条示范最大 `next.reward` 落在约0.81315—0.94888，不能直接解释为当前环境归一化reward或原生成功。没有从该数据完成物理重放或追溯源转换的全部标签语义。

当前 gym-pusht 原生规则为 `coverage > 0.95` 才成功；运行时reward为 `clip(coverage / 0.95, 0, 1)`，注册环境上限300步。上述规则来自当前安装源码，不反向赋予旧示范reward同样含义。正式评测应使用实时 `info.is_success` 和 `info.coverage`，终止/超时边界仍需在评测入口验收。

## 训练统计及使用边界

训练统计只包含166条训练示范的20,482个真实帧，不含padding、验证或heldout。状态/动作使用float64总体均值与标准差；RGB以全部训练帧、RGB/255像素计算逐通道统计。结果见实验目录中的 `train_stats.json`。

审计当时这些统计尚未接入训练入口；后续已由[二维训练入口](PUSHT_2D_TRAINING.md)显式加载并验证。LeRobot上游默认读取器仍可加载全206条的元数据统计，不应绕过项目入口直接套用。原生统计接口需要将JSON值转换为合适的张量与形状；若使用ImageNet图像归一化，也必须在配置中明确，不能默默切换。原始数据目录的元数据未修改。

## 复核入口与产物

从仓库根目录、已配置二维环境执行。下载会核验固定远端文件，审计本身可离线；每次使用新的输出目录，已有报告不覆盖：

```bash
python scripts/pusht/data/pusht2d/download_dataset.py --receipt outputs/pusht/pusht2d/data_recheck_v2/remote_verification.json
HF_HUB_OFFLINE=1 python scripts/pusht/data/pusht2d/audit_dataset.py --output outputs/pusht/pusht2d/data_recheck_v2/audit
```

本次最终报告位于 `outputs/pusht/pusht2d/data_audit_v1/final_audit/`，远端核验收据在其上一级；早期审计与标签排查证据保留。小型审计摘要、划分哈希、训练统计和源码哈希见 [实验摘要](../../experiments/pusht/pusht2d/data_audit_v1/summary.json)。完整逐轨迹记录、清单、日志与训练集拼图仅保存在outputs。

本次数据审计没有优化器更新、正式训练或任务成功率结果。后续训练前四步验收已完成，见[训练验收](PUSHT_2D_TRAINING.md)；后续20k实验见[PUSHT_2D_ROADMAP.md](PUSHT_2D_ROADMAP.md)。
