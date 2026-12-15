# 仓库结构

从[项目首页](../README.md)选择 [Lift](lift/RUN.md) 或 [Push-T](pusht/RUN.md)。所有命令从仓库根目录执行。项目按任务分开实现，公共包只负责路径、运行检查、阶段编排、计时和硬件监控。

## 从命令找到实现

| 功能 | Lift | Push-T |
|---|---|---|
| 完整运行 | [run_experiment.py](../scripts/lift/tools/run_experiment.py) | [run_experiment.py](../scripts/pusht/tools/run_experiment.py) |
| 数据约定 | [示范划分](../data/lift/lift_act/splits.json) · [数据处理](../src/mlpj/lift/data/) | [示范划分](../configs/pusht/splits_v1.json) · [采样与掩码](../src/mlpj/pusht/act_dataset.py) |
| 训练 | [入口](../scripts/lift/train/train_act_lift.py) · [实现](../src/mlpj/lift/train/train_act_lift.py) | [入口](../scripts/pusht/train/train_act.py) · [实现](../src/mlpj/pusht/trainer.py) |
| 单轮推理 | [入口](../scripts/lift/eval/eval_act_one.py) · [控制与记录](../src/mlpj/lift/eval/eval_act_one.py) | [策略服务](../src/mlpj/pusht/policy_server.py) · [客户端](../scripts/pusht/checks/check_act_eval_link.py) |
| 批量评测 | [批量入口](../scripts/lift/eval/run_act_validation.py) · [指标实现](../src/mlpj/lift/eval/lift_protocol.py) | [开发组](../scripts/pusht/eval/eval_act_development.py) · [最终组](../scripts/pusht/eval/eval_act_final.py) · [评分](../src/mlpj/pusht/eval_outcome.py) |

Lift 把训练和评测的有效参数保存在 `parameters.yaml`，批量运行器调用单轮入口。Push-T 的训练源码快照同时收录 `train_act.py` 和 `trainer.py`。续训需要匹配原始源码与配置。正式策略服务保存命令入口、服务实现和 Decoder 约束，客户端同时支持短回合诊断和正式评测。fixed92 的服务与正式训练权重分别管理。

## 配置与外部资源

- [Lift 配置](../configs/lift/default.yaml)管理训练、评测和性能参数。[Push-T 配置](../configs/pusht/default.yaml)与[布局协议](../configs/pusht/eval_protocol_v1.yaml)分别管理模型和布局。两项任务的状态与动作语义、相机顺序和成功条件各自独立。
- `data/lift/` 和 `data/pusht/` 存放本地示范、缓存与仿真资源。仓库仅提供 Lift 的示范编号、训练统计量和适配来源记录。下载示范后仍需准备数据。
- `outputs/lift/` 与 `outputs/pusht/` 接收运行产物。新任务使用独立目录。复核时以当次配置、源码、权重及初态校验值为准。
- [Lift 的 ACT 适配副本](../third_party/lift/act_lift/)随仓库提供。Push-T 依赖 [RoboDojo 子模块](../.gitmodules)及其嵌套仓库，设备路由和 Isaac Lab 兼容补丁见[环境要求](../env/pusht/README.md)。
- [实验入口](../experiments/README.md)列出分析程序、单示范专家与混合控制。运行独立实验前先核对配套输入。

## 分任务测试

按[自动化测试](../README.md#自动化测试)分别运行公共、Lift 和 Push-T 用例，避免两个 `detr` 共享同一 Python 模块缓存。测试使用 pytest。Lift 缓存一致性用例需要已生成的示范缓存。Push-T 覆盖率计算需要 Shapely，序列化检查需要 OmegaConf，设备路由检查需先应用 RoboDojo 规划器补丁。真实物理、相机和策略服务检查分别从 `scripts/<任务>/checks/` 执行。
