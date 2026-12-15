# 实验入口与复核条件

从示范训练新模型时，先使用 [Lift 主流程](../docs/lift/RUN.md)或 [Push-T 主流程](../docs/pusht/RUN.md)。下列程序处理特定对照、诊断或独立控制方案。程序引用的权重、真实示范、运行日志及历史清单需要单独准备。所有路径相对于仓库根目录。

## Lift

| 研究问题 | 入口与输入 |
|---|---|
| 怎样复核抬升与保持 | [20 个验证初态](lift/success_criteria/README.md) · [300 轮高度重评分](lift/height_sensitivity/README.md) |
| 训练与执行策略带来哪些变化 | [训练种子与保持开关](lift/seed_comparison/README.md) · [六档执行长度](lift/execution_horizon/README.md) |
| 预测块怎样重叠使用 | [时间集成](lift/temporal_ensemble/README.md) · [接触时序](lift/contact_diagnostics/README.md) |
| 改变每次执行长度 H 有何影响 | [配对分析](lift/h_compare_v1/analyze.py)读取同一组初态上 H=1、2、5 的逐步记录、配置和汇总。检查点、初态和其他参数应一致。 |
| 哪些物体和初态没有达到抬升条件 | [跨物体失败分析](lift/object_types_failure_analysis_v1/analyze.py)用 `--input` 指定方块、圆柱、球的配对记录目录，默认读取历史路径 `outputs/lift/object_types_dev100_v1/`。需要逐步状态、预测块与失败轮次的 GIF。详见[生成条件和运行示例](../docs/lift/OBJECT_GENERALIZATION.md#运行入口)。 |

两项分析都依赖已有评测输入。新运行可以先在[阶段转换诊断](../docs/lift/RUN.md#阶段转换诊断)中了解日志字段和动作时序。评测初态编号与源示范编号分开管理。

## Push-T

| 研究问题 | 入口与输入 |
|---|---|
| 教师指令能否重放，三示范 ACT 能否自主推动 | [教师重放与自主执行](pusht/teacher_replay/README.md)含采样对照、训练与 1,000 步诊断 |
| 如何从固定初态制作专家示范 | [初态重建](pusht/fixed_layout92_expert_v1/reconstruct.py) · [专家策略](pusht/fixed_layout92_expert_v1/driver.py) · [示范封装](pusht/fixed_layout92_expert_v1/package_demo.py) |
| 单示范模型如何与模板及反馈结合 | [fixed92 训练、推理和闭环](pusht/fixed_layout92_act_v1/README.md) · [混合控制方法](../docs/pusht/DIVERSE_TRAINING_AND_INFERENCE.md) |
| ACT 姿态先验如何影响推动 | [配对冻结计划](pusht/act_prior_ablation_v1/FROZEN_PLAN.md) · [配对入口](pusht/act_prior_ablation_v1/run_pairs.py) · [并行排期](pusht/act_prior_ablation_v1/PARALLEL_SCHEDULE.md) |
| 第一次推动和后续撤回如何影响误差 | [布局 5 首推对照](pusht/first_push_v1/PLAN.md) · [撤回与偏航对照](pusht/retract_yaw_v1/PLAN.md) |
| 如何识别误回位并恢复推进 | [回位恢复筛查](pusht/home_recovery_v1/PLAN.md) · [独立快照诊断](pusht/home_recovery_v1/SNAPSHOT.md) |

fixed92 从官方示范 92 重建初态，使用独立录制的专家轨迹。官方布局 0、训练示范 0、重建后本地示范 0 分属不同编号系统。标准开发评测只用布局 0–9，最终测试使用 10–29。首推、撤回、回位和延长至 1,000 或 1,500 步的诊断均需单独解释。

配对运行器核对冻结计划、源码、模型和布局的 SHA256。冻结计划中的 `outputs/pusht/checks/diverse_final20_1500_v1/parameters.yaml` 指向原实验机清单，仓库保留[诊断输入信息](../configs/pusht/diverse_diagnostic_inputs.json)。缺少原始清单时无法复核历史绑定。更换输入需要另建实验记录。

### 四个使用固定输入或位置参数的历史程序

以下程序没有 `--help` 接口。复核前先确认数据、环境、固定输出位置和实验计划。

- [首推实验](pusht/first_push_v1/run.py)的第一个位置参数是空闲 GPU 的 UUID。它读取双端环境变量和诊断输入清单，使用布局 5，写入 `outputs/pusht/eval/local_first_push_v1`。[本地评分](pusht/first_push_v1/score_local.py)的第一个位置参数是对应实验目录。
- [右腕投影](pusht/home_recovery_v1/right_wrist_projection.py)直接读取布局 36 和 39 的既有记录、官方示范 0 及多布局模型 `head.npz`。[漏检表](pusht/home_recovery_v1/miss_table.py)在加载时即读取 `outputs/pusht/checks/` 下回位筛查、右腕和视角分析的汇总表，以及对应客户端逐步结果。两者均依赖原实验目录结构。
