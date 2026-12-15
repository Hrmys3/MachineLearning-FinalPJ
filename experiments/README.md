# 实验入口与复核条件

从示范训练新模型时，先使用 [Lift 主流程](../docs/lift/RUN.md)或 [Push-T 主流程](../docs/pusht/RUN.md)。下列程序处理特定对照、诊断或独立控制方案。程序引用的权重、真实示范、运行日志及历史清单需要单独准备。所有路径相对于仓库根目录。

## Lift

| 研究问题 | 入口与输入 |
|---|---|
| 改变每次执行长度 H 有何影响 | [配对分析](lift/h_compare_v1/analyze.py)读取同一组初态上 H=1、2、5 的逐步记录、配置和汇总。检查点、初态和其他参数应一致。 |
| 哪些物体和初态没有达到抬升条件 | [跨物体失败分析](lift/object_types_failure_analysis_v1/analyze.py)读取 `outputs/lift/object_types_dev100_v1/` 中方块、圆柱、球的配对记录。需要逐步状态、预测块与诊断图像。先核对[生成条件](../docs/lift/OBJECT_GENERALIZATION.md)，再指定新分析目录。 |

两项分析都依赖已有评测输入。新运行可以先在[阶段转换诊断](../docs/lift/RUN.md#阶段转换诊断)中了解日志字段和动作时序。评测初态编号与源示范编号分开管理。

## Push-T

| 研究问题 | 入口与输入 |
|---|---|
| 如何从固定初态制作专家示范 | [初态重建](pusht/fixed_layout92_expert_v1/reconstruct.py) · [专家策略](pusht/fixed_layout92_expert_v1/driver.py) · [示范封装](pusht/fixed_layout92_expert_v1/package_demo.py) |
| 单示范模型如何与模板及反馈结合 | [fixed92 训练、推理和闭环](pusht/fixed_layout92_act_v1/README.md) · [混合控制方法](../docs/pusht/DIVERSE_TRAINING_AND_INFERENCE.md) |
| ACT 姿态先验如何影响推动 | [配对冻结计划](pusht/act_prior_ablation_v1/FROZEN_PLAN.md) · [配对入口](pusht/act_prior_ablation_v1/run_pairs.py) · [并行排期](pusht/act_prior_ablation_v1/PARALLEL_SCHEDULE.md) |
| 第一次推动和后续撤回如何影响误差 | [布局 5 首推对照](pusht/first_push_v1/PLAN.md) · [撤回与偏航对照](pusht/retract_yaw_v1/PLAN.md) |
| 如何识别误回位并恢复推进 | [回位恢复筛查](pusht/home_recovery_v1/PLAN.md) · [独立快照诊断](pusht/home_recovery_v1/SNAPSHOT.md) |

fixed92 从官方示范 92 重建初态，使用独立录制的专家轨迹。官方布局 0、训练示范 0、重建后本地示范 0 分属不同编号系统。标准开发评测只用布局 0–9，最终测试使用 10–29。首推、撤回、回位和延长至 1,000 或 1,500 步的诊断均需单独解释。

配对运行器核对冻结计划、源码、模型和布局的 SHA256。冻结计划中的 `outputs/pusht/checks/diverse_final20_1500_v1/parameters.yaml` 指向原实验机清单，仓库保留[诊断输入信息](../configs/pusht/diverse_diagnostic_inputs.json)。缺少原始清单时无法复核历史绑定。更换输入需要另建实验记录。
