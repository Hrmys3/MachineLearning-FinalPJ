# 2.3 代码目录与迁移方案

本页保留基于 `e5eee6b` 的原始方案和验收条件。范围见[课程代码包清单](COURSE_SUBMISSION.md)。2026-12-15 已完成下表的路径变更与原位整理。组员目录、历史产物、权重、第三方源码和冻结计划保持原样。当前执行与验证记录见 [Lift 交接](../../HANDOFF_LIFT.md)和 [Push-T 交接](../../HANDOFF_PUSHT.md)。

## 路径变更清单

保留用户正在使用的训练、部署和评测命令。Lift 的单轮入口已合并。Push-T 原命令继续负责参数解析，由包内两个新模块提供实现。

| 批次 | 原路径 | 目标与理由 | 调用方及联动 | 验收与历史兼容 |
|---|---|---|---|---|
| 3.3 | `scripts/lift/eval/eval_act_logged.py` | 单轮命令统一用现有 `scripts/lift/eval/eval_act_one.py`，撤下重复脚本 | 更新根 README 单轮示例，检查所有可执行命令。组员独立文档与历史交接保留原版本说明 | 先比较两个入口的帮助和参数解析。旧命令已撤下，组员材料保持原样 |
| 3.3 | `src/mlpj/lift/eval/eval_act_logged.py` | 复用现有 `src/mlpj/lift/eval/eval_act_one.py` 的 `run_worker()`，撤下只转调该函数的模块 | 与上一行同时处理。`run_act_validation.py` 已调用单轮正式入口，`lift_protocol.py` 按目录采集源码 | 核对逐轮命令、异常处理及新源码快照。旧快照保持原样，调试入口 `eval_act_debug.py` 功能不同，保留 |
| 4.1 | `scripts/pusht/train/train_act.py` | 把 `prepare_data()` 和训练主体提取至 `src/mlpj/pusht/trainer.py`，原脚本负责参数、校验与调用 | `scripts/pusht/tools/run_experiment.py`、独立训练、`--prepare-only`、续训。源码复制列表同时收录入口和新模块 | 新增快照完整性测试。相同源码才允许续训，历史任务用原检出续训。保留 decoder、训练参数、统计量和 checkpoint 校验 |
| 4.2 | `scripts/pusht/checks/serve_act_policy.py` | 把权重绑定、服务运行主体提取至 `src/mlpj/pusht/policy_server.py`，原脚本继续提供正式和短回合命令 | `eval_batch.py`、`test_decoder_binding.py`、`test_eval_batch.py`、README、`docs/pusht/ACT_EVAL_LINK.md` 和 `EVAL_PROTOCOL.md`。测试从新模块导入绑定函数 | 保留 `server_source.py` 入口快照，另存实现源码。测试 best/last、哈希不匹配、服务参数和停止条件。fixed92 的服务器独立保留 |

新增 Push-T 模块沿用 `mlpj.common.paths.PROJECT_ROOT`，避免把脚本中的 `__file__` 层级和快照路径直接搬入包。第三方模型仅在实际运行时加载。拆分前后核对随机数初始化顺序、数据索引、动作标签和退出码。新模块纳入后重新清点提交候选，不能照搬 284 个条目的基线数。

## 3. Lift 原位整理

下列路径相对于 `src/mlpj/lift/`，保留 `scripts/lift/` 下对应入口。整理前有 23 个文件调用 `chdir`，其中 5 个属于暂不处理的历史专家。其余 18 个按下表分批处理。目标是模块导入不切换工作目录、不解析外部参数、不启动任务。仓库内置路径用项目根目录解析，用户命令仍以仓库根目录为准。

| 批次 | 原位文件 | 用途、调用与验证 |
|---|---|---|
| 3.1 | `data/prepare_lift_splits.py`、`data/cache_lift_data.py`、`data/inspect_lift_dataset.py` | 将顶层执行移入主函数。前两者由完整入口调用，第三个独立检查。用临时输入验证重复运行不覆盖、缓存字段和预览输出保护，检查导入无读写任务 |
| 3.2 | `data/prepare_random_lift_states.py`、`data/prepare_object_lift_states.py`、`data/replay_lift_source.py` | 保留初态准备、物体变体和示范重放接口。核对随机集路径、种子、清单及哈希检查，避免改变历史初态 |
| 3.3 | `eval/eval_act_one.py`、`eval/run_act_validation.py`、`eval/run_object_lift_validation.py`、`eval/eval_act_debug.py` | 结合上表重复入口处理。检查单轮、批量、跨物体的参数传递，保留首次越线、连续确认、末步和保持指标的区别，不改变接管时机 |
| 3.4 | `train/train_act_lift.py`、`train/train_act_smoke.py` | 保留完整入口和短训练命令。检查配置覆盖、模型层号、输出保护与源码记录 |
| 3.5 | `checks/test_lift.py`、`checks/test_lift_camera.py`、`checks/test_act_model.py` | 前两项将顶层仿真移入主函数。检查导入不创建环境。实际环境具备时依次检查物理、相机和模型 |
| 3.6 | `tools/adapt_act.py`、`tools/benchmark_speed.py`、`tools/inspect_act_dataflow.py` | 适配器只在执行时复制，保留拒绝覆盖行为。核对测速参数和历史数据流工具的权重限制，不重新生成适配包 |

现有回归重点为 `tests/lift/` 的 `test_reproduction.py`、`test_experiment.py`、`test_training_cli.py`、`test_lift_protocol.py`、`test_lift_latency.py`、`test_phase_diagnostics.py`、`test_object_variants.py`、`test_speed_options.py` 和 `test_act_dataflow.py`。导入副作用与重复入口等缺口另补测试。

## 4. Push-T 保留路径及原因

下列包文件相对于 `src/mlpj/pusht/`。现有数据、模型、评测模块按职责分组说明，暂不再套子目录。直接移动会影响训练源码清单、fixed92 导入或权重验证。

| 职责 | 保留文件 | 主要调用和验证 |
|---|---|---|
| 数据与采样 | `act_data.py`、`act_dataset.py`、`act_sampling.py`、`residual_data.py` | 正式训练、短训练、离线审计和 fixed92。核对同索引标签、掩码、残差还原和训练集统计量 |
| 模型与训练 | `decoder.py`、`act_checkpoint.py`、`act_training.py`、`plot_training.py` | 训练、服务、诊断共用。保留源码名和层号证据。仅格式化 decoder 也可能破坏已有源码哈希绑定 |
| 评测 | `eval_batch.py`、`eval_outcome.py`、`coverage.py` | 保持开发组与最终组分离、600 步协议和计划分母。用模拟进程测试异常，不启动最终测试 |
| 环境 | `assets.py`、`task_checks.py` | 保留规划器准备和仿真任务检查入口，核对设备参数及子模块要求 |

**4.3 客户端暂留原位。** `scripts/pusht/checks/check_act_eval_link.py` 提供 `main`、`ROOT` 和 GPU 检查。正式单布局、`replay_demo_layout0.py` 和专家 `reconstruct.py` 直接导入，fixed92 的 `client.py` 通过 `runpy.run_path` 加载，配对消融与恢复诊断还记录该文件。保留入口和实现，先在说明中写清双重用途。诊断脚本也保留现有相互导入路径。

回归重点为 `tests/pusht/` 的 `test_act_sampling.py`、`test_act_masked_batch.py`、`test_residual_data.py`、`test_act_checkpoint.py`、`test_decoder_binding.py`、`test_eval_batch.py`、`test_eval_outcome.py`、`test_coverage.py`、`test_fixed92_entrypoints.py` 和 `test_gpu_sharing_limits.py`。4.1 与 4.2 分开验证，再预览完整命令。

## 5. 混合控制与历史实验

`experiments/pusht/fixed_layout92_act_v1/` 继续作为独立实现目录，已补充阅读顺序和运行条件。保留同目录导入和冻结计划所核对的源码，不复制另一套控制器。

| 职责 | 现有文件 |
|---|---|
| 数据来源与模型 | `fixed92_paths.py`、`train.py`、`analyze.py`，专家生成另在相邻的 `fixed_layout92_expert_v1/` |
| 定位与工具坐标 | `table_pose.py`、`visual_retarget.py`、`tip_xy.py` |
| 接触模板与推动 | `train_push_skills.py`、`contact_feedback.py`、`push_skill_policy.py` |
| 模型辅助与回位 | `local_head.py`、`home_recovery.py`，配套纠偏、局部模型与重定向训练工具原位保留 |
| 部署与检查 | `server.py`、`client.py`、`run_development.sh`、`summarize_development.py` |

检查 `act_prior_ablation_v1/run_pairs.py` 与 `run_parallel.py` 的计划、源码和启动路径。验证 fixed92 入口测试、Shell 语法和冻结计划校验值。保持延时诊断与正式评测独立。

## 6. 公共代码与验收

`src/mlpj/common/` 保留 `paths.py`、`experiment.py`、`preflight.py`、`performance.py` 和硬件监控工具。数据路径、相机顺序、动作语义及评分规则归各任务。公共包初始化不加载仿真框架。

每批仅检查相关调用、测试与文档。公共流程用 `tests/common/test_experiment.py` 检查。两项 ACT 分环境、分进程验证，完整入口可用 `--dry-run` 核对命令。若缺少仿真或模型资源，单列未验证项。不要用静态检查或预览代替闭环结果。
