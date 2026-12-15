# 课程代码包范围

本清单供维护者筛选提交内容。正式代码只在当前仓库维护，从当前工作区单独导出代码包。下表不改变 Git 跟踪状态，也不授权删除、移动或发布文件。

## 2.1 范围基线

以 `e5eee6b` 的 393 个 Git 跟踪条目为准，子模块按一个引用计。下列数量用于核对范围，不能当作压缩包文件数。新文件需要单独归类，本清单自身仅供开发使用。

| 归属 | 条目数 | 处理方式 |
|---|---:|---|
| 课程代码候选 | 284 | 后续按运行依赖、测试、文档链接和第三方分发方式复核 |
| 开发仓库保留 | 33 | 保留原路径，默认不随课程代码包交付 |
| 实验材料待定 | 63 | 本阶段不整理，后续按论文和资源清单单独选择 |
| 组员独立工作 | 13 | 保留 `naiwa的时间集成/`，不应用补丁、不复制或合并内容 |

## 课程代码候选

只考虑基线中已跟踪的条目。所有 `.gitkeep` 均归开发仓库。目录范围不能直接用于递归复制工作区。

| 范围 | 数量 | 取舍 |
|---|---:|---|
| 根目录 | 4 | `README.md`、`pyproject.toml`、`THIRD_PARTY_NOTICES.md`、`.gitmodules` |
| `src/`、`scripts/` | 109 | 除两处 `lift/experts/` 外保留。Push-T 正式评测调用 `checks/serve_act_policy.py` 和 `checks/check_act_eval_link.py` |
| `configs/`、`data/lift/lift_act/` | 9 | 配置、协议、划分、诊断输入清单，以及 Lift 的 `splits.json`、两份训练统计量和 `act_source_commit.txt` |
| `tests/` | 33 | 公共与两项任务的测试。两套 ACT 各用独立进程 |
| `experiments/lift/` | 2 | `h_compare_v1/analyze.py` 和 `object_types_failure_analysis_v1/analyze.py`，运行所需历史输入另计 |
| `experiments/pusht/` | 54 | 下列六个目录的程序和配套说明、计划文件 |
| `docs/`、`env/` | 24 | 除历史结构审查、Lift 指标汇总、环境历史快照外的使用说明、约束和补丁 |
| `third_party/` | 49 | Lift 适配源码及许可证，Push-T 的 RoboDojo 子模块引用。子模块源码和仿真资产需分别准备 |

Push-T 保留 `fixed_layout92_act_v1/`、`fixed_layout92_expert_v1/`、`act_prior_ablation_v1/`、`first_push_v1/`、`home_recovery_v1/`、`retract_yaw_v1/`。这些目录存在跨目录导入和源码校验。例如 `run_pairs.py` 校验 `FROZEN_PLAN.md`，`run_parallel.py` 记录 `PARALLEL_SCHEDULE.md`。不得只复制 Python 文件或改写冻结文件。

## 暂不交付的内容

- 开发仓库保留 `.gitignore`、`.gitattributes`、`AGENTS.md`、两份交接、[课程要求](Final_PJ.pdf)、`archive/`、[历史结构审查](../../archive/docs/STRUCTURE_AUDIT.md)、`env/lift/snapshots/`、`src/mlpj/lift/experts/`、`scripts/lift/experts/` 和各处占位文件。早期 Lift 自采专家与 Push-T fixed92 专家分开处理。
- 实验材料待定范围为其余已跟踪的实验记录、计划、重放配置及 `docs/lift/EXPERIMENT_SUMMARY.md`。不改动历史来源。
- 未跟踪的原始示范、仿真资产、缓存、权重、输出、个人报告及展示素材不计入上述数量。本阶段不收集，主要结果对应的权重仍需另行交付。

## 本次导出与复核

从仓库根目录使用已注册的源码包执行以下命令。命令只创建新文件，再次导出请换一个目录，文件名会写入包内说明。

```bash
python scripts/common/tools/export_course_code.py --output outputs/course/pj-arm-code.zip
unzip -t outputs/course/pj-arm-code.zip
sha256sum outputs/course/pj-arm-code.zip
```

[导出程序](../../scripts/common/tools/export_course_code.py)按 Git HEAD 路径和明确列出的新增文件筛选，读取工作区当前内容。导出前检查 Git 状态和新增文件，核对筛选规则。开发工具与[包内说明模板](PACKAGE_README.md.in)留在开发仓库。只有提交副本会调整文档导航、移除开发专用指引并将未提供的历史资料链接标记为外部输入。冻结计划保留原文和原哈希。

按 `e5eee6b` 基线清点，284 个候选条目减去一个 Git 子模块引用、两个重复单轮入口，加上两个 Push-T 模块、三份新测试，得到 286 个文件。另有包内使用说明 `COURSE.md` 和清单 `SHA256SUMS`，合计 288 个文件。其中 `scripts/pusht/tools/with_webrtc.sh` 属于运行工具。历史专家的独立测试与对应专家代码仅留在开发仓库。

解压后在新目录绑定原始 Git 基线，按 `COURSE.md` 核对清单。抽查工作区与包内入口逐字节一致，使用独立 Python 进程执行三个测试目录。RoboDojo、XPolicyLab 按固定提交从本机检出初始化，设备路由补丁只应用于临时副本。未验证从公网首次下载安装所有依赖。两条运行计划预览均只到开发组，未启动 Push-T 最终组。

交付时仍需确认成员名单与分工。需要另交的权重、结果、个人报告和展示材料不由此工具收集。
