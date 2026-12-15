# 仓库结构

本项目采用 `src/mlpj/` Python包与按任务分类的资源目录。根README提供运行方法；先在所选环境中注册源码包，再从仓库根目录执行脚本。

| 目录 | 用途 |
| --- | --- |
| `src/mlpj/common/` | 根目录定位、运行条件检查、分阶段命令执行、计时和硬件监控 |
| `src/mlpj/lift/` | Lift配置、数据、训练、评测、专家与检查实现 |
| `src/mlpj/pusht/` | Push-T 资产与场景、ACT 数据和训练组件、覆盖率评分 |
| `scripts/lift/` | Lift入口，内部按checks/data/train/eval/experts/tools分类 |
| `scripts/pusht/` | Push-T 环境检查、固定划分训练、单布局、开发组和最终测试入口 |
| `scripts/common/tools/` | 共享硬件监控入口 |
| `tests/{common,lift,pusht}/` | 自动化测试；相机和真实模型检查仍在scripts |
| `configs/lift/default.yaml`、`configs/pusht/default.yaml` | 两项任务分别配置 ACT 输出层。Lift 的训练、评测和性能参数仍由 Lift 配置管理 |
| `data/{lift,pusht}/` | 下载数据、缓存和实际初态；大资源默认忽略 |
| `outputs/{lift,pusht}/` | 模型、冻结参数、日志、CSV和动画；默认忽略 |
| `experiments/{lift,pusht}/` | 实验方案、小型清单、指标与分析；Push-T 还在此保留 fixed92 专家及单示范 ACT 专用入口 |
| `third_party/lift/act_lift/` | 已跟踪的ACT适配副本，包含原许可证 |
| `third_party/lift/act/` | 可选上游副本，默认忽略 |
| `third_party/pusht/` | 固定RoboDojo子模块及其XPolicyLab、IsaacLab、CuRobo依赖 |
| `docs/course/` | [课程要求](course/Final_PJ.pdf)和[代码包范围清单](course/COURSE_SUBMISSION.md)，供开发与提交核对 |
| `docs/{lift,pusht}/` | 各任务说明；当前性能说明在docs/lift/PERFORMANCE.md |
| `env/{lift,pusht}/` | 各任务环境要求及依赖记录 |
| `archive/{lift,pusht}/` | 历史辅助材料，不是运行必经入口 |

可复用实现位于对应的`mlpj`模块；Lift运行器和Push-T部分环境/通信诊断保留脚本实现。原有文件名继续使用，旧目录不保留兼容入口。共享包和任务包的初始化不加载Isaac或MuJoCo；不要为复用文件名而混用动作、相机和成功判定语义。源码包的根目录定位面向仓库检出与可编辑安装。

[Lift 完整入口](../scripts/lift/tools/run_experiment.py) 和 [Push-T 完整入口](../scripts/pusht/tools/run_experiment.py) 分别编排各自的数据准备或训练及开发评测，支持 `--dry-run`。两者共用 `run.json` 记录各阶段命令和退出状态，各任务独立定义成功指标。

Lift 批量评测调用 `scripts/lift/eval/eval_act_one.py`，每批冻结 `parameters.yaml` 并记录源码。Push-T 的 `scripts/pusht/eval/eval_act_one.py` 使用独立的策略服务和 Isaac 客户端，由 `eval_act_development.py` 编排开发组。`eval_act_final.py` 单独编排全部最终测试布局，冻结方案后再运行。相同文件名对应不同协议，脚本路径应带上任务目录。

### Push-T 入口与实现

- [训练命令](../scripts/pusht/train/train_act.py)负责参数解析，[trainer.py](../src/mlpj/pusht/trainer.py)负责数据准备、训练和续训。新任务保存这两个文件及其依赖的源码快照。
- [服务命令](../scripts/pusht/checks/serve_act_policy.py)调用 [policy_server.py](../src/mlpj/pusht/policy_server.py)。[仿真客户端](../scripts/pusht/checks/check_act_eval_link.py)同时服务短回合诊断与正式单布局评测。fixed92 依赖该客户端的路径，另有独立策略服务。
- [单示范与混合控制](../experiments/pusht/fixed_layout92_act_v1/README.md)和配对消融保留原目录与冻结计划。评测时核对训练记录、权重及模板来源。

## 分任务测试

在各自准备好的 Python 环境中，从仓库根目录分别启动测试。两套 ACT 都通过 `detr` 导入上游实现，同进程收集所有测试可能复用另一套模型模块。

```bash
# Lift
python -m pytest -q tests/lift

# Push-T，先按下文核对依赖及补丁
python -m pytest -q -rs tests/pusht
```

Push-T 同时包含函数式测试和 unittest 用例，使用 pytest 收集两类测试。覆盖率计算依赖 Shapely，序列化测试需要 OmegaConf。共享工具有测试时另运行 `python -m unittest discover -s tests/common -v`。真实相机、训练和闭环检查仍从各任务的 `scripts/` 入口执行。

早期目录迁移保留了实验来源提交、校验值和源码快照。历史快照中的路径表示当时的实现，迁移后的本地资源仍须按任务核对，详见[目录与资源核查](../archive/docs/STRUCTURE_AUDIT.md)。

普通克隆包含代码、适配ACT、Lift划分/统计量和小型实验记录，不包含示范、缓存、权重、完整日志和视频。`.gitkeep`只保留未实现任务或运行资源的目录边界。第三方README保留上游内容，项目运行以根README为准。

## 任务隔离与分支

`main` 同时维护 Lift 与 RoboDojo 三维 Push-T。`pusht` 从 `0fdbaa9` 分出，本次集成范围截至 `226c63d`。任务共享 `mlpj` 包壳、`common`、仓库级文档与版本历史。切换分支不会隔离未跟踪数据、已安装的 Python 环境或 GPU。

- [Lift](../README.md#lift) 使用独立的 MuJoCo、robosuite 和适配 ACT。示范划分见 [splits.json](../data/lift/lift_act/splits.json)。
- [Push-T](../README.md#push-t) 使用 [固定示范划分](../configs/pusht/splits_v1.json)和[评测布局](../configs/pusht/eval_protocol_v1.yaml)。RoboDojo 是 Git 子模块，另含 XPolicyLab、Isaac Lab 和 CuRobo。初次检出和版本检查见根 README 的 Push-T 章节。
- Git 子模块指针不包含本地补丁。[仿真环境](../env/pusht/README.md)列出依赖与补丁要求。设备路由测试需要 RoboDojo 规划器补丁，[Push-T Decoder 回归](pusht/DATA_AND_ACT.md#decoder末层输出修复)支持固定版本原版和已有历史末层补丁，项目按模型选择输出层。保留各子模块中已有的本地修改。
