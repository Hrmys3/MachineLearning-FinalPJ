# 环境要求

Lift 的运行要求、已验证版本及限制见 [Lift 环境](lift/README.md)。这些版本来自历史验证环境，不代表当前服务器已安装或重新验收。

Push-T 的仿真端和策略端使用独立 Python 环境。[Push-T 环境](pusht/README.md) 记录已验证的 Isaac Sim 5.1、Isaac Lab 配套版本及兼容补丁要求。固定划分训练、独立策略服务与 Isaac 闭环使用各自验证过的环境。两端 PyTorch 版本分别记录，运行时按入口选择解释器。

两套 ACT 都使用顶层 Python 包 `detr`，来源分别为 `third_party/lift/act_lift` 和 `third_party/pusht/RoboDojo/XPolicyLab/policy/ACT`。同一解释器进程中的模块缓存可能造成串用，训练、评测和测试应分进程运行。Lift 默认取首层，Push-T 默认取末层。Push-T 项目入口兼容固定的原版 XPolicyLab 和历史末层补丁，推理层须与权重一致。

各环境通过可编辑安装导入 `mlpj`。项目包本身不自动安装仿真或训练依赖。训练、策略推理和图形渲染条件应分别验证。

`lift/snapshots/` 是历史依赖快照，不是完整可移植锁文件。本仓库尚未完成空白机器端到端复现。
