# Push-T 小组版交接

小组代码以 submission 的 d35aced 为基础。开发记录保留在 development-backup 分支。[三示范与教师重放](experiments/pusht/teacher_replay/README.md)使用独立协议，G5–G6 为同一次训练的两个节点，G7–G10 用于采样和代理标签对照。1,000 步自主推动、指令重放与原 600 步开发评测分别统计。

已核对三份教师数值轨迹、参数、归一化和六份新增权重的离线前向。未重训或执行真实仿真。运行前按[环境与资产](docs/pusht/RUN.md)准备子模块和模拟器，视觉训练另需带 RGB 的示范。历史对照未迁移固定场景闭环与中间节点筛选。
