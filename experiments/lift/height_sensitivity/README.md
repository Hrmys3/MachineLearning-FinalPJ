# 跨物体的高度阈值与保持时长

杨娇对既有跨物体轨迹校准桌面高度，改变评分阈值与保持时长。整理后的脚本同时复核原有 48 种组合和论文第 2.6.2、4.4.4 节的首次达标时序。仅离线改变判据，保持规则仍按原生 4 cm 高度与连续 10 步触发。实验使用 L2、H=2、20 Hz，每种物体 100 个配对开发初态、每轮 100 步。

## 复核论文结果

在代码根目录执行。可视化材料中的逐初态表已按各阈值给出首次抬升步，足以复算补图 1 和补表 5 的统计量。该表不含完整的逐步轨迹，此时 `sensitivity` 输出为空。

```bash
python experiments/lift/height_sensitivity/analyze.py \
  ../04_实验结果与可视化/01_Lift/04_跨物体/阈值复核_逐初态.csv
```

首次抬升取 ACT 发出动作后的首次越线，只对成功回合统计均值。`successes` 按方块、圆柱、球排列。四档均为 98、97、95 个成功回合。在三者共同成功的 93 个初态内，圆柱比方块平均多用 2.95、2.73、2.78、2.83 步，球多用 4.38、4.38、4.65、4.81 步。

## 复算 48 种组合

按根 README 注册源码，按资源包目录放好 `data/lift/height_sensitivity/height.npz` 后执行第一条命令。也可用[跨物体评测](../../../docs/lift/OBJECT_GENERALIZATION.md)生成完整目录，再执行第二条命令。

```bash
python experiments/lift/height_sensitivity/analyze.py
python experiments/lift/height_sensitivity/analyze.py outputs/lift/object_types_dev100_new
```

精简数据取自 `outputs/lift/object_types_dev100_v1/{box,cylinder,sphere}/episode_XXXX/steps.csv`，不参与训练。三个数组的维度均为 `(3, 100, 100)`，依次为物体、初态 0–99 和控制步 1–100。`cube_z_after` 为动作后质心高度，单位米，`native_success` 为环境达标标志，`act` 为控制源等于 `act` 的布尔掩码。

按物体分别取未达标最大高度与已达标最小高度的中点，减去 0.04 m 得桌面高度。先检查 4 cm 逐步复算完全一致，再对 3、4、5、6 cm 和 0、0.5、1、2 秒的笛卡尔积统计。整轮指标包含保持接管后的动作。0 秒仍要求确认连续 10 步，确认步计入保持窗口，因此 0 秒与 0.5 秒的计数相同。`status` 单列未确认、首次中断、观察窗口不足及成功，计数为零的类型省略。
