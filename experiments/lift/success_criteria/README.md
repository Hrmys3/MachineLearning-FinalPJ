# 20 个验证初态的三种抬升判据

黄格检查了 Lift 物理、相机和原有 20 个回合的成功判据。这里提供整理后的离线复算入口，对应论文第 2.6.2 节补表 1。沿用 20 条示范训练的 L1，纯 ACT、H=5、20 Hz、100 步，采用 PH 示范验证初态。物理及相机入口见[基础检查](../../../docs/lift/RUN.md#基础检查)。

在代码根目录执行。假设提交的可视化目录与代码目录同级。

```bash
python experiments/lift/success_criteria/analyze.py \
  ../04_实验结果与可视化/04_实验指标与配置/Lift/17_逐步达标标志.csv
```

脚本只选 V20 组。`any_step`、`continuous_10`、`last_step` 分别为至少一次、至少连续 10 步与第 100 步达到原生高度条件。历史计数依次为 19、19、3，分母均为 20。第 100 步达标不等同于持有 2 秒。

按[运行指南](../../../docs/lift/RUN.md)准备模型与仿真环境后，可自行评测并传入含 `episode_*/steps.csv` 的目录。新结果与原记录分开报告。

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py \
  --checkpoint outputs/lift/act_lift20_candidate/checkpoint.pt \
  --initial-states valid --policy act --steps 100 --execution-horizon 5 \
  --output outputs/lift/criteria_new
python experiments/lift/success_criteria/analyze.py outputs/lift/criteria_new
```
