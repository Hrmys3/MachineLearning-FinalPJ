# PH50 纯 ACT 的六档执行长度

朱雨桐使用相同的种子 42 权重 L2 和 100 个开发初态，固定动作预测长度 K=20、20 Hz、每轮 100 步，关闭保持与时间集成，比较每次执行 1、2、3、5、7、10 步的效果。对应论文第 4.3.4 节补图 2。

从代码根目录复算提交版的逐轮结果。

```bash
python experiments/lift/execution_horizon/analyze.py \
  ../04_实验结果与可视化/01_Lift/03_执行长度/补图2_六档执行长度逐回合.csv
```

历史抬升成功数依次为 96、97、98、97、98、99。首次达标的均值和中位数只统计成功回合。H=3 的 99 号初态由组内首次达标步总数和其余回合差额复核为第 100 步，计入任意成功，未达到连续 10 步。H 从 2 延长到 10 时，11、56、99 号转为成功，42 号转为失败。

## 可选的重新评测

按[种子对照](../seed_comparison/README.md)准备 L2 与配对方块初态，使用独立输出目录。下列命令复用同一个 YAML 生成器。

```bash
plan=outputs/lift/ph50_horizon_new
python experiments/lift/seed_comparison/make_configs.py --output "$plan"
for h in 1 2 3 5 7 10; do
  run=s42_act_h$h
  MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py \
    --config "$plan/$run.yaml" --output "$plan/$run" || break
done
python experiments/lift/execution_horizon/analyze.py "$plan"
```

评测入口每轮生成 `episode_XXXX/result.json`。统计脚本读取首次达标的 `first_success_step`，为每个执行长度检查初态 0–99 是否齐全。缺失回合时先核对运行状态和失败记录。
