# 相同示范下的训练种子与保持规则对照

朱雨桐在另一台机器上复测 L2，比较保持开关，并用同一批 50 条示范、种子 43 另行训练。对应论文第 4.1.4、4.2.4 节的补表 2、3。整理版从归档明细或新评测结果按初态编号配对。配置生成入口复用 `configs/lift/default.yaml` 和项目的 `train.seed`，无需给训练脚本另打补丁。

## 直接复算

在代码根目录执行下列命令，无需训练或模型文件。

```bash
python experiments/lift/seed_comparison/analyze.py \
  ../04_实验结果与可视化/01_Lift/02_示范数量/训练种子对照/异机对照_逐初态.csv
```

归档记录来自朱雨桐的 900 轮评测。H=2 时，种子 42 的纯 ACT 和保持组各抬升 97 次，成功回合平均首次达标步为 43.89，末步达标分别为 10、96 次。纯 ACT 的种子 42 与 43 分别抬升 97、83 次，共同成功 80 次，仅前者成功 17 次，仅后者成功 3 次。`only_first` 和 `only_second` 列出对应初态。归档对照表没有种子 43 的末步标志，`final` 显示为空。两次训练计算环境也有差异，不能把 14 个百分点全部归因于种子。

## 可选的重新评测

先按[跨物体评测说明](../../../docs/lift/OBJECT_GENERALIZATION.md)准备 `data/lift/object_dev100_v1/box.hdf5`，按权重包说明放好 L2。使用新的输出目录。默认生成种子 42 的六档纯 ACT 和 H=2 保持组配置。下列命令只评测其中两组。

```bash
plan=outputs/lift/ph50_pairs_new
python experiments/lift/seed_comparison/make_configs.py --output "$plan"
for run in s42_act_h2 s42_act_hold_h2; do
  MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py \
    --config "$plan/$run.yaml" --output "$plan/$run" || break
done
python experiments/lift/seed_comparison/analyze.py "$plan"
```

## 可选的种子 43 训练

需要[训练缓存和统计量](../../../docs/lift/RUN.md#分步训练-lift)。在新的计划目录生成附加配置，自行训练一次后复用该次权重。下列命令中的 `--with-seed43` 属于配置生成器。现有 L2 只供种子 42 的评测使用。

```bash
plan=outputs/lift/ph50_retrain_new
python experiments/lift/seed_comparison/make_configs.py --output "$plan" --with-seed43
ACT_PRETRAINED=1 python scripts/lift/train/train_act_lift.py --config "$plan/s43_act_h2.yaml"
for run in s42_act_h2 s42_act_hold_h2 s43_act_h2; do
  MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py \
    --config "$plan/$run.yaml" --output "$plan/$run" || break
done
python experiments/lift/seed_comparison/analyze.py "$plan"
```

种子 43 的训练输出为计划目录内的 `train_s43/checkpoint.pt`。另生成的 `s43_act_hold_h2.yaml` 可用于拓展检查，不进入补表 2、3。重新训练所得结果须单独报告。
