# Lift 接管前的双指垫接触

对应论文 §4.5.3、补表 6。张同学在 G3 的 50 条示范、种子 42 权重上比较开发初态 1。按[时间集成说明](../temporal_ensemble/README.md)准备环境与权重后，在仓库根目录执行。使用同一初态、同一权重、同一保持规则与 H=5，分别分析两个批量目录。

```bash
out=outputs/lift/te_contact_1
for mode in off on; do
  flag=--no-temporal-ensemble
  if [ "$mode" = on ]; then flag=--temporal-ensemble; fi
  MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py \
    --checkpoint outputs/lift/temporal_ensemble/50demos_seed42/checkpoint.pt \
    --initial-states random --episode-ids 1 --policy act_hold --execution-horizon 5 \
    --steps 100 --phase-diagnostics "$flag" --te-window 10 --te-m 0.01 --te-gripper average \
    --output "$out/$mode"
  python scripts/lift/eval/analyze_phase_diagnostics.py \
    --input "$out/$mode" --output "$out/analysis_$mode"
done
```

分析器复核完整预测块、实际指令、控制步末接触记录，保存图和 `summary.json`。以下三列读取 `episodes` 内的字段。步号从 1 开始，均只看接管前，未观测的事件记为 null。

| 事件 | 字段 | 关闭 | 开启 |
| --- | --- | ---: | ---: |
| 首次发出正夹爪指令 | first_ACT_positive_step | 39 | 39 |
| 首次左右指垫同时接触方块 | first_ACT_both_fingerpads_cube_step | 未观测 | 44 |
| 首次满足原生抬升判据 | first_ACT_native_success_step | 未观测 | 48 |

两次闭合指令时刻相同，仅开启组随后观测到双侧接触和抬升。原生首次达标与连续确认、末步成功、保持两秒分别计量。全程接触字段包含接管后的动作。20 Hz 步末采样无法判定子步瞬时接触、接触力或夹持稳定性。此处是选定案例，不能推算总体成功率。
