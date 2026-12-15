# Lift 时间集成

对应论文 §3.5.3、§4.3.5 和补表 4。张同学参考 Zhao 等人的 ACT（RSS 2023）实现时间集成，本目录配合仓库当前评测接口复核。默认关闭，启用时仍每 H=5 步预测 K=20 步，按绝对控制步对齐已反标准化并裁剪的七维指令。最新块年龄为 0，每旧一块年龄加 1，权重为 `exp(-m × 年龄)` 再归一化。W=10 时同一步最多有 4 个候选。每轮重新初始化，规则接管后不再融合。

## 权重与训练

从仓库根目录运行，先按[运行说明](../../../docs/lift/RUN.md#分步准备-lift)准备 Lift 数据和环境。将 `02_模型权重/outputs` 合并到仓库的 `outputs`，保留目录结构。三份权重在 `outputs/lift/temporal_ensemble/<子目录>/checkpoint.pt`。各组均独立训练 2000 次更新，直接使用各自权重中的归一化统计量。时间集成只影响推理，无额外权重。

| 编号 | 子目录 | 策略 | 初态 |
| --- | --- | --- | --- |
| G2 | 20demos_seed42 | act、act_hold | random、heldout |
| G3 | 50demos_seed42 | act、act_hold | random、heldout |
| G4 | 50demos_seed43 | act_hold | random |

复核原结果时使用表内权重。可选重训沿用首层输出、原数据划分和 ImageNet 初始化。训练需要 50 条训练示范和 20 条验证示范的缓存。每条命令使用独立的新输出目录，G4 用复制的配置调整训练种子，数据划分种子保持 42。

```bash
ACT_PRETRAINED=1 python scripts/lift/train/train_act_lift.py --budget 20 --output outputs/lift/retrain_20_s42
ACT_PRETRAINED=1 python scripts/lift/train/train_act_lift.py --budget 50 --output outputs/lift/retrain_50_s42
python - <<'PY'
from pathlib import Path
import yaml

config = yaml.safe_load(Path("configs/lift/default.yaml").read_text())
config["train"]["seed"] = 43
with Path("outputs/lift/retrain_s43.yaml").open("x") as stream:
    yaml.safe_dump(config, stream, sort_keys=False)
PY
ACT_PRETRAINED=1 python scripts/lift/train/train_act_lift.py --budget 50 --config outputs/lift/retrain_s43.yaml --output outputs/lift/retrain_50_s43
```

## 开关对照

下面用 G3 纯 ACT 在固定开发集演示。按表更改前三个变量即可复核其他组，输出目录须为新目录。保留集仅用于参数冻结后的测试，来自 `splits.json` 的 heldout 20 个示范初态，需官方 HDF5 与编号映射。程序检查训练、统计量及划分，直接恢复示范首帧，两路实时图像均垂直翻转。valid 仍单独校验缓存。

```bash
model=50demos_seed42
policy=act
split=random
out=outputs/lift/te_eval/${model}_${policy}_${split}
for mode in off on; do
  flag=--no-temporal-ensemble
  if [ "$mode" = on ]; then flag=--temporal-ensemble; fi
  MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py \
    --checkpoint "outputs/lift/temporal_ensemble/$model/checkpoint.pt" \
    --initial-states "$split" --policy "$policy" --steps 100 --execution-horizon 5 \
    "$flag" --te-window 10 --te-m 0.01 --te-gripper average --output "$out/$mode"
done
python experiments/lift/temporal_ensemble/analyze.py --off "$out/off" --on "$out/on"
```

`--te-gripper latest` 仅在消融时使用，夹爪取最新块。`steps.csv` 的 `act_te` 表示融合动作，`te_contributors` 记录覆盖块数，规则接管后为 0。批量目录保留配置、指标与逐轮记录。分析脚本核对权重、划分、初态与协议，输出任一步达标数 `success_any` 和单侧成功编号。相邻七维指令差取 L2 范数，先按回合平均再跨回合平均。`mean_delta_all` 含规则动作，`mean_delta_act` 仅统计两端均为 ACT 控制的相邻步。历史带规则组的平滑度统计范围无法确认，仅以纯 ACT 评价模型输出。开发集 G2 抬升 95→92，G3 为 93→100，平滑度提升并不保证抓取率提高。

[双指垫接触诊断与补表 6](../contact_diagnostics/README.md)
