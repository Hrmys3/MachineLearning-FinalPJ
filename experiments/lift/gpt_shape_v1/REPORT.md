# GPT-Direct 物体变化挑战

2026-12-13，基于 49709da 和工作区 GPT-Direct 入口。沿用方块 0 号对应的机器人状态、物体水平位置、初始朝向和底面离桌高度。两套各 100 个配对初态都已生成并核验，每套只实际交互评测 0 号一轮。操作者知道试验条件和以往方块表现。双相机与自身状态每 5 步反馈一次，每轮 20 次交互、20 Hz、100 步，全部动作均首次通过校验。两轮并行，使用同一会话分别给出动作。未使用 ACT、专家或真值保持，结束后才查看评测数据。

| 条件 | 尺寸 | 密度 kg/m³ | 质量 g | 滑动摩擦系数 | 外观 |
|---|---|---:|---:|---:|---|
| metal_cylinder | 直径 32 mm，高 36 mm | 2700 | 78.17 | 0.55 | 银灰高光 |
| rubber_sphere | 直径 50 mm | 1050 | 68.72 | 1.30 | 哑光蓝色 |

材质使用刚体近似，密度、摩擦和反光取模拟假设值。按实体几何计算惯量，没有橡胶形变模型。物体碰撞优先级为 1，指垫与桌面为 0。这样可使接触使用指定的物体摩擦，也会影响其他接触参数的混合。独立无相机检查确认了桌面接触和动作重放中的指垫接触均采用表列摩擦。形状、尺寸、外观、动力学和部分动作一起变化，单轮结果无法分离单个变量的因果作用。

| 物体 | 双指垫同时接触的步末 | 原生首次有效抬升 / 确认 | 底面离桌超过 2 cm 的有效起点 | 连续保持（原生 / 几何） | 末步离桌 |
|---|---|---|---|---|---:|
| 小圆柱 | 40–100 | 48 / 57 | 48 | 2.65 / 2.65 s | 98.83 mm |
| 大球体 | 38–100 | 46 / 55 | 47 | 2.75 / 2.70 s | 99.19 mm |

两套口径的任意、连续 10 步、末步、首次保持 2 秒均通过。原生判定要求物体中心高于桌面 40 mm。半径 25 mm 的球只需底部高于桌面 15 mm 即可满足，故本轮提前 1 步越过原生阈值。连续保持按达标步数除以 20 统计，计入确认的 10 步。接触仅在控制步末观测。两轮各耗时约 163 秒（含交互等待，并发时间重叠）。

## 复现

从仓库根目录运行。准备输入需已有三类评测的 cylinder 和 sphere 两份 HDF5 与同名 JSON。生成脚本只接受新目录，已有数据可直接进入交互。原始输出根目录为 `outputs/lift/gpt_shape_v1`。以下示例为新的交互轮次，见[动作约定](../gpt_direct_v1/PROMPT.md)。交互时自行提交每组动作，已有完整记录可直接使用下方重放步骤。

```bash
python experiments/lift/gpt_shape_v1/prepare.py
```

```bash
for kind in metal_cylinder rubber_sphere; do
  MUJOCO_GL=glfw python scripts/lift/eval/run_gpt_lift.py \
    --config "experiments/lift/gpt_shape_v1/$kind.yaml" \
    --output "outputs/lift/gpt_shape_v2/$kind"
done
```

复查 v1 已归档的动作与轨迹，使用 FFmpeg 生成带事后指标的双视角对比视频。视频目标须为新文件。

```bash
run=outputs/lift/gpt_shape_v1
for kind in metal_cylinder rubber_sphere; do
  ep="$run/$kind/episode_0000"
  MUJOCO_GL=glfw python experiments/lift/gpt_direct_v1/replay.py "$ep" --video "$ep/recheck.mp4"
done
python experiments/lift/gpt_shape_v1/compare.py \
  "$run/metal_cylinder/episode_0000/recheck.mp4" \
  "$run/rubber_sphere/episode_0000/recheck.mp4" "$run/recheck.mp4"
```
