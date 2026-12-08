# 个人贡献：ACT 推理端时间集成（temporal ensembling）+ 严格评测

- 作者：小组成员（个人分工报告见本目录 `REPORT.md` / `REPORT.docx`）
- 完成日期：2026-12-06
- 基线：`49709da`（`lift-object-dev100-v1` 之后的 `main`）
- 本目录**只新增文件**，不改动仓库里任何他人代码；代码以补丁形式提供，由组长决定是否应用。

## 1. 这个目录里有什么

| 文件 | 内容 |
| --- | --- |
| `REPORT.docx` / `REPORT.md` | 个人报告（10 表 6 图，约 1.15 万字） |
| `TECHDOC.md` | 实验技术文档：实现、实验矩阵、结论、机制、复现命令、限制 |
| `summary.json` | 21 组实验的汇总记录（含 budget / seed / split 字段），可追溯 |
| `contact_diagnostics.csv` | 9 个关键初态的指垫接触诊断（无 TE vs 有 TE） |
| `code.patch` | 相对 `49709da` 的代码补丁，只新增 1 个文件、改 6 个文件 |
| `figures/` | 报告用图 6 张 |

## 2. 做了什么（一句话版）

组内此前把 `temporal_aggregation: false` 留在配置里但**从未实现**，`heldout` 的 20 条示范初态也**从未被评测**。我补齐了这两处：实现时间集成（含窗口/衰减/夹爪三种可调项）、把 `heldout` 接进评测脚本，然后在 3 份本机重训权重、2 个初态集上做了 21 组对照，并补了接触层面的机制诊断。

## 3. 主要结果

**开发集 100 固定随机初态（与组内同源，种子 20261103），H=5**

| 预算 | 方案 | 任意 | 最后 | 2秒保持 | 抖动 |
| --- | --- | ---: | ---: | ---: | ---: |
| 20 条 | 纯 ACT | 95% | 7% | 16% | 0.1404 |
| 20 条 | 纯 ACT＋TE | 92% | 0% | 3% | 0.1073 |
| 20 条 | 保持规则 | 95% | 94% | 93% | 0.0887 |
| 20 条 | 保持规则＋TE | 92% | 90% | 90% | 0.0758 |
| 50 条 (seed42) | 保持规则 | 93% | 91% | 91% | 0.0770 |
| 50 条 (seed42) | 保持规则＋TE | 100% | **100%** | **100%** | **0.0654** |
| 50 条 (seed43) | 保持规则 | 93% | 92% | 92% | 0.0895 |
| 50 条 (seed43) | 保持规则＋TE | 97% | **97%** | **97%** | **0.0685** |

- 平滑效果在 3 份权重上都成立：抖动降 14.5%–30.6%，最大跳变降 22%–51%，夹爪翻转减 16%–29%。
- **纯 ACT 上时间集成有害**：两个预算都把最后成功率清零（7%→0%、4%→0%，合计 11 例单向转败、无一反向）。
- **叠加保持规则后结论随策略质量反转**：20 条 94%→90%；50 条 91%→100%（9:0，McNemar p=0.0039），换 seed 复现 92%→97%（5:0）。两种子合计 14:0。
- 机制：被救回的 9 个初态里，**7 个在不加时间集成时双指垫同时接触步数为 0**（夹爪闭合但方块从未进到两指之间，峰值停在桌面 0.830 m），加上后全部在第 37–43 步建立双垫接触、抬到 0.95–0.97 m。属于组内失败分析里「闭合并向上但未建立双指垫夹持」那一类。

## 4. 怎么用（不覆盖任何现有文件）

```bash
# 从最新 main 开一个分支，应用补丁
git checkout -b te-lift main
git apply naiwa的时间集成/code.patch
python -m pytest tests/lift -q      # 实测：33 项全过

# 训练 + 评测（完整命令见 TECHDOC.md）
ACT_PRETRAINED=1 python scripts/lift/train/train_act_lift.py --budget 50 \
  --output outputs/lift/act_lift50_te_v1
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_act_validation.py \
  --output outputs/lift/te50_dev100_hold_te \
  --checkpoint outputs/lift/act_lift50_te_v1/checkpoint.pt \
  --policy act_hold --initial-states random --temporal-ensemble
```

补丁内容：新增 `src/mlpj/lift/eval/temporal_ensemble.py`、`tests/lift/test_temporal_ensemble.py`、
`configs/lift/seed43.yaml`；在 `eval_act_one.py` 的动作循环、`lift_protocol.py` 的参数、
`config.py` / `default.yaml` 的默认值处做接入。**不改变任何现有默认行为**（`temporal_ensemble` 默认 `false`）。

## 5. 边界（对比时务必注意）

1. 本目录所有实验用 **H=5**；组内发布的三物体评测是 **50 条 / H=2**。两者数字不可直接相减。
2. 3 份权重都是**本机重训**（20 条 L1 0.4825、50 条 seed42 0.4397、50 条 seed43 0.4436），不是组内发布的 checkpoint，比较只在同一权重内部成立。
3. `heldout` 只有 20 条，单项 5 个百分点对应 1 轮，只能看方向；50 条权重上的 100% 不代表方法已「100% 可靠」。
4. 时间集成参数（W=10、m=0.01）在 20 条权重上选定，50 条与 seed43 沿用同参数、未单独调参。
5. phase 诊断只在 20 Hz 控制步边界采样接触，没有子步接触与接触力，「双垫接触为 0」不等于物理上从未擦到。

## 6. 原始出处

本机仓库 `~/mlpj` 的四个提交（未 push 到本仓库，内容已包含在本目录）：

- `9c93ca1` 实现时间集成 + heldout 接入
- `71e894a` 实验文档与记录
- `a0d78ee` 合并组内 `main`（零冲突，33 项测试通过）
- `4c875ea` 跨训练预算复验、`0a4ea2e` 第二个种子 + 接触诊断

逐轮 CSV / GIF / 权重在 `outputs/lift/`（按仓库约定不入库）。
