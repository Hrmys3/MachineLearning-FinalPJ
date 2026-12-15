# 单物体跨类型零样本开发评测

每轮只放 1 个物体，分别评测方块、圆柱和球。使用同一个 50 条示范训练的模型，执行长度 H=2，保持解码器配置不变。以本轮重新评测的方块为对照。

## 控制变量与边界

- 共用random_dev100_v1原100组机器人完整状态、物体位置/yaw和逐轮种子；不按策略成败筛选。
- 每类型独立HDF5、XML与SHA清单，恢复XML后逐轮核验compiled几何类型、size、body mass、friction，防止恢复旧模型。
- 三类质量均约0.0657051kg、摩擦[1,0.005,0.0001]，保留原红色材质、机器人和相机。匹配竖直半尺寸约0.0200674m；圆柱半径约0.0202306m，球半径0.0200674m，方块半尺寸[0.0202716,0.0201897,0.0200674]m。
- 球和圆柱的惯性、接触、投影面积与纹理映射自然不同。匹配质量和摩擦不代表隔离了视觉与动力学影响，也不代表对所有大小/质量/材质泛化。
- 沿用旧环境中的cube角色名、body/joint/geom名称以兼容传感器、规则和诊断；真实物体形状由XML决定，并非同一方块换名称。单自由体拓扑不变，完整状态仍32维。
- 每类100轮，每轮100步、20Hz、ACT+保持、FP32、inference_mode开启、保存GIF和phase诊断。三类统一torch_threads=1，每类2worker/每worker10轮，三批并发最多6worker；这是新的共同数值/调度设置，耗时不与历史批次混作优化收益。

## 双评价协议

原生指标与保持规则仍使用物体中心z>桌面+0.04m，完全保留旧语义。尺寸匹配使三类初态都低于此条件，但该指标不能单独代表几何完全离桌。

新增嵌套geometric_metrics：物体最低点高于桌面0.02m；基于真实body旋转和几何支持高度计算，另报any、连续10步、final、首次40步保持、分类及抬升步数。此为新增协议，不重写旧指标；保持规则仍依原中心高度触发，不以新评价反过来改变策略。

设旋转矩阵R从物体坐标到world，世界z方向对应其第三行r，物体中心高度z，桌面高度h，最低点离桌距离为：

$$
c=z-s(R)-h.
$$

方块半尺寸a，圆柱半径rho/半高b，球半径rho的支持高度分别为：

$$
s_{\mathrm{box}}=\sum_i|r_i|a_i,\qquad
s_{\mathrm{cylinder}}=\rho\sqrt{\max(0,1-r_3^2)}+b|r_3|,\qquad
s_{\mathrm{sphere}}=\rho.
$$

必须同时看两个协议。球可能滚动/滑落，圆柱可能倾斜；中心越线与最低点离桌的关系不完全相同。初态已逐条验证compiled几何、质量/摩擦、原生未成功及正的底部间隙（无穿桌）。不把已完成2秒后的掉落从hold成功中撤销，final仍单列。

## 运行入口

在完成[50 条示范训练和开发评测](RUN.md#完整运行-lift)后，从仓库根目录执行。示例读取默认 100 个随机初态，三类共用同一来源。若改用了其他初态路径，同时修改 `--source` 和训练配置。已准备好的配对集可以复用，跳过第一条命令。

```bash
python scripts/lift/data/prepare_object_lift_states.py \
  --source data/lift/lift_act/random_dev100_v1.hdf5 \
  --output data/lift/object_dev100_v1

model=outputs/lift/ph50_h2_new/train
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_object_lift_validation.py \
  --config "$model/parameters.yaml" --checkpoint "$model/checkpoint.pt" \
  --sets data/lift/object_dev100_v1 --smoke --output outputs/lift/object_types_smoke_new

MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/eval/run_object_lift_validation.py \
  --config "$model/parameters.yaml" --checkpoint "$model/checkpoint.pt" \
  --sets data/lift/object_dev100_v1 --output outputs/lift/object_types_dev100_new
```

显式传入 `--checkpoint` 时读取自训权重并检查 50 条示范记录，统一使用 H=2、100 步、`act_hold`、连续确认 10 步和首次保持 2 秒。`--smoke` 只评测每类 0 号。三个批次并发，显存不足时可在新配置副本中降低 `eval.num_workers`。不同配置和模型要独立报告。生成器与评测均拒绝覆盖已有目录。

省略 `--checkpoint` 时进入历史复核模式，需要原 H=2 冻结配置以及 SHA256 为 `b990a45c2b664f6686e70af5e9ac80248f67b792fc05e589ae86f3f24b351fe8` 的原模型。

根目录有box/cylinder/sphere各自参数YAML、日志、子实验，以及protocol.json和结束后summary.json。子实验保留100轮result/CSV/diagnostics/GIF和5份总览，metrics.json包含原生与geometric两套汇总。异常保留日志和已完成结果，未完成轮次在分母内，不删失败/困难初态；计划300轮不能混成同一物体分布成功率。

完整评测结束后，用新目录保存两套指标的复核结果。

```bash
python scripts/lift/eval/analyze_object_lift_validation.py \
  --input outputs/lift/object_types_dev100_new \
  --output outputs/lift/object_types_dev100_new_analysis
```

若要分析未达到抬升条件的轮次，运行以下命令。输入需包含三类各 100 轮的完整记录、逐步动作和物理诊断，以及失败轮次的 GIF。每类仅运行一轮的 `--smoke` 输出不能用于此分析。

```bash
python experiments/lift/object_types_failure_analysis_v1/analyze.py \
  --input outputs/lift/object_types_dev100_new \
  --output outputs/lift/object_failures_new
```
