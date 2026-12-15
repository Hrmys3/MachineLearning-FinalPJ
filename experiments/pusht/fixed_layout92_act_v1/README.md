# fixed92 单示范 ACT 实验

本实验在 RoboDojo 三维双 X5 场景中检验一个问题：策略能否从一条成功示范学会同一初态的完整任务？fixed92 是根据官方示范 episode 92 重建的初态。客户端通过实验资产副本的布局槽 0 加载它，并用 manifest 中的 SHA256 校验。官方开发布局 0 是另一组物体位姿。

首次克隆后要从官方示范完成训练与评测，请先走[固定划分主流程](../../../README.md#push-t)。本页记录独立的历史实验。普通 Git 检出不含原始专家示范、训练产物和离线预测等资源，不能仅凭本页的脚本复原历史结果。

## 混合控制代码阅读顺序

| 关注的问题 | 代码与运行条件 |
|---|---|
| 模型从何处加载 | [路径约定](fixed92_paths.py)、[训练](train.py)和[离线分析](analyze.py)确定资源和模型来源。每套权重都要匹配统计量、训练配置和取层记录。 |
| 观测如何进入控制器 | 从[策略服务](server.py)查看所选模式，再读[桌面位姿](table_pose.py)、[视觉重定向](visual_retarget.py)和[工具坐标](tip_xy.py)。[客户端](client.py)负责仿真与评分。 |
| 如何选择推动动作 | [模板训练](train_push_skills.py)准备接触数据。[推动策略](push_skill_policy.py)和[接触反馈](contact_feedback.py)使用所选模板与反馈模型。按模式核对训练集、模板报告与模型来源。 |
| 如何修正和回位 | [局部动作头](local_head.py)与[回位控制](home_recovery.py)由对应方案启用。记录具体启用项，分别报告纯 ACT 和混合控制。 |
| 如何复核开发组 | [启动脚本](run_development.sh)连接两个运行环境，[汇总程序](summarize_development.py)读取已有记录。普通开发组采用 600 步，延时诊断与[配对消融](../act_prior_ablation_v1/FROZEN_PLAN.md)单独统计。 |

[配对运行器](../act_prior_ablation_v1/run_pairs.py)和[并行运行器](../act_prior_ablation_v1/run_parallel.py)依赖冻结计划、源码、布局及原始输入的校验值。缺少原始记录时可阅读实现，不能据此重建历史绑定。

## 模型和示范从哪里来

- 网络来自 RoboDojo 配套 XPolicyLab 的 `policy/ACT`。输入为头部、右腕、左腕三路 RGB 和 14 维机器人状态，动作块含 50 个双臂关节与夹爪目标。项目内独立训练权重，部署须搭配同轮的 `dataset_stats.pkl`。
- 成功示范位于 `data/pusht/fixed_layout92_expert_v1/episode_0000000.hdf5`。脚本专家使用仿真物体位姿完成 373 个 25 Hz 动作；对应的动作前观测与实际命令用于训练。manifest 记录第 258 步开始持续达标，第 373 步原生成功，最终覆盖 83.54%。同目录的编号 0 是本地示范编号，与官方训练划分分开。专家驱动见 [driver.py](../fixed_layout92_expert_v1/driver.py)。
- [train.py](train.py) 在这条轨迹上训练 2,000 次更新。绝对目标基线为 `outputs/pusht/train/fixed92_fit_v1/policy_last.ckpt`，残差模型为 `fixed92_residual_v1/policy_last.ckpt`（相同父目录）。后者用块起点实测关节状态编码并还原目标。同一条轨迹上的离线误差衡量拟合；是否完成任务须从相同初态重新闭环。

## 选择源码与复现实验

所有命令在仓库根目录执行。先按[环境说明](../../../env/pusht/README.md)分别准备训练、策略与仿真依赖。用 `nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv` 查看当前设备，`GPU_INDEX` 与 `PUSHT_GPU_UUID` 使用同一张空闲卡的物理编号和完整 UUID。

[路径约定](fixed92_paths.py)默认使用 `third_party/pusht/RoboDojo` 及其中的 `XPolicyLab`。有独立检出时，把 `ROBODOJO_ROOT` 设为配套 RoboDojo 根目录，包含 `Assets/` 与 `XPolicyLab/`。直接运行 Python 入口时，也可以用 `PUSHT_ROBODOJO_ROOT` 优先指定该目录。批量开发脚本用 `ROBODOJO_ROOT` 统一两端。若同时设置两个变量，请让它们指向同一检出。项目的数据和输出路径始终从本仓库定位。

### 可选的专家重建

在 Isaac 环境中准备好官方 episode 92、布局模板 `Assets/Eval_Layout/RoboDojo/arx_x5/0/push_T_8.json` 和 X5 资产后，可以独立录制专家。下例使用新目录，将布局、临时资产链接、轨迹和运行代码副本保存在实验输出中。

```bash
p=experiments/pusht/fixed_layout92_expert_v1
export PUSHT_FIXED92_EXPERT_RUN=outputs/pusht/checks/fixed92_expert_new
env -u CUDA_VISIBLE_DEVICES python "$p/reconstruct.py" \
  --device-id "${GPU_INDEX:?}" --gpu-uuid "${PUSHT_GPU_UUID:?}" \
  --output "$PUSHT_FIXED92_EXPERT_RUN"
python -m json.tool "$PUSHT_FIXED92_EXPERT_RUN/replay/result.json"
```

仅当专家满足原生成功、连续覆盖成功和最终覆盖率至少 80% 时才可打包。下例把新录制结果保存在单独目录。若迁移已有专家运行，需让 `upstream/` 中的链接在目标机器上有效，并保留对应的布局文件。

```bash
python experiments/pusht/fixed_layout92_expert_v1/package_demo.py \
  "${PUSHT_FIXED92_EXPERT_RUN:?}" --output data/pusht/fixed92_expert_new
```

重新录制的轨迹可能具有不同长度或哈希。历史训练入口只接受原来的 373 帧示范，SHA256 为 `ffa4a476d3b5996c555ff511a7ac9aa362b0639f2a23a936c87a666c5b9a158c`。不要覆盖原始示范或将新轨迹当作该历史输入。以下步骤需要原始示范与配套 `manifest.json`。回到历史实验时，将 `PUSHT_FIXED92_EXPERT_RUN` 指向对应的专家运行目录，或取消该变量使用默认的 `outputs/pusht/checks/push92_expert_aujnbr8m`。

### 使用历史示范训练与分析

fixed92 的两个 ACT 默认使用第 7 层输出（`--decoder-output-layer -1`）。首层对照用 `--decoder-output-layer 0` 重新训练，并选择新输出目录。训练会在 `parameters.yaml` 写入实际取层 `decoder_output_layer` 和 Decoder 源码信息 `decoder_source`。离线分析、纠错特征缓存和服务都从训练目录读取，显式传值时还会核对是否相符。双模型融合要求两份训练记录与单模型离线报告取层一致，服务会在 `protocol.json` 记录实际配置。

旧 fixed92 权重可能没有取层记录或配套源码差异。先核对当时的训练源码或记录，确认后在 `analyze.py`、`build_correction_cache.py` 和 `server.py` 上显式传入对应值，例如已确认末层时加 `--decoder-output-layer -1`。这时脚本会警告取层由使用者声明，保留历史产物原样。仅凭权重形状无法判断取层。无法核实时请勿推断旧模型的配置。

准备好原始示范后，在训练环境中先检查样本，再训练 absolute 模型。分析入口读取该轮保存的中间权重和末次权重，生成服务端使用的离线报告。以下目录和报告文件应尚不存在。已有配套产物时可直接进入闭环步骤。

```bash
p=experiments/pusht/fixed_layout92_act_v1
model=outputs/pusht/train/fixed92_fit_v1
python "$p/train.py"
python "$p/train.py" --decoder-output-layer -1 --gpu-uuid "${PUSHT_GPU_UUID:?}" --output "$model"
python "$p/analyze.py" "${PUSHT_GPU_UUID:?}" --checkpoint-dir "$model" \
  --report outputs/pusht/fixed92_recipe/offline.json
```

训练 residual 时给 `train.py` 加 `--action-representation residual`，改用新的模型目录和离线报告文件。评测时服务端传匹配的 `--offline-report`，两端传相同的 `--checkpoint-dir`。历史融合用的报告绑定了当时两份模型和统计量的哈希，新训练的权重即使示范相同也不能沿用该报告。

## 运行单布局闭环

单布局客户端核对专家目录下 `upstream/Assets/Eval_Layout/RoboDojo/arx_x5/0/push_T_0.json` 与示范清单，直接使用仓库的[评测客户端](../../../scripts/pusht/checks/check_act_eval_link.py)。服务端需要配套的模型配置、权重、统计量与离线报告。每轮使用新输出目录。

终端 A 使用策略服务环境。下面选择已有 absolute 权重，每步重新推理，仅约束左臂 link8 指尖的 XY 目标速度：

```bash
python experiments/pusht/fixed_layout92_act_v1/server.py \
  --checkpoint-dir outputs/pusht/train/fixed92_fit_v1 \
  --execution-horizon 1 --evaluation --max-actions 600 \
  --left-tip-xy-speed 0.05 --gpu-uuid "$PUSHT_GPU_UUID" \
  --output outputs/pusht/checks/fixed92_tip_new/server
```

终端 B 使用 Isaac 环境，待服务端写出 `server/port.json` 后启动。示例在同一张实验启动时空闲的卡上运行两端，客户端验证同卡策略进程归属。两端设置相同的 `PUSHT_GPU_UUID`；`PUBLIC_IP` 设为 Windows 客户端可达的服务地址。

```bash
env -u CUDA_VISIBLE_DEVICES bash scripts/pusht/tools/with_webrtc.sh "$PUBLIC_IP" \
  python experiments/pusht/fixed_layout92_act_v1/client.py \
  outputs/pusht/checks/fixed92_tip_new "$PUSHT_GPU_UUID" \
  --execution-horizon 1 --share-policy-gpu
```

客户端结束后，在终端 A 按 Ctrl+C 让策略服务写出最终结果。无约束对照去掉服务端的 `--left-tip-xy-speed`，两端同时更换输出路径。退出后核对双端 `result.json`、`server/protocol.json`、实际前向次数、`client/step_events.jsonl` 和 `client/head.mp4`。Windows WebRTC 客户端需要可达的 TCP 49100 和 UDP 47998；普通 SSH 登录本身不转发 UDP 媒体。

## 如何解释对照

以下为相同重建初态、25 Hz、每步重预测的单回合。中心距指 T 与目标垫中心的最终平面距离；原生成功另按环境终止标志判定。

| 策略 | 最终中心距 | 最终覆盖率 | 原生结果 |
| --- | ---: | ---: | --- |
| absolute | 96.69 mm | 0% | 超时 |
| residual | 133.49 mm | 0% | 超时 |
| 75% absolute + 25% residual | 62.43 mm | 0% | 超时 |
| 同一融合，叠加三帧重叠预测 | 52.81 mm | 4.44% | 超时 |
| absolute，双臂关节速度和加速度同时限幅 | 45.35 mm | 23.72% | 超时 |

以上数据来自 `outputs/pusht/checks/` 下的 `fixed92_absolute_replan1_v1`、`fixed92_residual_replan1_v1`、`fixed92_fusion075_replan1_v1`、`fixed92_fusion075_overlap3_v1`、`fixed92_absolute_limits_v1/both`。纠错头另用 `--correction-scale` 缩放冻结 absolute 模型的学习修正，与双模型融合系数含义不同。

[tip_xy.py](tip_xy.py) 用关节正运动学计算左夹爪 link8 最前端面中心，计入腕部旋转和夹爪开合。0.05 m/s 对应相邻命令间最多 2 mm。该约束针对命令端点；判断推动是否更轻，要另算实测尖端 XY 速度、腕部角速度以及 T 块峰速，并检查完整回合的覆盖率。应用记录与任务结果以各次运行的源码快照和双端产物为准。

## 固定布局局部动作头

训练以下局部动作头还需历史备份 `outputs/pusht/checks/fixed92_fusion_offline_v1/{report.json,predictions.npz}`。上面的 `analyze.py` 只生成单模型报告。双模型融合服务需要上述融合报告，使用局部动作头时还要提供与 `head.npz` 同目录的 `report.json`。

三个候选复用冻结的两个 ACT 和现有离线预测。CPU 拟合高斯径向基函数的线性读出，以示范中每隔两帧的观察特征为中心。输入含关节状态、75/25 ACT 的预测与头部、左腕图像中的红色空间分布，输出为用于三帧重叠的三个位置。额外阶段特征使用自重置起的步数，依赖示范时序。训练输入只含本地固定布局成功示范；检查所需原始固定布局数据、推理缓存和仓库相对路径后，从根目录运行：

```bash
p=experiments/pusht/fixed_layout92_act_v1
out=outputs/pusht/train
OPENBLAS_NUM_THREADS=1 python "$p/train_local_head.py" --output "$out/fixed92_local_obs_v1"
OPENBLAS_NUM_THREADS=1 python "$p/train_local_head.py" --phase-scale 5 --state-anchor 0 --output "$out/fixed92_local_phase_v1"
OPENBLAS_NUM_THREADS=1 python "$p/train_retarget.py" --base "$out/fixed92_local_phase_v1" --output "$out/fixed92_local_visual_v1"
```

第三条命令继承第二轮的模型。它利用专家记录的物体运动自动识别推动区间，从专家目标附近的平面扰动及 X5 运动学拟合接触修正；同时读取官方 episode 92 的相机标定。闭环时只在两次换侧窗口内用头部和左腕 RGB、腕部位姿估计 T 的平面偏差；目标垫和相机标定均按固定布局处理。该方案依赖红色 T 的外观、已知轮廓及固定桌面高度。

评测使用上文相同的终端 A/B 入口。终端 A 将尖端限速开关替换为以下选项；终端 B 继续绑定原 absolute 权重目录。各候选使用新的独立运行目录。

```bash
--fuse-residual-dir outputs/pusht/train/fixed92_residual_v1 \
--absolute-weight 0.75 --overlap-targets \
--local-head outputs/pusht/train/fixed92_local_visual_v1/head.npz
```

heads 的 report.json 绑定源权重、训练示范和各自的 head.npz。各次训练均使用尚不存在的输出目录。原始观测和拟合目标在同一条示范上，离线误差只用于检查拟合。记录每轮原生成功、连续覆盖、峰值与最终覆盖并核对仿真端实际收到的目标。

### 用已完成的开发轨迹学习最后一推

下面三种局部动作头继承同一个视觉换侧模型，保留两个冻结 ACT、25 Hz、三帧融合及原生结束条件。前两种使用相同的历史回合估计接触期间推头 Y 位移到 T 块 XY 位移的斜率。depth 拟合推进深度；coupled 另外调整横向接触线，其横向修正使用局部几何近似。visual-depth 沿实测平移方向搜索使两轮廓覆盖最大的深度标签，再用四个指定时刻的相机测量拟合带正则化的深度预测。其标签假设偏航保持当时的最终值。修正随阶段平滑加入，桌面上两个方向各最多修正 6 mm。

从仓库根目录运行，使用含 NumPy、SciPy、OpenCV 和 Shapely 的环境。训练使用已有 RGB、轨迹和冻结模型的缓存。推理时的物体估计沿用策略服务 OpenCV 版本。最后一条命令需要先按已有闭环入口评测 depth 并保留完整观测和动作。

```bash
p=experiments/pusht/fixed_layout92_act_v1
r=outputs/pusht/checks/fixed92_readout_budget_v1
m=outputs/pusht/train
for mode in depth coupled; do
  PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python "$p/train_terminal.py" \
    --base "$m/fixed92_local_visual_v1" --runs "$r/visual" "$r/visual_repeat" \
    --mode "$mode" --output "$m/fixed92_terminal_${mode}_v1"
done
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python "$p/train_terminal.py" \
  --base "$m/fixed92_local_visual_v1" --runs "$r/visual" "$r/visual_repeat" "$r/terminal_depth" \
  --mode visual-depth --output "$m/fixed92_terminal_visual_v1"
```

闭环入口沿用上节的参数，将 `--local-head` 指向新目录的 `head.npz`，每次使用空闲 GPU 和新的回合目录。训练使用固定布局的开发结果，不能用于声称独立布局上的测试性能。

### 官方开发布局的接触泛化实验

对照沿用固定示范上训练的 visual 头、absolute/residual ACT 权重、75/25 融合和三帧同时间预测加权。候选用训练示范拟合物体坐标系下的接触效果。在线从三路 RGB 估计 T 与垫的姿态，选择推面和手臂，再用阻尼逆运动学生成命令。ACT 在活动臂上提供受限的关节先验。候选的任务规划和主要位移由几何控制器决定，报告中应将其标为混合策略。官方初态文件仅由评分客户端读取。

训练接触模板须具备固定专家的 `replay/step_events.jsonl`、visual 头及报告和官方训练示范。已有完整模型、对应离线报告、模板和模板报告时可以只运行最后的开发命令。官方布局评测直接读取 `ROBODOJO_ROOT` 中的布局，无需固定专家目录。将 `POLICY_PYTHON` 与 `SIM_PYTHON` 指向策略与仿真环境的解释器，`PUSHT_STREAM_HOST` 指向 Windows 客户端可访问的服务器地址。不同实验始终使用新的输出目录名。

```bash
p=experiments/pusht/fixed_layout92_act_v1
root=outputs/pusht/checks/multilayout_v1
export ROBODOJO_ROOT="${ROBODOJO_ROOT:-third_party/pusht/RoboDojo}"
DEMO_DIR=data/pusht/robodojo_demos/1127bda94f17/data/RoboDojo/push_T/arx_x5/data
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for mode in cache paired diverse feedback; do
    "$POLICY_PYTHON" "$p/train_push_skills.py" --mode "$mode" --data "$DEMO_DIR" \
        --cache "$root/train_contacts" --output "outputs/pusht/train/multilayout_${mode}_v1"
done
bash "$p/run_development.sh" 4 outputs/pusht/train/multilayout_feedback_v1/head.npz \
    "$PUSHT_GPU_UUID" "$root/feedback_4_repeat"
```

cache 只抽取和缓存 train50 训练轨迹的接触窗口。paired 使用固定专家轨迹，diverse 合并 train50 的经验接触模板，feedback 在闭爪窗口上拟合推头位移、偏心力臂和物体平面运动的映射。窗口允许重叠。开发组每回合独立重置，25 Hz，每步推理，最多 600 个动作。逐动作记录、视频和评分在各轮的 client 子目录，verified.json 校验初态文件、策略绑定和实际命令。

`run_development.sh` 可在命令末尾加 `--decoder-output-layer -1` 或 `--decoder-output-layer 0`，仅传给策略服务。间接调用该脚本的批处理可设置 `PUSHT_FIXED92_DECODER_OUTPUT_LAYER`，命令行优先。使用旧融合权重时须先确认两个模型的训练取层，再作统一声明。

可选部署对照在上述评测命令末尾加 `--compact-transit`。它用同一接触模板权重将换推面时的指尖过渡高度从 0.835 m 改为 0.809 m，并缩短远离桌面的进出时间。推物阶段沿用原步长。结果须另开目录，单独报告。运行结束后 `client/head.mp4` 为头部视角视频。连续覆盖指标中的 `first_sustained` 记录合格窗口的第一步，确认时刻为该值加 9。

延时诊断在运行 `run_development.sh` 时设置 `PUSHT_EVAL_STEPS=1000` 或 `1500`，默认上限为 600。客户端在本轮官方开发布局重置后将仿真超时同步设为所选上限，保留原生提前终止与连续 10 步覆盖判定。延时回合使用独立目录，按同一条轨迹对照第 600、750、900、1000 步；提前终止后没有新的动作或观测。

当前 diverse 混合策略的数据来源、动作生成过程和两种步数预算的成绩见[训练与推理流程](../../../docs/pusht/DIVERSE_TRAINING_AND_INFERENCE.md)。

ACT 先验消融可给 `run_development.sh` 传入 `--act-prior-scale 0.15`（发布版本）或 `--act-prior-scale 0`。两组均执行两份 ACT。另行测试的 `--retract-yaw-gate` 只改变 diverse 模式下近中心提早撤回的条件。实验分组与判读见[冻结表](../act_prior_ablation_v1/FROZEN_PLAN.md)。多个开发客户端并行时，由调度器为每块卡设置 `PUSHT_STREAM_SLOT`，默认流沿用 TCP 49100、UDP 47998。编号 2 及以上的信令端口为 49100 加编号，首选媒体端口为 48024 加 24 倍的（编号减 2）；各流的实际分配见[并行排期](../act_prior_ablation_v1/PARALLEL_SCHEDULE.md)及每轮元数据。

布局 39 的开发对照可在 diverse 的运行命令末尾加 `--recover-home`。该选项仅在回位期间启用右腕复查。每四个动作检测一次，连续三次可信且估计覆盖不足 78%，同时原三视角规划器也会选择再次推动，才退出回位。两组均使用先验 0.15 和原撤回门槛。启动检查、配对顺序和判断条件见[布局 39 的冻结方案](../home_recovery_v1/PROBE.md)。

快照方法验收使用[独立入口](../home_recovery_v1/run_snapshot.sh)，同卡依次运行布局 39 的未中断参考、两次恢复。比较边界、字段和事前容差见[验收方案](../home_recovery_v1/SNAPSHOT.md)。各运行只执行 127 个动作，计入方法验收，独立于闭环成功率。

布局 5 的[首推试验](../first_push_v1/PLAN.md)使用[独立调度入口](../first_push_v1/run.py)，传入空闲卡 UUID，沿用上面的两个解释器、官方资产与串流环境变量。入口固定先全关、后仅推进开。仅此诊断同时绑定 `--first-push-probe` 与 `PUSHT_EVAL_STEPS=200`，首段完成撤手即停。主终点用完成撤手时的真值位姿误差，详细结果另存，不加入发布版成功率。

### 历史诊断输入与评分复核

[诊断输入清单](../../../configs/pusht/diverse_diagnostic_inputs.json)保留八项文件和八个开发布局／备用布局的 SHA256。其 `artifacts` 逐项复制自实验机 `outputs/pusht/checks/diverse_final20_1500_v1/parameters.yaml` 的同名字段；布局 0、3、5、6、9、35、36、39 的值分别来自发布结果包 `results/layout_<编号>/verified.json` 的 `layout_sha256`，布局 5 另与消融 R05 的原核验记录交叉检查。

- 从[发布附件](https://github.com/Hrmys3/MachineLearning-FinalPJ/releases/tag/pusht-diverse-1500-v1)取得 `pusht-replay.tar.gz`（两份模型、统计量、训练参数、模板，按包内仓库路径解压）及 `pusht-results-20.tar.gz`（发布轨迹核验）。第八项评分协议来自同标签的 `configs/pusht/eval_protocol_v1.yaml`。
- 官方布局文件来自数据集 `RoboDojo-Benchmark/RoboDojo` 的 revision `1127bda94f172d757386945af3eb3a6754d1a4e6`，路径为 `Assets/Eval_Layout/RoboDojo/arx_x5/0/push_T_<编号>.json`。本机同一相对路径位于 `data/pusht/robodojo_assets/1127bda94f17/` 下。将其提供给 `ROBODOJO_ROOT/Assets`，以清单哈希核验。
- 逐步反事实重放和事前入场证据仍依赖实验机备份。整轮消融使用 `outputs/pusht/checks/act_prior_ablation_v1/replay/summary.json` 及其中五条来源轨迹的 `verified.json`（重放入口 `scripts/pusht/checks/replay_act_prior_commands.py`）。布局 39 的探测、自然重置分别依赖 `outputs/pusht/checks/home_recovery_agreement_v1/summary.json`、`outputs/pusht/eval/snapshot39_fidelity_v2/fidelity.json`。发布包中的精简逐步 CSV 无法代替原始双端记录。
- 首推历史源码快照漏收 `run_pairs.py`、`run_parallel.py`。同期消融归档 `outputs/pusht/eval/act_prior_ablation_v1/parallel/` 留有两份助手及 `binding.json` 供追溯；首推当次没有独立记录它们的哈希。当前首推入口会将两份助手和输入清单随其他源码一同复制并校验。原快照维持原样。
- 复核消融时运行 `python experiments/pusht/act_prior_ablation_v1/score_pairs.py outputs/pusht/eval/act_prior_ablation_v1 <新的输出目录>`。新表保留每侧的轮号、状态和已知指标。两侧都有终态但缺完整观测记为 `ended_missing`，仍在等待一侧终态记为 `pending`。空的首次成功步结合该侧状态与是否达标字段解读。
