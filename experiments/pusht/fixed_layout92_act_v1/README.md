# fixed92 单示范 ACT 实验

本实验在 RoboDojo 三维双 X5 场景中检验一个问题：策略能否从一条成功示范学会同一初态的完整任务？fixed92 是根据官方示范 episode 92 重建的初态。客户端通过实验资产副本的布局槽 0 加载它，并用 manifest 中的 SHA256 校验。官方开发布局 0 是另一组物体位姿。

## 模型和示范从哪里来

- 网络来自 RoboDojo 配套 XPolicyLab 的 `policy/ACT`。输入为头部、右腕、左腕三路 RGB 和 14 维机器人状态，动作块含 50 个双臂关节与夹爪目标。项目内独立训练权重，部署须搭配同轮的 `dataset_stats.pkl`。
- 成功示范位于 `data/pusht/fixed_layout92_expert_v1/episode_0000000.hdf5`。脚本专家使用仿真物体位姿完成 373 个 25 Hz 动作；对应的动作前观测与实际命令用于训练。manifest 记录第 258 步开始持续达标，第 373 步原生成功，最终覆盖 83.54%。同目录的编号 0 是本地示范编号，与官方训练划分分开。专家驱动见 [driver.py](../fixed_layout92_expert_v1/driver.py)。
- [train.py](train.py) 在这条轨迹上训练 2,000 次更新。绝对目标基线为 `outputs/pusht/train/fixed92_fit_v1/policy_last.ckpt`，残差模型为 `fixed92_residual_v1/policy_last.ckpt`（相同父目录）。后者用块起点实测关节状态编码并还原目标。同一条轨迹上的离线误差衡量拟合；是否完成任务须从相同初态重新闭环。

## 运行单布局闭环

在仓库根目录运行。先准备本机实验资源，包括配套 XPolicyLab 检出、固定布局资产副本、训练目录中的配置/权重/统计量，以及服务端校验用的 `outputs/pusht/fixed92_recipe/offline.json`。实验入口绑定了本机上游检出位置，迁移到其他机器时须核对 [server.py](server.py)、[client.py](client.py) 和训练入口的路径。每轮使用新输出目录；两端各自在使用 GPU 前用 `nvidia-smi` 核对显存、利用率和 UUID。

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

无约束对照去掉服务端的 `--left-tip-xy-speed`，两端同时更换输出路径。退出后核对双端 `result.json`、`server/protocol.json`、实际前向次数、`client/step_events.jsonl` 和 `client/head.mp4`。Windows WebRTC 客户端需要可达的 TCP 49100 和 UDP 47998；普通 SSH 登录本身不转发 UDP 媒体。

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

首次复现须具备固定示范、冻结的两个 ACT checkpoint、visual 头和本项目的训练示范。下面在仓库根目录运行。将 POLICY_PYTHON 与 SIM_PYTHON 指向策略与仿真环境的解释器，ROBODOJO_ROOT 指向带官方资产的 RoboDojo 仓库，PUSHT_STREAM_HOST 指向 Windows 客户端可访问的服务器地址。DEMO_DIR 指向官方 HDF5 所在目录。不同实验始终使用新的输出目录名。

```bash
p=experiments/pusht/fixed_layout92_act_v1
root=outputs/pusht/checks/multilayout_v1
export PYTHONPATH="$ROBODOJO_ROOT:src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for mode in cache paired diverse feedback; do
    "$POLICY_PYTHON" "$p/train_push_skills.py" --mode "$mode" --data "$DEMO_DIR" \
        --cache "$root/train_contacts" --output "outputs/pusht/train/multilayout_${mode}_v1"
done
bash "$p/run_development.sh" 4 outputs/pusht/train/multilayout_feedback_v1/head.npz \
    "$PUSHT_GPU_UUID" "$root/feedback_4_repeat"
```

cache 只抽取和缓存 train50 训练轨迹的接触窗口。paired 使用固定专家轨迹，diverse 合并 train50 的经验接触模板，feedback 在闭爪窗口上拟合推头位移、偏心力臂和物体平面运动的映射。窗口允许重叠。开发组每回合独立重置，25 Hz，每步推理，最多 600 个动作。逐动作记录、视频和评分在各轮的 client 子目录，verified.json 校验初态文件、策略绑定和实际命令。

可选部署对照在上述评测命令末尾加 `--compact-transit`。它用同一接触模板权重将换推面时的指尖过渡高度从 0.835 m 改为 0.809 m，并缩短远离桌面的进出时间。推物阶段沿用原步长。结果须另开目录，单独报告。运行结束后 `client/head.mp4` 为头部视角视频。连续覆盖指标中的 `first_sustained` 记录合格窗口的第一步，确认时刻为该值加 9。

延时诊断在运行 `run_development.sh` 时设置 `PUSHT_EVAL_STEPS=1000` 或 `1500`，默认上限为 600。客户端在本轮官方开发布局重置后将仿真超时同步设为所选上限，保留原生提前终止与连续 10 步覆盖判定。延时回合使用独立目录，按同一条轨迹对照第 600、750、900、1000 步；提前终止后没有新的动作或观测。

当前 diverse 混合策略的数据来源、动作生成过程和两种步数预算的成绩见[训练与推理流程](../../../docs/pusht/DIVERSE_TRAINING_AND_INFERENCE.md)。
