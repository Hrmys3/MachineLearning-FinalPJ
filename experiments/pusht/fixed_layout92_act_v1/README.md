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
