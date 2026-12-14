# 双 X5 的 MuJoCo 三路相机

使用 [相机模块](../../src/mlpj/pusht/mj_cameras.py) 在同一时刻输出 `cam_head`、`cam_right_wrist`、`cam_left_wrist`。每路是独立的 480×640×3 RGB uint8 数组，顺序与本项目三路输入一致。该项工作未加载 ACT 或 DP，未执行策略，也未用渲染结果评价推动成败。

## 复核

在仓库根目录、已包含本地 MuJoCo 依赖的 Python 环境执行。需要相应的 X5、布局 5 和木纹资产，RoboDojo 的 XPolicyLab 图像解码器，FFmpeg，及带显示连接的 GLFW。项目中局部的附加依赖目录若存在，可加到 `PYTHONPATH`。命令不会覆盖同名结果。

```bash
export PYTHONPATH="src:.venv/pusht-mj${PYTHONPATH:+:$PYTHONPATH}"
python -B -m unittest -v tests.pusht.test_mj_cameras
MUJOCO_GL=glfw MESA_SHADER_CACHE_DISABLE=true OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -B scripts/pusht/checks/check_mj_cameras.py \
  --output outputs/pusht/mujoco_cameras_new
```

在已有环境中读取相机可使用以下代码。每次环境重置或执行动作后再获取画面。

```python
import mujoco
from mlpj.pusht.mj_env import PushTEnv
from mlpj.pusht.mj_cameras import render_rgb

env = PushTEnv(5, cameras=True)
with mujoco.Renderer(env.model, height=480, width=640) as renderer:
    images = render_rgb(renderer, env.data)
```

## 几何与像素方向

[检查脚本](../../scripts/pusht/checks/check_mj_cameras.py) 只读取官方训练池中的示范 0、1、79、92、93。示范编号与布局编号分别管理。以 0 号示范首帧固定参数，其他 1663 帧逐一恢复真实关节角并计算前向运动学。此处每个快照重新设置状态，只检查静态成像，未回放控制命令。

HDF5 的 `extrinsic_matrix` 表示相机到世界的刚体变换。头相机固定在世界，腕相机相对于各自 link6 的变换为 `inv(world_from_link6) @ world_from_camera`，末端四元数顺序 wxyz。镜头朝局部 −Z，图像上方为 +Y。计算像素时将坐标转换为 (x, −y, −z)，渲染输出无需再次翻转或互换红蓝。主点 (320, 240)，头部焦距 288.13254 px，双腕 397.04128 px，垂直视场角分别为 79.58521° 和 62.30350°。

三种测量分开解释。

1. 从 MuJoCo 已编译的相机恢复焦距和外参。对每路相机每个快照，从原始相机的九条射线在 10、30、60 cm 处生成 27 个虚拟测试点，比较 MuJoCo 投影与原坐标。这是几何误差，不表示真实物体边缘误差。
2. 首帧在渲染场景临时插入三个非对称的红、绿、蓝靶球，独立测量颜色掩膜中心与给定像素的距离。下次更新场景即清除靶球。
3. 使用独立来源的 fixed92 脚本专家示范，在相同状态下比较两套渲染器的画面。该示范用于外观开发，未用作独立测试集。

| 相机 | 中心最大偏差 mm | 旋转最大偏差 ° | 测试点最大偏差 px | RGB 靶最大偏差 px |
|---|---:|---:|---:|---:|
| 头 | 0.000004 | 0.000001 | 0.000013 | 0.1501 |
| 右腕 | 0.000479 | 0.000079 | 0.002122 | 0.1282 |
| 左腕 | 0.000487 | 0.000075 | 0.002526 | 0.1282 |

上表取第 2 版的最大值并向上取整。脚本对以上四项的工程阈值依次为 0.25 mm、0.04°、1.2 px、1.5 px，另要求内参元素绝对差 ≤0.001 px。几何指标和像素方向检查通过。无相机/开相机的 20 步回归以关节及物体 qpos 绝对误差 ≤ 1e−10 检查额外外观几何未影响运动。

## 配对画面和外观限制

`data/pusht/fixed_layout92_expert_v1/episode_0000000.hdf5` 提供原始三路 RGB，`outputs/pusht/checks/push92_expert_aujnbr8m/replay/result.json` 提供 373 个动作前快照。逐帧核对左右机械臂关节状态与每次动作后的 T、垫位姿，HDF5 与原日志对齐后，以日志中的双臂、四指和两物体动作前状态单独出图。HDF5 的 `diagnostics` 对应动作后，未拿来替换同索引的动作前状态。

使用官方 `material_0122` 木纹，按 fixed92 第 0、91、253 帧目视调整材质和环境光。第 2 版进一步按 URDF 修正机械臂黑白配色，加入补光和简化背景。两版保留相同相机几何。未用示范画面直接贴图。场景没有复现 Isaac 的 HDR、动态阴影、镜面反射和完整机身细节。

| 视角 | 首版 RGB MAE | 第 2 版 RGB MAE | 第 2 版红色掩膜 IoU 中位数 |
|---|---:|---:|---:|
| 头 | 35.23 | 29.35 | 84.45%（362 帧） |
| 右腕 | 28.47 | 22.64 | 无有效帧 |
| 左腕 | 21.21 | 21.08 | 96.07%（373 帧） |
| 全部 1119 对画面 | 28.30 | 24.36 | — |

`RGB MAE` 按每帧全部通道像素绝对差平均，像素范围为 0–255。红色掩膜采用 R>185、R−G>65、R−B>32；每对图像的红色像素并集至少 32 个时计算交并比，中位数列同时注明有效帧数。右臂在该次示范中几乎未动，右腕画面未提供足量红块观测，因此没有对应交并比分数。颜色诊断不能代替真实分割标签、目标垫覆盖率或策略迁移评估。

## 证据

运行目录为 `outputs/pusht/mujoco_cameras_v1/` 和 `outputs/pusht/mujoco_cameras_v2/`。两次都以 `226c63d` 为基础，包含当时新增的未提交源码。请以各自的 `parameters.yaml` 中哈希及 `sources/` 为准。第 2 版结束后仅清除相机模块和检查脚本文件末尾的一行空行，已核实 Python 语法树与运行快照一致。每个输出目录内均保存以下证据。

- `calibration.json`、`geometry.json` 和 `per_camera_frame.csv` 保存标定矩阵、复核结果、4992 条逐帧记录。
- `cam_*_fiducials.png` 为三色靶方向检查。靶球不进入配对 RGB 画面。
- `summary.json` 与 `per_rgb_pair.csv` 保存全部 1119 对画面的统计。
- `paired.mp4` 为上方 Isaac、下方 MuJoCo 的配对画面，共 373 帧、25 Hz。四张 `paired_*.png` 单列示例。视频和大文件保留在本地输出中。
- `scene.xml` 是场景结构快照，网格和临时校色 PNG 由 Python 构建器提供到内存资源字典，单独打开该 XML 无法找齐资源。

最终启用机械止挡和自碰后，以相同参数重做相机检查，结果在 `outputs/pusht/mujoco_cameras_v3/`。该目录中的 `summary.json`、`paired.mp4` 与第 2 版文件的 SHA-256 分别一致。动态验证详见[实发指令回放](MUJOCO.md)。
