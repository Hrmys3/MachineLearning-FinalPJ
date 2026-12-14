# 双 X5 Push-T 的 MuJoCo 标定

本地三维环境用于验证控制与接触、回放实发指令、对齐三路图像。回放只在开始时从记录恢复关节、T 块和目标垫的位姿，初速度设零。之后每个周期执行原始命令，物体由 MuJoCo 自由演化。这里没有策略推理、动作替换或中途纠偏。模型评测和原生 Isaac Sim 评测均另行记录。

## 资源与运行

已验证 WSL2 Ubuntu 22.04、Python 3.11.17、MuJoCo 3.3.0、NumPy 2.4.6、SciPy 1.17.1、PyYAML、Shapely 2.1.2。相机检查还使用 h5py 3.16.0、Pillow、OpenCV 5.0.0、FFmpeg、WSLg 与 GLFW。Shapely 独立放在工作区的 `.venv/pusht-mj`，其余依赖沿用本地环境。这里不需要 Isaac Sim、策略服务或模型权重。

- [机器人与布局](../../src/mlpj/pusht/mj_env.py)读取 `data/pusht/robodojo_assets/1127bda94f17/Assets` 内的 X5A.urdf、STL、开发布局与木纹。默认开放布局 0–9。10–29 未参与调参和验收。
- [指令加载器](../../src/mlpj/pusht/mj_reference.py)核对原始长度、时间、相邻状态和命令校验值。将组员 Push-T 归档的 `data_examples/teacher_command_extracts/layout_XX__episode_0000000.npz` 中 04、05、09 三个文件放在 `data/pusht/teacher_commands/`。使用 `synchronized__sent_target` 原始 14 维命令。05 的 460 步命令按小端 float64 排列，SHA-256 为 `5caa0649a7119b8aedae9f57bc1a50f657ba11f00449329512f1cf567bf5e602`。NPZ 只有归一化夹爪值，不能据此计算实测指尖误差。
- 已有三个客户端记录相对 `outputs/pusht/` 的路径为 `eval/local_first_push_v1/off/client/result.json`、`checks/push92_expert_aujnbr8m/replay/result.json`、`eval/train50_best_layout0_v1/client/result.json`。它们依次对应 05 另一次首推、示范 92 重建场景和未推动的 00 负对照。首推与 05 完整示范是两份记录。fixed92 与官方布局 0 的物体初态不同。
- [相机检查](MUJOCO_CAMERAS.md)使用官方示范 0、1、79、92、93 的相机参数，以及 fixed92 专家 HDF5 和对应客户端记录。图像解码器来自仓库锁定的 RoboDojo 和 XPolicyLab 子模块。加载器仅使用指定输入，无需从 Windows 工作区读取文件。

在仓库根目录运行。以下目录名用于新一次复核，脚本拒绝覆盖已有结果。

```bash
export PYTHONPATH="src:.venv/pusht-mj${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest -q tests/pusht/test_mj*.py tests/pusht/test_coverage.py
python -B scripts/pusht/checks/replay_mj_references.py --output outputs/pusht/mj_replay_new

export MUJOCO_GL=glfw MESA_SHADER_CACHE_DISABLE=true
python -B scripts/pusht/checks/check_mj_cameras.py --output outputs/pusht/mj_cameras_new
python -B scripts/pusht/checks/render_mj_replay.py \
  --replay outputs/pusht/mj_replay_new --output outputs/pusht/mj_video_new
```

回放输出包含 `summary.csv`、`status.json`、`parameters.yaml`、两套场景 XML、源码快照、各轨迹的 `steps.csv`、`states.npz` 和 `result.json`。XML 依赖加载器提供的资产，不能单独还原 Python 中的插值与机械止挡。视频按动作后时刻记录，首帧时间 0.04 s。每步与无相机版本比较全部 23 维 qpos，最大绝对差必须小于 1e−8。

## 控制与接触

左右臂依次输入各六个关节绝对角和一个夹爪值。每个动作含 10 个 4 ms 子步，25 Hz。以本地当前状态为起点，第 1–8 子步线性插值到目标的 1/9–8/9，第 9、10 子步保持目标。双指目标为 `0.054 × clip(g, 0, 1) − 0.010` m，每个子步相对主指限幅 10.8 mm。原版 USD 两指行程为 0–44 mm，目标可以低于机械止挡。每个子步积分后单独约束指关节位置和向外速度，并限制转动关节速度在 ±5 rad/s。URDF 提供 ±100 的关节驱动力或力矩上限。这个限位过程近似 PhysX 约束。非相邻连杆和双臂间启用碰撞，固定底座不参与。

T 块质量 0.35 kg，厚度 15 mm，两个碰撞盒长宽分别为 20×60 mm 和 60×20 mm，沿局部 x 偏移 −30 mm 和 10 mm。目标垫只显示。机器人碰撞采用 STL 单凸包，原版 link3 的凸分解和腕相机支架的碰撞未完全还原。关节驱动、接触求解器、初始速度和接触历史均可能影响长轨迹。

复算标定可执行以下命令。脚本只读取两条布局 05 的轨迹，将选参记录留在各自的输出目录。运行结果不会自动改写[固定参数](../../configs/pusht/mujoco.yaml)。

```bash
python -B scripts/pusht/checks/fit_mj_physics.py --workers 3 --output outputs/pusht/mj_fit_new
python -B scripts/pusht/checks/fit_mj_physics.py --workers 3 --refine --output outputs/pusht/mj_refine_new
```

1. 使用首推前 78 步的关节和双指实测值，从 64 组阻尼组合中选取右臂角度 RMSE（mrad）与 10 倍双指位置 RMSE（mm）之和的最小值。
2. 对 05 完整轨迹粗搜 360 组接触参数，再在粗搜前两组附近细搜 375 组。每一步的代价为 XY 距离（mm）加上 40 mm 乘以三维姿态夹角（rad），对 79–156、157–254、255–357、358–460 四段取均值后等权平均。抬高超过 10 mm 的候选排除。接触参数只在这个模型中有效，未确定 Isaac Sim 的实际合成摩擦系数。
3. 冻结同一配置后复核开发布局 04、09、fixed92 和未推动的 00。这些数据仅用于开发诊断。物体首次移动定义为相对初态 XY 位移超过 1 mm。接触前误差截至本地首次接触与参考首次移动中较早者的前一步，link6 误差由同一 X5 正运动学计算。
4. 按[评测配置](../../configs/pusht/eval_protocol_v1.yaml)复算投影覆盖率，覆盖至少 80% 且相对初态抬高不超过 10 mm，连续 10 个动作才算持续达标。记录中的 `approx_native` 只近似检查物体到目标的平移、角度、未抬起及双臂回位，不能视为 Isaac Sim 原生判定。整条实发命令均回放完毕。

## 2026-12-14 的本机复核

基于 `226c63d` 和各运行目录中的增量源码。确定性网格与回放没有随机采样。最终使用 `mj_fit05_v3` 粗搜及 `mj_fit05_v4` 细搜。机械臂和夹爪阻尼分别为 49.5、105，椭圆摩擦锥，impratio 25，接触时间 10 ms，桌面与 T 块有效摩擦系数 0.7，机器人接触有效摩擦系数 0.9。首推的前 78 步右臂 RMSE 为 0.08283 mrad，双指 RMSE 为 0.00705 mm。拟合的前 78 步不含与 T 块的接触。

误差图与逐步数据保存在本地。下表给出同样启用自碰与机械止挡的起始参数和标定参数，角度为三维姿态误差，终点误差均相对同一动作时刻的参考记录。覆盖率是相对目标垫的独立指标。

| 记录 | 步数 | 首动 参考 / 本地 | 终点 XY 误差 mm 起始 → 标定 | 标定终点角差 | 参考末帧覆盖 | 本地峰值 / 末帧 | 最长连续达标 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 05 标定 | 460 | 79 / 79 | 109.31 → 2.80 | 0.32° | 79.54% | 85.19% / 83.52% | 48 |
| 05 另一次首推 | 156 | 79 / 79 | 47.37 → 6.88 | 0.08° | 22.70% | 16.94% / 16.94% | 0 |
| 04 | 843 | 111 / 115 | 212.57 → 124.44 | 4.04° | 77.89% | 0% / 0% | 0 |
| 09 | 667 | 129 / 134 | 82.45 → 125.09 | 91.31° | 78.40% | 25.17% / 0% | 0 |
| fixed92 | 373 | 88 / 88 | 139.42 → 14.84 | 37.95° | 83.54% | 44.32% / 35.07% | 0 |
| 00 负对照 | 600 | 未移动 | 0.0026 → <0.001 | <0.001° | 0% | 0% / 0% | 0 |

05 于第 79 动作的第 5 个子步发生首次接触，最大抬高 0.35 mm。第 413–460 动作覆盖持续达标。末帧到目标的 XY 距离 1.42 mm、角差 1.69°，近似原生条件在第 460 步首次满足。相对参考的全程平均 XY 误差 5.37 mm，最大 XY 误差 13.91 mm，最大角度误差 24.42°。本地成功只适用于这条标定轨迹。原始采集 NPZ 峰值 87.84%，最终 79.54%，连续达标最长 5 步。组员另行在 Isaac Sim 三次重放同命令的记录为峰值 87.05%、最终 83.47%，来源为归档的 `stage03i/replay_verification.json` 和 `stage03j/replay_repeatability.csv`，未在本机重跑 Isaac Sim。

04、09 和 fixed92 在参考首次移动后 20 步的 XY 误差为 7.29、7.48、2.91 mm，之后的接触会累积或放大差异。09 第 191 步首次超过 10 mm 平面误差，第 391–449 步左夹爪与 T 块接触。第 426 步抬高超过 10 mm，第 435 步达到 40.62 mm，物体翻转。09 的完整回放保留用来诊断失败。00 负对照没有误推动，但折叠时 link6 位置误差最大仍有 6.08 mm。当前结果不足以证明跨布局接触已与 Isaac Sim 等效。

本次验收以 `outputs/pusht/mj_replay_v3/` 为准，含两套配置共 12 条回放。早期 `mj_replay_v1` 目录创建失败，`mj_replay_v2` 未启用机器人自碰且允许夹爪越过下限，05 终点误差 7.29 mm 的旧数字不能与新基准混用。相机结果在 `outputs/pusht/mujoco_cameras_v3/`，回放视频在 `outputs/pusht/mj_replay_video_v3/replay.mp4`。含初态的 461 组 qpos 与无相机模拟逐值一致。

可以使用 Matplotlib 从完整回放重新绘图。

```bash
python -B scripts/pusht/checks/plot_mj_replay.py \
  --replay outputs/pusht/mj_replay_new --output outputs/pusht/mj_replay_new/error_curves.png
```

## 接触穿透和刚度复核

```bash
python -B scripts/pusht/checks/check_mj_contacts.py \
  --replay outputs/pusht/mj_replay_new --output outputs/pusht/mj_contacts_new \
  --sensitivity --workers 3
```

`outputs/pusht/mj_contacts_v1/` 存有 05、04、09、fixed92 每次发生机器人与 T 块接触时的子步、几何体名称、接触距离、法向力及抬高量。独立记录接触后，四条轨迹的每一帧 qpos 都与无相机回放逐值相同。按负接触距离估计，机器人与 T 碰撞几何的最大穿透量依次为 6.22、7.61、10.99、0.63 mm。05 的终点接近参考仍伴随软接触穿透，不能从该结果推断两套引擎的接触力相同。

额外对 05 测试了 192 组直接指定的刚度、阻尼与摩擦系数，最佳四段加权误差 10.78 mm，冻结配置为 10.63 mm。更硬的接触可以降低穿透量，当前搜索没有同时改善整段误差。敏感性检查保留在 `sensitivity05.csv`，未改写标定配置。
