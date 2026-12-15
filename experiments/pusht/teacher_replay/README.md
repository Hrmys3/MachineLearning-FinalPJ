# 教师命令重放与三示范 ACT

赵同学的 Push-T 补充实验。代码从组内 03f、03g、03i 和 03j 实验脚本提取，沿用 XPolicyLab 的 ACT、仓库的 HDF5 读取、末层选择及 RoboDojo 原生客户端。上游实现和许可证保留在原子模块中。下列命令均从仓库根目录执行。

## 数据核对

将模型包内的 data 和 outputs 按相对路径放到仓库根目录。仅检查轨迹时可省略 --weights。此步骤只需要 NumPy，用 SHA-256 核查文件，不反序列化模型。

~~~bash
python -m experiments.pusht.teacher_replay check --weights
python -m experiments.pusht.teacher_replay plan
~~~

- data/pusht/teacher_replay/teacher_command_extracts/ 的三份 NPZ 来自训练布局 4、5、9，共 843、460、667 步。标签为当步真实发送的 14 维绝对关节命令。核对发送值与动作字段、动作前状态和采样次序。导出未含 RGB。
- outputs/pusht/teacher_replay/ 下的 G5、G6 为 stage03i/Standard_ACT 的 6710、13421 步节点。两个节点共用训练配置，实际步数看各自 result.json。G7、G8 为 stage03f 的 S0-Uniform、S1-Early25。G9、G10 为 stage03g 的 M-Standard、M-Z0，四项对照各 20000 步。具体路径、统计及模型摘要见 [protocol.json](protocol.json)。
- 早期混合策略的组件复用主包 P4、P5、A5。上述教师重放直接使用保存的命令，无需加载这三项权重。

## 重放与闭环

先按 [Push-T 环境说明](../../../env/pusht/README.md) 准备 RoboDojo、XPolicyLab、布局及对象资产、Vulkan、vulkaninfo、ffmpeg 和 Isaac Sim。原实验为 Linux、策略 Python 3.12、PyTorch 2.8.0+cu128、仿真 Python 3.11、Isaac Sim 5.1。此处闭环把策略接到原生客户端本地接口，用一张空闲 GPU。同一仿真 Python 需能导入 torch、torchvision、cv2、IPython 和 yaml，并准备 ResNet18 缓存。仅加载可信的提交权重或本人新训练的模型。GPU_UUID 取 nvidia-smi -L 中与 device-id 对应的空闲设备 UUID。输出目录必须尚不存在。

~~~bash
unset CUDA_VISIBLE_DEVICES
python -m experiments.pusht.teacher_replay replay --device-id 0 --gpu-uuid "$GPU_UUID" --output outputs/replay_05
python -m experiments.pusht.teacher_replay eval --device-id 0 --gpu-uuid "$GPU_UUID" --model G6 --layout 5 --steps 600 --horizon 50 --output outputs/act_05_600
~~~

先核对 replay_checks.json。布局 5、seed 0、25 Hz，逐条校验 460 条命令、原生成功、初始状态与每步 10 个物理子步。03j-C 另起进程和输出目录再做两次。教师重放只验证轨迹可执行性。

plan 列出 21 个自主闭环配置。按每一行的 model、layout、steps、horizon 调用 eval，每次独立输出。03i 用 G6 在训练布局 4、5、9 与开发验证布局 1、3、8 执行 600 步。03j-A 将上限改为 1000，B 在布局 5 比较 H=1、5、10、50，D 比较 G5 与 G6。B 和 D 的相同条件复用 A。读取 result.json 的 native_task_success、coverage_max 和 coverage_final。ok 只代表执行流程是否完整。六个布局均属开发集。

## 训练与个人对照

视觉训练需另备原 RGB HDF5，数值 NPZ 不足以重新训练。按原实验先通过重放，再在策略环境运行下列命令。--data 指向按 episode_0000004.hdf5 等七位编号平铺的目录。若原文件在 layout_04/episode_0000000.hdf5，可用相应编号的符号链接。03i 需要 4、5、9 三份文件，其 SHA-256 与 protocol.json 的 source_sha256 一致。

~~~bash
PYTHONHASHSEED=0 python -m experiments.pusht.teacher_replay train --model G6 --data data/pusht/teacher_replay/stage03i --output outputs/teacher_new
~~~

训练用三路 RGB 和动作前状态，块长 50，batch 8，种子 0。每个起点均匀无放回抽样，填充位置不计 L1，KL 系数 10。一次训练保存 G5、G6、采样次序及训练日志。没有监督验证示范，最近 200 次平均训练 L1 仅作记录。评测新节点时在 eval 命令中增加 --root outputs/teacher_new --retrained。

个人对照沿用 train 入口，替换模型、输入和输出目录。G7/G8 使用固定布局 92 的 373 步成功示范 episode_0000000.hdf5，batch 1，零潜变量。G8 每四次更新随机选一次强化前十帧。G9/G10 使用官方轨迹，训练编号 3、4、71、44、20、82、8、89，保留 56、66、80 作验证，标签为实测下一状态代理。G10 关闭 KL 并置零潜变量。这些入口保留训练对照，未包含原固定场景闭环和中间节点筛选。

### 复跑四组训练对照

先按[固定布局说明](../fixed_layout92_act_v1/README.md)准备 373 步示范，将它放在 `data/pusht/teacher_replay/stage03f/episode_0000000.hdf5`。将[官方示范](../../../docs/pusht/DATA_AND_ACT.md)按上述编号放在 `data/pusht/teacher_replay/stage03g/`。以下每个模型只运行一次，目录应为空缺状态。

~~~bash
for model in G7 G8 G9 G10; do
  case "$model" in
    G7|G8) stage=stage03f ;;
    G9|G10) stage=stage03g ;;
  esac
  PYTHONHASHSEED=0 python -m experiments.pusht.teacher_replay train \
    --model "$model" --data "data/pusht/teacher_replay/$stage" \
    --output "outputs/pusht/teacher_retrain_$model" || break
done
~~~

G9、G10 可以用上文的 `eval` 入口在列出的六个开发布局上执行诊断。使用重训的 G9 时，将参数改为 `--model G9 --root outputs/pusht/teacher_retrain_G9 --retrained` 并另设输出目录。G7、G8 只提供训练和文件校验。
