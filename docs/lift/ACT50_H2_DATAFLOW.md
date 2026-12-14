# 50条示范 ACT＋保持、H=2：完整数据流与真实张量

更新：2026-12-04。本文按用户选择，以**任意抬升/最后成功率最高的50条/H2方案**为对象，不把它称作所有指标都最优：该方案在固定100开发初态上任意/连续10步/最后成功均98%，首次保持2秒94%；50条/H5的保持指标为97%，但最后成功96%。

本文覆盖示范→缓存→归一化→训练→模型全部主要层→动作块执行→OSC/夹爪→仿真→保持规则→评价→文件输出。每个箭头只表达数据依赖，不代表因果归因。数百万权重不逐元素排版，所有参数/缓冲区及逐模块统计见[张量与参数索引](ACT50_H2_TENSOR_INDEX.md)。

## 阅读地图

1. [证据、配置与边界](#1-证据配置与边界)
2. [总体数据流](#2-总体数据流)
3. [源数据、划分与缓存](#3-源数据划分与缓存)
4. [输入变换与真实样本](#4-输入变换与真实样本)
5. [模型内部逐层数据流](#5-模型内部逐层数据流)
6. [损失、反向与参数更新](#6-损失反向与参数更新)
7. [推理、反归一化与H2执行](#7-推理反归一化与h2执行)
8. [控制器、物理与保持规则](#8-控制器物理与保持规则)
9. [评价状态机与文件输出](#9-评价状态机与文件输出)
10. [0/11/75号真实闭环对照](#10-01175号真实闭环对照)
11. [测量文件、复现与未记录边界](#11-测量文件复现与未记录边界)

## 1. 证据、配置与边界

| 证据 | 位置/值 | 含义 |
| --- | --- | --- |
| 历史训练 | `outputs/lift/act_lift50_s42_v1/config.json`、`performance.json` | 实际50条、seed42、2000更新 |
| 历史模型 | `outputs/lift/act_lift50_s42_v1/checkpoint.pt` | 本次只读，未覆盖 |
| checkpoint SHA256 | `b990a45c2b664f6686e70af5e9ac80248f67b792fc05e589ae86f3f24b351fe8` | 模型身份 |
| 历史100轮评测 | `outputs/lift/act_lift50_s42_h2_random100_v1/` | 98/98/98/94的来源 |
| 固定初态 | `data/lift/lift_act/random_dev100_v1.hdf5` | 100个完整仿真状态，非示范验证划分 |
| 初态SHA256 | `9d672389f5308799b490be0d8dfec4d1a7fef964e6786ea6ccfe30302e0248b9` | 本次与历史一致 |
| 新诊断 | `outputs/lift/act50_h2_dataflow_v1/` | 2026-12-04新采集，不回填历史文件 |
| 轨迹验证 | 新诊断的 `complete.json`、`equivalence.json` | 0/11/75共300步CSV和result全字段与历史一致，原权重SHA未变 |
| 训练诊断 | 新诊断的 `training/summary.json` | 已训练权重副本、固定8样本、一次前向/反向和**新建AdamW**一步；不是原训练第2000/2001步 |

重要：评测冻结 `parameters.yaml` 的 `train.budget=20` 与 `train.output` 是没有用于推理的残留值。真实模型训练身份以checkpoint内50个 `train_episode_ids`、其 `parameters.train` 与训练config为准。`model_args.batch_size=2`、`epochs=300`、`clip_max_norm=0.1`同样是建模解析器占位，实际训练循环用batch8、2000更新、梯度裁剪1；不能仅抄一个args字典解释完整实验。

本次采集使用Python3.11.17、PyTorch2.14.1+cu130、NVIDIA GeForce RTX 4060 Laptop GPU；这是当前测量环境，不自动当作历史实验的完整环境锁定。

本次还确认一个实现特征：**4层动作解码器都计算，但动作头取第0层的归一化输出，而非最后一层**。详见第5/6节。本文记录现状，没有修复、重训或重新宣称历史指标。

### 冻结的有效配置

| 分组 | 有效值 |
| --- | --- |
| 数据 | PH Lift，50训练示范2357帧；20示范验证954帧；各预算独立训练统计量 |
| 训练 | seed42，2000更新，batch8，AdamW，主lr=0.0001，骨干lr=0.00001，weight_decay=0.0001 |
| 损失 | 有效元素L1＋10×KL，梯度L2范数上限1 |
| 模型 | ResNet18，d=256，FFN=1024，CVAE编码4层、视觉融合编码4层、动作解码4层，8头，每头32维，dropout0.1，latent32 |
| 图像 | agentview→robot0_eye_in_hand；RGB256×256→128×128；ImageNet归一化 |
| 训练性能 | FP32、cache none、DataLoader worker0，无compile，无AMP、无跳过更新 |
| 推理 | B1，FP32，eval模式、inference_mode，z=0；预测K20，执行H2，无时间集成 |
| 批量调度 | 2worker，每worker模型复用10轮；每轮重建环境，不复用仿真状态 |
| 环境 | Panda Lift，world/delta/fixed OSC_POSE，20Hz；每轮100步=5仿真秒 |
| 保持 | 高度超桌面0.04m连续10步，从下一步起固定末端世界位姿＋持续闭合，不返回ACT |
| 输出 | CSV/result/performance，原评测保存GIF与拼图；本次额外记录内部量 |

## 2. 总体数据流

```mermaid
flowchart TD
    A[PH parquet状态动作 + 双相机视频] --> B[固定episode划分与仅训练集统计]
    A --> C[逐episode HDF5缓存]
    B --> D[训练样本: 状态/双图/未来20动作/pad mask]
    C --> D
    D --> E[CVAE: CLS+状态+真实动作 → mu/logvar → z]
    D --> F[共享ResNet18双次调用 → 图像tokens]
    E --> G[z token + 状态token + 32图像tokens]
    F --> G
    G --> H[4层融合编码 + 4层动作解码]
    H --> I[取解码第0层 → 7维动作头]
    I --> J[L1+KL → 反向/裁剪/AdamW → checkpoint]
    K[固定初态XML与完整状态] --> L[MuJoCo恢复 → 相机/机器人观测]
    L --> M[相同预处理; z固定0]
    J --> M
    M --> H
    I --> N[反归一化/裁剪;只执行前2步]
    N --> O[OSC力矩 + 夹爪目标 → 物理推进]
    O --> L
    O --> P[物体高度真值 → 规则切换/评价]
    P --> Q[固定末端位姿保持]
    Q --> O
    P --> R[逐轮与批量指标/GIF/日志]
```

符号：$B$为batch，$K=20$为预测长度，$H=2$为连续执行长度，$d=256$，$n_h=8$，$d_h=32$。下文$t$是预测前已执行的控制步数，动作行$k$从0开始，预计执行的**一基**控制步为$t+k+1$。`episode 11`是random100编号，不能与训练示范11混用。

## 3. 源数据、划分与缓存

### 3.1 所有外部资源及去向

| 输入 | 读取字段 | 变换 | 输出/消费者 |
| --- | --- | --- | --- |
| `data/lift/robomimic_mt4_ph/data/**/*.parquet` | `episode_index/frame_index/task_index/observation.state/action` | 只取Lift task0，按帧排序 | 缓存state/action、训练统计 |
| 社区 `meta/info.json` 与episode元信息 | fps、视频路径、起止时间、长度 | 时间×fps定位帧 | OpenCV逐帧解码 |
| 社区两路视频 | `agentview`、`robot0_eye_in_hand` | BGR→RGB；缓存不额外上下翻转 | HDF5两路uint8图像 |
| `meta/robomimic_source_episodes.jsonl` | 社区episode与官方demo映射 | 用于旧valid示范恢复 | 不是random100编号映射 |
| 官方 `data/lift/robomimic_source/v1.5/lift/ph/demo_v15.hdf5` | env_args、demo model XML、states | 物理环境与原示范状态来源 | 随机集生成/旧valid恢复 |
| `splits.json` | seed42、train_pool/20/50、valid、heldout | 固定，不按成败筛选 | 样本选择 |
| `stats_train_50.json` | 50条ID、帧数、状态/动作均值标准差 | 固化进checkpoint | 训练及推理同口径标准化 |
| 适配ACT与torchvision | 源码、ResNet结构；训练用ImageNet初始化 | 构建模型 | 训练/推理参数图 |

社区原始包含多任务，本项目只使用Lift的200示范。固定160训练池、20 valid、20 heldout；实际训练取训练池前50，20条预算是其子集。未使用heldout调参，也未执行其最终评价。50条长度36—63帧，共2357帧，平均47.14帧；长度短于100步评测不等于单独证明所有失败都来自保持监督不足。

### 3.2 缓存和字段语义

单条示范`episode_0152.hdf5`真实形状：

| 字段 | 形状/dtype | 语义 |
| --- | --- | --- |
| `state` | `[45,9]` float32 | 末端世界位置3、xyzw四元数4、夹爪两关节2 |
| `action` | `[45,7]` float32 | world位置增量命令3、轴角增量命令3、夹爪命令1 |
| `images/agentview` | `[45,256,256,3]` uint8 | RGB，HWC |
| `images/robot0_eye_in_hand` | 同上 | 腕部RGB，顺序第二 |
| attrs | episode_index=152，fps=20 | 标明字段与图像方向约定 |

这9维不是关节角7＋夹爪2；动作7维也不是7关节目标。四元数原值近单位长度，逐维标准化后不再是物理旋转四元数，只是网络特征。

### 3.3 统计量

用训练50条全部帧计算总体标准差（`ddof=0`），逐维下限0.01，不包含valid/heldout/random100：

$$
\tilde s=(s-\mu_s)\oslash\sigma_s,\qquad
\tilde a=(a-\mu_a)\oslash\sigma_a,\qquad
\sigma=\max(\operatorname{std}_{\mathrm{train}},0.01).
$$

真实统计量（顺序与字段一致，打印6位）：

```text
state_mean = [-0.023359,-0.001854, 0.891118, 0.991434, 0.022118, 0.052085,-0.000880, 0.033644,-0.033843]
state_std  = [ 0.040673, 0.015383, 0.065429, 0.010000, 0.112796, 0.028409, 0.015101, 0.010000, 0.010000]
action_mean= [ 0.175409, 0.011369,-0.175182, 0.003233, 0.002938, 0.016374,-0.392448]
action_std = [ 0.260903, 0.131630, 0.503225, 0.022021, 0.063246, 0.082961, 0.919774]
```

## 4. 输入变换与真实样本

### 4.1 训练样本如何形成

`LiftDataset.samples`枚举每个训练episode的每一帧作为起点。取当前$s_t$、两路$I_t$，未来动作$a_t$至$a_{t+19}$；不足20步的尾部用**标准化空间的0**填充，`is_pad=True`标明，不是把物理动作0标准化后填入。

| 量 | 单样本 | 训练batch | 构造 |
| --- | --- | --- | --- |
| 状态 | `[9]` | `[8,9]` | z-score→float32 |
| 图像 | `[2,3,128,128]` | `[8,2,3,128,128]` | 见下 |
| 未来动作 | `[20,7]` | `[8,20,7]` | 有效行z-score；其余0 |
| `is_pad` | `[20]` bool | `[8,20]` | 越过episode尾部为True |
| `env_state` | None | None | 此分支不用对象状态作为模型输入 |

真实示范152第0帧：

```text
s = [-0.110870, 0.003154,1.000845,0.998146,0.016636,0.058543,-0.000024,0.020833,-0.020833]
s_norm = [-2.151575,0.325544,1.677024,0.671277,-0.048600,0.227305,0.056633,-1.281124,1.301031]
a = [0.088000,-0.006000,-0.005000,-0.002603,0.116195,-0.033062,-1.000000]
a_norm = [-0.335025,-0.131951,0.338183,-0.265008,1.790725,-0.595894,-0.660545]
```

本次诊断8样本是示范152的帧0/1/2/44与示范26的帧0/1/2/3，**有意包含尾帧展示padding**，不是历史DataLoader第一个batch。示范152帧44仅1个有效动作，后19行padding；整个batch有效动作141行、987元素，padding19行。

### 4.2 图像到模型

| 阶段 | 输入→输出 | 数值/方向 |
| --- | --- | --- |
| 训练读取 | 2×RGB `[256,256,3]` | 缓存已是训练方向，不再翻转 |
| 推理读取 | 两路仿真观测 | 各自`flipud`后复制，与训练方向对齐 |
| 轴变换 | `[2,256,256,3]`→`[2,3,256,256]` | HWC→CHW，保持RGB |
| 缩放 | uint8→float32除255 | `[0,255]`→`[0,1]` |
| resize | 256→128 | 双线性，align_corners=False，未开抗锯齿选项 |
| 颜色标准化 | 每通道减均值除std | mean=(0.485,0.456,0.406)，std=(0.229,0.224,0.225) |
| batch与设备 | `[B,2,3,128,128]`→CUDA | 训练B8、推理B1 |

理论归一化图像范围跨通道约[-2.118,2.640]，不是[-1,1]。0号初态agentview原始左上像素为[248,248,242]，上下翻转后的左上为[115,113,109]。该次模型图像输入实测范围[-1.98091,2.53978]，均值1.78221、总体std1.10092。

### 4.3 固定随机初态到推理输入

随机集包含`states[100,32]`、逐轮seeds、cube/eef初始位置、唯一模型XML和env_args。32维完整状态在本模型下是time1＋qpos16＋qvel15，不是网络9维；qpos含机械臂、夹爪及自由物体，不能直接输入网络。

恢复顺序为reset/恢复XML→sim.reset→set_state→forward→robot deterministic reset→再次set_state→forward→更新observables。恢复后校验完整状态一致。0/11/75生成种子分别1411706520/1234802347/586668939；主种子20261103只用于生成固定集，推理不是重新随机采样这三个状态。

0号在预测$t=0$的输入实测：

```text
s_raw  = [-0.112688,-0.016889,1.009098,0.998294,-0.019658,0.054983,0.000590,0.020833,-0.020833]
s_norm = [-2.196273,-0.977389,1.803158,0.686009,-0.370364,0.101987,0.097309,-1.281124,1.301031]
```

仿真观测还含cube位姿、相对位置等对象信息，但本ACT只取上述9维及两路图像；cube高度只进入保持规则和评价。训练用示范状态/动作，不用random100计算统计量。

## 5. 模型内部逐层数据流

### 5.1 参数与分支

模型有21,870,600个参数标量、209个parameter张量；另81个buffer张量，state_dict共290项。当前所有parameter的requires_grad=True，但不意味着都获得有效损失梯度。FrozenBatchNorm的权重/偏置/运行均值方差是buffer，不参与优化。

| 分支 | 训练 | 推理 |
| --- | --- | --- |
| CVAE动作编码器`encoder` | 提供真实未来动作与pad mask→后验 | 不执行，无真实未来动作 |
| 双相机ResNet与融合Transformer | 执行 | 执行 |
| 潜变量 | 后验采样 | 固定全0 |
| Dropout | 概率0.1启用 | eval模式关闭 |
| 动作头 | 输出标准化动作 | 同左 |
| padding头 | 输出logit但未加入训练损失 | 仍输出，执行不使用 |
| autograd | 建图/反向 | inference_mode，无梯度 |

### 5.2 共享视觉骨干

**两路相机复用同一个`backbones[0]`与同一个1×1投影**，按相机顺序调用两次，不是两个独立ResNet。ResNet18没有分类全连接层，保留stem和4个stage；每stage两个BasicBlock。

| 阶段 | 每路形状 | 运算/去向 |
| --- | --- | --- |
| 输入 | `[B,3,128,128]` | ImageNet标准化后 |
| conv1 | `[B,64,64,64]` | 7×7、stride2 |
| FrozenBN＋ReLU | 同上 | 固定归一化，负数截0 |
| maxpool | `[B,64,32,32]` | 3×3、stride2 |
| layer1 | `[B,64,32,32]` | 两个残差块 |
| layer2 | `[B,128,16,16]` | 下采样残差块＋同尺度块 |
| layer3 | `[B,256,8,8]` | 同上 |
| layer4 | `[B,512,4,4]` | 每路16个空间位置 |
| input_proj | `[B,256,4,4]` | 1×1卷积512→256 |
| 二维正弦位置编码 | `[1,256,4,4]` | x/y累计坐标归一化至约$2\pi$，各128维 |

BasicBlock为两次3×3卷积/FrozenBN，第一次后ReLU，第二次后加shortcut再ReLU；通道或尺度改变时shortcut有1×1卷积/FrozenBN。FrozenBN实际计算：

$$
\operatorname{FBN}(x)=x\frac{w}{\sqrt{v+10^{-5}}}+b-\frac{w\mu}{\sqrt{v+10^{-5}}}.
$$

相机特征在**宽度轴**拼接：`[B,256,4,4]`两路→`[B,256,4,8]`→flatten得到`[32,B,256]`。flatten时每一行先agentview的4列再腕部4列，然后下一行；不是先排完agentview16个再排腕部16个。位置编码同样拼接，两路的局部空间编码重复，没有额外独立camera-ID embedding。

### 5.3 仅训练时的CVAE编码器

| 内部量 | 形状 | 来源→去向 |
| --- | --- | --- |
| 动作投影 | `[B,20,256]` | normalized action7→Linear7→256 |
| 状态投影 | `[B,1,256]` | normalized state9→独立Linear9→256 |
| CLS | `[B,1,256]` | 可学习单token |
| 序列 | `[22,B,256]` | CLS、状态、20动作拼接后转轴 |
| 位置表 | `[22,1,256]` | 固定一维sin/cos buffer，初始存`[1,22,256]` |
| padding mask | `[B,22]` | CLS/state始终False；接20步is_pad |
| 4层自注意力编码输出 | `[22,B,256]` | 每层结构见5.5 |
| CLS输出 | `[B,256]` | 只取序列第0项 |
| latent_proj | `[B,64]` | Linear256→64 |
| $\mu,\ell=\log\sigma^2$ | 各`[B,32]` | 64维各取一半 |
| $\sigma,\epsilon,z$ | 各`[B,32]` | 重参数化 |
| latent_out_proj | `[B,256]` | Linear32→256，进入融合Transformer |

$$
\sigma=\exp(\ell/2),\qquad \epsilon\sim\mathcal N(0,I),\qquad z=\mu+\sigma\odot\epsilon.
$$

CVAE编码器不读图像。推理没有$\mu,\ell$，直接以$z=0$进入latent_out_proj；**输出token仍可能非零，因为线性层有bias**。训练后验与推理先验不同，不能把训练时真实动作输入混入推理。

### 5.4 融合编码器与动作查询

| 量 | 形状 | 关系 |
| --- | --- | --- |
| latent token | `[1,B,256]` | latent_out_proj结果 |
| proprio token | `[1,B,256]` | 另一个Linear9→256，不与CVAE状态投影共享 |
| 图像token | `[32,B,256]` | 两路特征展开 |
| src | `[34,B,256]` | latent、proprio、图像，按此前后顺序 |
| src位置 | `[34,B,256]` | 两个学习位置embedding＋图像二维位置编码 |
| memory | `[34,B,256]` | 4层融合自注意力编码 |
| query_pos | `[20,B,256]` | 20个学习动作查询embedding |
| tgt初值 | `[20,B,256]` | 全0，与query_pos分离 |
| decoder各层 | `[20,B,256]` | 自注意力→交叉注意力→FFN |
| decoder返回 | `[4,20,B,256]` | 各层经共享decoder.norm后stack |
| transformer返回 | `[4,B,20,256]` | 转置batch与序列 |
| **实际动作特征** | `[B,20,256]` | **取上项`[0]`，第0层，不是第3层** |
| action_head | `[B,20,7]` | Linear256→7，无tanh/sigmoid |
| is_pad_head | `[B,20,1]` | Linear256→1，未用于实际执行 |

### 5.5 每一层注意力、残差与FFN的量

以下在所有CVAE编码层、融合编码层和动作解码层逐层重复，实际为post-norm、ReLU、FFN1024。不存在显式抓取阶段分类器，也不存在动作自回归因果mask；20个查询并行生成。

对序列$X$和位置$P$，编码层：

$$
Q=(X+P)W_Q^\top+b_Q,\quad K=(X+P)W_K^\top+b_K,\quad V=XW_V^\top+b_V.
$$

每头32维，缩放得分、padding mask和归一化：

$$
S_h=\frac{Q_hK_h^\top}{\sqrt{32}}+M,\qquad A_h=\operatorname{softmax}(S_h),\qquad C_h=\operatorname{Dropout}(A_h)V_h.
$$

$$
U=\operatorname{LN}_1\bigl(X+\operatorname{Dropout}(\operatorname{Concat}_h(C_h)W_O^\top+b_O)\bigr),
$$

$$
Y=\operatorname{LN}_2\bigl(U+\operatorname{Dropout}(W_2\operatorname{Dropout}(\operatorname{ReLU}(W_1U+b_1))+b_2)\bigr).
$$

| 层型 | Q/K/V每头形状 | 得分/注意力形状 | 额外关系 |
| --- | --- | --- | --- |
| CVAE自注意力 | `[B,8,22,32]` | `[B,8,22,22]` | mask掉pad动作key；CLS/state保留 |
| 融合自注意力 | `[B,8,34,32]` | `[B,8,34,34]` | 无padding mask |
| 解码自注意力 | `[B,8,20,32]` | `[B,8,20,20]` | Q/K加query_pos，V来自tgt |
| 解码交叉注意力 | Q`[B,8,20,32]`，K/V`[B,8,34,32]` | `[B,8,20,34]` | Q来自自注意力残差归一化结果＋query_pos；K加memory位置，V是memory |
| 各层FFN | `[L,B,256]`→`[L,B,1024]`→`[L,B,256]` | 无注意力矩阵 | L按22/34/20取值 |

解码层比编码层多一组交叉注意力残差和LayerNorm，共3个LayerNorm。LayerNorm沿256维计算均值方差并有可学习缩放/平移。padding只屏蔽CVAE的key，不代表所有被pad位置输出都为0；损失另行排除这些输出。

本次hooks记录每个module的输入/输出，以及各MHA的投影Q/K/V、有限mask后得分、逐头softmax和熵。逐头概率是从捕获的真实输入/权重重新计算的**dropout前**概率；训练原生MHA返回的平均权重包含其实际dropout结果，两者不混为一谈。额外计算不调用随机数、不替换原输出，测试验证未改变RNG状态。仅凭注意力大小不能解释物理因果。

### 5.6 真实数值：0号首次推理

范围/std为整张量统计，std采用总体口径；非概率特征没有预设[-1,1]界。

| 量 | 真实形状 | 最小/最大 | 均值 / std |
| --- | --- | --- | --- |
| 标准化状态 | `[1,9]` | -2.19627 / 1.80316 | -0.09285 / 1.19788 |
| 标准化双图 | `[1,2,3,128,128]` | -1.98091 / 2.53978 | 1.78221 / 1.10092 |
| agentview conv1 | `[1,64,64,64]` | -26.38626 / 33.52878 | -0.01170 / 2.33424 |
| agentview layer1 | `[1,64,32,32]` | 0 / 5.37228 | 0.47613 / 0.47034 |
| agentview layer2 | `[1,128,16,16]` | 0 / 4.27040 | 0.15461 / 0.28156 |
| agentview layer3 | `[1,256,8,8]` | 0 / 3.81804 | 0.11414 / 0.21334 |
| agentview layer4 | `[1,512,4,4]` | 0 / 11.36448 | 0.59284 / 1.21465 |
| 1×1投影 | `[1,256,4,4]` | -4.54550 / 5.09214 | -0.06903 / 0.88245 |
| 融合src | `[34,1,256]` | -4.54550 / 5.09214 | -0.08189 / 0.88015 |
| 融合第0层Q | `[1,8,34,32]` | -3.70698 / 4.62483 | 0.02081 / 1.03077 |
| 同层逐头注意力 | `[1,8,34,34]` | 0.00001143 / 0.98024 | 0.02941 / 0.07269 |
| 解码第0层交叉注意力 | `[1,8,20,34]` | 约0 / 0.99588 | 0.02941 / 0.08839 |
| transformer返回 | `[4,1,20,256]` | -4.63749 / 3.60013 | 0.00024 / 0.98592 |
| 动作头实际输入 | `[1,20,256]` | -4.63749 / 3.60013 | 0.00042 / 0.98617 |
| 标准化预测 | `[1,20,7]` | -0.90681 / 2.29325 | 0.23303 / 0.95992 |

第1—3层的全部Q/K/V、输出、FFN和LayerNorm统计，以及腕相机的第二次共享调用，逐项见索引；其余时刻在原始JSONL中可查询，不用这一个样本的范围冒充全数据分布。

## 6. 损失、反向与参数更新

### 6.1 训练实际目标

有效动作元素集合为$\mathcal V$；尾部padding既不计L1分子，也不计分母。CVAE后验KL逐latent求和后对batch求均值：

$$
\mathcal L_{\mathrm{L1}}=\frac{\sum_{(b,k,j)\in\mathcal V}|\hat a_{bkj}-\tilde a_{bkj}|}{|\mathcal V|},
$$

$$
\mathcal L_{\mathrm{KL}}=-\frac{1}{2B}\sum_{b=1}^{B}\sum_{i=1}^{32}\left(1+\ell_{bi}-\mu_{bi}^2-\exp(\ell_{bi})\right),\qquad
\mathcal L=\mathcal L_{\mathrm{L1}}+10\mathcal L_{\mathrm{KL}}.
$$

未计算padding-head BCE、成功率loss、接触loss、保持奖励、动作平滑loss或末端物理误差loss。当前不是强化学习。归一化动作7通道同等进入L1；不同动作物理量纲通过各自统计量转换，不能把L1直接称毫米误差。

### 6.2 历史训练的真实变化

| 历史更新 | 总loss | L1 | KL |
| ---: | ---: | ---: | ---: |
| 1 | 83.54015 | 0.82923 | 8.27109 |
| 100 | 3.09863 | 0.47450 | 0.26241 |
| 1000 | 0.73575 | 0.37900 | 0.03567 |
| 2000 | 0.36680 | 0.27492 | 0.00919 |

这些是不同训练batch上的稀疏日志，不是同一样本的单调下降曲线。训练2000次更新全部成功、0次跳过；2357样本、batch8、shuffle=True、drop_last默认False，一轮295个batch（尾batch5）；因此不能简单把2000更新说成2000个epoch或固定16000个独立样本。训练无学习率scheduler，耗时276.05秒；验证8.18秒、脚本总289.19秒。最终验证L1=0.4552816，验证时不输入真实未来动作、取z=0，按954帧所有有效动作元素加权，而非平均各batch均值。

### 6.3 反向、裁剪、AdamW

先清空grad，再反向，计算全参数梯度范数并裁剪；FP32配置下GradScaler禁用。令原始梯度为$g$：

$$
\bar g=g\min\left(1,\frac{1}{\|g\|_2+10^{-6}}\right).
$$

AdamW默认$\beta_1=0.9,\beta_2=0.999,\epsilon=10^{-8}$，非backbone参数lr=$10^{-4}$，名字含backbone者lr=$10^{-5}$，weight decay=$10^{-4}$：

$$
m_n=\beta_1m_{n-1}+(1-\beta_1)\bar g_n,\quad
v_n=\beta_2v_{n-1}+(1-\beta_2)\bar g_n^2,
$$

$$
\theta_n=(1-\eta\lambda)\theta_{n-1}
-\eta\frac{m_n/(1-\beta_1^n)}{\sqrt{v_n/(1-\beta_2^n)}+\epsilon}.
$$

`grad=None`的参数由优化器跳过；梯度为全0的tensor与None不同，仍可能受权重衰减或既有动量影响。最终checkpoint不含optimizer/scaler/RNG状态，所以无法恢复原训练最后一次AdamW内部量。

### 6.4 本次训练副本诊断：真实梯度与更新

固定seed42，使用第4.1节8样本；从已训练权重开始，**新建**AdamW一步，然后丢弃副本，不写新checkpoint。

| 量 | 本次测量 |
| --- | --- |
| 训练batch | state `[8,9]`；image `[8,2,3,128,128]`；action `[8,20,7]`；mask `[8,20]` |
| 有效动作行/元素 | 141 / 987；padding19行 |
| CVAE输入/mask | `[22,8,256]` / `[8,22]` |
| $\mu$范围/均值/std | -0.05425—0.04126 / -0.00172 / 0.01855 |
| logvar范围/均值/std | -0.05395—0.06501 / -0.00134 / 0.02097 |
| $\sigma$范围 | 0.97339—1.03304 |
| 采样z范围/均值/std | -3.56774—2.35623 / 0.02888 / 0.95176 |
| L1 / KL / 总loss | 0.2527141 / 0.0090821 / 0.3435351 |
| 裁剪前/后全局梯度范数 | 10.57770 / 约1.00000 |
| action_head.weight更新L2 | 0.00423305 |
| conv1.weight更新L2 | 0.00090701 |
| decoder第0层梯度L2 | 2.22915（裁剪前） |
| decoder第1/2/3层梯度L2 | 全为0 |
| padding-head梯度 | weight/bias均None |

207个parameter张量有grad，其中后3解码层54个tensor的grad全0；padding头2个tensor为None。原因不是“网络层被冻结”，而是返回stack的第0项送入动作头，loss对后3项的导数为0。后3层确实执行前向、消耗计算/训练dropout随机数，但不通过这条损失学习有效解码参数；权重衰减不能算有效任务梯度。本文没有擅自改为最后一层；若修正，必须视为新实现重新训练和对照，不能沿用旧成绩。

训练诊断保存每个参数裁剪前/后grad统计、一步参数差、AdamW的step/exp_avg/exp_avg_sq统计；全量参数形状与梯度标记见索引。它们是本次诊断值，不能替代原2000次更新的优化器历史。

## 7. 推理、反归一化与H2执行

推理加载checkpoint构造结构并严格加载model state；eval关闭dropout，inference_mode避免autograd。z固定0，不需要未来真实动作；环境状态9维和图像经相同预处理，每个预测得到20×7标准化动作。

$$
a^{\mathrm{raw}}_{t+k}=\hat{\tilde a}_{t+k}\odot\sigma_a+\mu_a,\qquad
u_{t+k}=\operatorname{clip}(a^{\mathrm{raw}}_{t+k},-1,1).
$$

逆标准化在当前实现中使用NumPy统计量，结果通常是float64；网络输出是float32。没有额外夹爪sigmoid或阈值0.5，物理开闭用最终夹爪分量的符号。

0号首次预测前两行真实数值：

```text
normalized[0]=[0.615688,-0.755972, 0.078902,0.347279,2.024359,0.427673,-0.562610]
raw/clip[0]  =[0.336044,-0.088140,-0.135476,0.010880,0.130972,0.051854,-0.909922]
normalized[1]=[0.882370,-0.787776,-0.079890,0.306059,1.871697,0.721817,-0.622448]
raw/clip[1]  =[0.405622,-0.092326,-0.215385,0.009973,0.121316,0.076256,-0.964960]
```

第19行raw夹爪约-1.034917，被裁剪为-1。归一化预测超1不必马上裁剪，必须先逆标准化；否则改变动作语义。

`t=0`预测→执行控制步1、2→读取新观测`t=2`重新预测，重复至100步。每个env.step内部仍更新相机，但当前动作块未执行完前不重新调用模型。被丢弃的18步不缓存在下一次执行，也无时间集成或投票。模型不是预测绝对末端位置，不把每行直接当成实际位移。

规则触发可以发生在块内；从下一控制步起即使块尚有ACT行，实际动作来源也改为hold_rule。规则接管后不再做模型前向，诊断不会把占位零块当模型输出。0号实际模型前向24次、11/75号各50次；75号最后一块预测后，控制步100改用规则。

## 8. 控制器、物理与保持规则

### 8.1 动作7维到实际执行

| 索引 | 最终归一化命令 | 控制器解释 |
| --- | --- | --- |
| 0—2 | `[-1,1]` | world位移增量分量，线性缩放至[-0.05,0.05]m |
| 3—5 | `[-1,1]` | world旋转轴角增量分量，缩放至[-0.5,0.5]rad |
| 6 | `[-1,1]` | 负张开、正闭合；不是以幅值直接指定夹持力 |

OSC按固定阻抗、位姿误差求操作空间力和力矩。实际实现支持解耦位置/旋转操作空间惯性；简写为：

$$
f^*=K_p(p_g-p)+K_d(\dot p_g-\dot p),\qquad
m^*=K_p e_R+K_d(\omega_g-\omega),
$$

$$
\tau=J^\top\begin{bmatrix}\Lambda_p f^*\\\Lambda_R m^*\end{bmatrix}
+\tau_{\mathrm{comp}}+\tau_{\mathrm{null}},\qquad
K_p=150,\quad K_d=2\sqrt{150}\approx24.49490.
$$

实际旋转误差由orientation_error函数求，不直接对四元数分量相减；补偿项和零空间项来自控制器。固定base情形速度项等价于目标静止的阻尼，通用代码还减基座速度。目标更新通常以achieved位姿为参考；保持激活时显式设置achieved，防止把反馈误差反复累积到旧目标。

每控制步0.05秒，当前robosuite内部步长0.002秒，执行25个物理子步，期间控制器继续更新力矩。动作缩放的0.05米不是保证每步实际走0.05米；惯性、PD、目标变化和碰撞共同决定运动。

### 8.2 夹爪内部状态

Panda有2个滑动关节，内部开闭目标$c$按实际源码更新：

$$
c^+=\operatorname{clip}\left(c+0.2\begin{bmatrix}-1\\1\end{bmatrix}\operatorname{sign}(u_6),-1,1\right).
$$

再由GRIP控制器映射到执行器目标。`+0.02`与`+1`同属闭合方向的同次增量，不表示前者只有2%力；正负反向可以撤销目标变化。实际$q_{g0},q_{g1}$不必立即跟上目标。开度代理$|q_{g0}-q_{g1}|$不是接触力，也不能单独证明夹住。

### 8.3 全物理状态的观测范围

本次新增physics日志读取：

| 量 | 形状 | 语义/去向 |
| --- | --- | --- |
| sim_time | 标量 | 0→约5秒 |
| qpos/qvel/qacc | 16 / 15 / 15 | 机器人＋夹爪＋自由物体状态；不是ACT输入 |
| ctrl | 9 | 最后一次物理子步的执行器控制量 |
| qfrc_actuator / qfrc_constraint | 各15 | 执行器与约束广义力，步边界快照 |
| controller.goal_pos/goal_ori | 3 / 3×3 | 当前目标位姿 |
| J_full / mass_matrix | 6×7 / 7×7 | 机器人操作空间雅可比/惯性 |
| controller.torques | 7 | 最后控制器计算的关节力矩；可与ctrl裁剪后值不同 |
| robot eef/cube position、xyzw quaternion | 3/4 | 观测位姿 |
| gripper_qpos/qvel/target | 2/2/目标数组 | 当前开度与累积目标 |
| contacts | 左右finger/pad×cube/table的8个bool | 精确几何ID映射后的步边界接触 |
| contacts_detail | 变长列表 | geom1/geom2、distance、world接触位置 |

OSC公式中的位置、速度与姿态以控制器自己的ref状态和更新时点为准，不能把步后观测位置直接代入来反推步初目标；本次没有保存每个内部子步的ref缓存，下面目标与力矩只作为真实输出快照。

0号第一控制步后实测：sim_time=0.05秒；goal_pos约[-0.085966,-0.004407,1.004270]；7维控制器力矩约[1.26134,-16.61953,1.16612,17.15563,-0.57552,0.67986,-1.45786]。这是最后一次子步控制器快照，不把它误说成0.05秒内恒定施加值。

### 8.4 保持规则

当cube世界中心高度超过桌面高度＋0.04m连续10步，保存当前末端$p^*,R^*$；下一步起替代ACT：

$$
\Delta p=p^*-p,\quad \Delta r=\operatorname{Log}(R^*R^{-1}),\quad
u_{0:6}=\operatorname{clip}(\operatorname{InverseScale}(\Delta p,\Delta r),-1,1),\quad u_6=1.
$$

默认位置/旋转gain均1。保持只固定机械臂末端目标，不锁定关节或物体，不保证双侧接触，不保证不滑落；即使物体掉落也不返回ACT。cube真值在这里构成额外控制信息，故整体应称ACT＋保持控制器。

## 9. 评价状态机与文件输出

### 9.1 原生判定与首次保持

当前桌面z=0.8m，原生成功以cube中心z>0.84m判断，不以末端高度、夹爪开度或接触标记判断。规则触发高度可配置，但不能悄悄改变原生指标。

令$y_s$为第$s$步原生成功，连续计数$c_s$：

$$
c_s=\begin{cases}c_{s-1}+1,&y_s=1\\0,&y_s=0.\end{cases}
$$

首次$c_s\ge10$时，确认步为$s$，回溯有效起点$s_0=s-9$；从$s_0$开始数到首次失败，后续重抓不覆盖该段。长度至少40步则首次保持2秒成功。有效起点若晚于61，即使到100步仍成功，也没有完整40步窗口。

| 输出指标 | 计算 | 限制 |
| --- | --- | --- |
| success_any | 任意$y_s=1$ | 短暂越线也计 |
| stable_native_success_10_steps | 最大连续长度≥10 | 与接触稳定不是同义 |
| success_final | $y_{100}$ | 最后成功不代表全程稳定 |
| first_success_step | 首个$y_s=1$ | 不要求确认 |
| first_lift_step / confirmation | $s_0$ / $s_0+9$ | 无确认时null |
| first_lift_hold_steps/seconds | 首次确认段长度 /20 | 确认10步包含在内 |
| first_lift_hold_success | 首段长度≥40 | 已完成2秒后的掉落不撤销 |
| hold_status | success / height_condition_lost / insufficient_window / no_confirmed_lift | success不代表最后仍成功 |
| peak_cube_height/step | 100步高度最大值 | 不是保持成功 |
| first_native_failure_after_success | 首次成功后原生失效步 | 可能发生在2秒指标已经完成后 |
| lift_latency | 观测到起点的均值/中位数/范围/秒数及观测数 | 失败不填100；与成功率一起解读 |

100轮汇总分母固定为全部计划初态，异常/缺失不删分母；worker异常数与未完成轮数分别报告。当前H2：抬升98轮、平均43.59184步、median42、范围34—90；平均仿真2.17959秒；首次保持94轮，4轮窗口不足、2轮无确认。

### 9.2 全部输出文件与依赖

| 文件/对象 | 主要内容 | 上游关系 |
| --- | --- | --- |
| 训练 `config.json` | 实际参数、源码、提交/工作区状态、有效pretrained | 冻结运行输入，不只看默认YAML |
| 训练 `checkpoint.pt` | model state、结构参数、统计量、相机/图像约定、50训练ID/20验证ID、seed/更新数、validation L1 | 模型＋归一化一体加载 |
| 训练 `performance.json` / stdout | 分段时间、实际/跳过更新、稀疏loss、验证L1、资源统计 | 训练循环，不是仿真成功率 |
| 单轮 `config.json` | 实际参数、模型/初态/划分SHA、源码快照、K/输入尺寸 | 可追溯真实代码 |
| 单轮 `steps.csv` | 动作来源、chunk_id/offset、动作7、时间、reward、原生成功/连续长度、步前后夹爪/高度、位置/距离 | 每次env.step后记录 |
| 单轮 `result.json` | 所有成功/时延/保持/峰值及规则目标字段 | 100步轨迹归约 |
| 单轮 `performance.json` | load/environment/preprocess/forward/rollout/GIF等时间及内存 | 诊断hooks会增开销，不作速度对照 |
| 单轮 `rollout.gif` | agentview帧序列 | 视频只用于观察，模型另用双相机 |
| 批量 `parameters.yaml/config.json` | 生效配置冻结、初态编号、来源 | worker使用冻结文件，不追随外部YAML修改 |
| 批量 `metrics.json/process_status.json` | 成功率、hold分类、lift_latency、完成/异常/日志位置 | 全计划分母 |
| 批量 `performance.json/grid_*.gif` | 吞吐/总耗时、每20轮4×5总览 | 墙钟不等仿真时间 |
| 可选 `hardware.csv`/profiler | 硬件/算子记录 | 本方案历史未启用 |
| `env.step`返回reward/done/info | reward由环境、终止/附加信息 | 当前评测循环固定步数，不以done重定义成功；info不作为模型输入，原CSV未保存全部info |
| 模型返回三项 | action_hat、is_pad_hat、[mu,logvar] | 推理后验两项为None，padding logit未消费 |
| 本次额外诊断 | 见第11节 | 不回写以上历史文件 |

## 10. 0/11/75号真实闭环对照

| 初态 | 模型前向次数 | 首次有效抬升 | 确认完成 | 规则首步 | 首段成功长度 | hold状态 | 最后成功 |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| 0 | 24 | 39 | 48 | 49 | 62步/3.10秒 | success | 是 |
| 11 | 50 | 无 | 无 | 无 | 0 | no_confirmed_lift | 否 |
| 75 | 50 | 90 | 99 | 100 | 11步/0.55秒 | insufficient_window | 是 |

0号第48步保存的保持目标位置约[-0.026371,0.025578,0.956663]，xyzw四元数[0.983546,0.172397,0.034717,-0.041363]；第49步起规则替代ACT。75号第99步保存位置约[-0.053396,0.059882,0.924559]，第100步才执行第一条规则动作。

### 预测与实际执行的差别

| 初态/预测前t | 前两行夹爪命令 | 首次预测闭合偏移 | 前两行竖直命令 | 首次预测向上偏移 |
| --- | --- | ---: | --- | ---: |
| 0 / 30 | +1,+1 | 0 | -0.07704,-0.00863 | 2 |
| 0 / 44 | +1,+1 | 0 | +1,+1 | 0 |
| 11 / 30 | -1,-1 | 4 | -0.25457,-0.23179 | 8 |
| 11 / 50 | -0.99708,-0.98553 | 4 | -0.20648,-0.17965 | 8 |
| 11 / 70 | -0.98463,-0.99451 | 7 | -0.18322,-0.15396 | 10 |
| 75 / 30 | -1,-1 | 5 | -0.23721,-0.23028 | 10 |
| 75 / 50 | +1,+1 | 0 | +0.02018,+0.10395 | 0 |
| 75 / 70 | +1,+1 | 0 | -0.06256,+0.02135 | 1 |

11号低位停滞时并非完整20步都不会闭合，而是闭合位于H2之外；接近状态未按预测隐含预期推进，重新规划继续推迟，且指头长时间碰桌、步末无方块接触。75号从47步开始双侧指垫接触，随后抬升前项小、反复，后段较大，直到90步才跨成功高度。两者对应“阶段切换延后”的不同位置，不能只用末端视觉到位推断有效抓取到位。

数据不能单独证明注意力、某个神经元或H是唯一原因；更长H可能执行闭合/更强抬升，也可能加剧偏位/碰桌。50条/H5后续已观察到保持窗口改善却新增失败，见[实验汇总](EXPERIMENT_SUMMARY.md)。本文不使用诊断3轮推断总体成功率。

## 11. 测量文件、复现与未记录边界

### 11.1 本次产物

根目录：`outputs/lift/act50_h2_dataflow_v1/`（被Git忽略）。相对于本文位置为[诊断目录](../../outputs/lift/act50_h2_dataflow_v1/)。

| 文件 | 内容/查询方式 |
| --- | --- |
| `provenance.json` | 权重/初态SHA、提交/工作区、Python/Torch/GPU、诊断seed和目的 |
| `collection_script.py` | 本次实际采集脚本快照，不按当前HEAD冒充历史版本 |
| `parameters.json` | 从H2冻结配置读取，只增加3初态筛选与诊断记录 |
| `model_inventory.json` | 209参数＋81buffer的名称、形状、dtype、统计、可训练标记和全部module类型 |
| `activations.jsonl` | 15个推理时刻的逐模块输入/输出及注意力展开统计，每行有context/name |
| `tensors/<context>/*.npy` | 选定小张量、顶层输入/输出、原生返回、逐头注意力完整值 |
| `observations/epXXXX_tYYY.npz` | 15个时刻的全部可得obs，含原始双相机与对象量 |
| `rollouts/episode_XXXX/predictions.jsonl` | 全部真实前向产生的完整动作块，而不只15个采样时刻 |
| `rollouts/episode_XXXX/physical_states.jsonl` | 300步步前/后物理/控制/接触快照 |
| `rollouts/episode_XXXX/diagnostics_metadata.json` | 几何名称/ID、坐标和记录口径 |
| `training/activations.jsonl` | 训练前向全部模块，含CVAE后验 |
| `training/tensors/...` | 诊断batch、输出、后验参数、注意力等完整小张量 |
| `training/summary.json` | 样本编号与原始值、loss、grad前后、参数差和优化器moment统计 |
| `sources/`、`artifact_manifest.json`、`audit_checks.json` | 模型/训练/数据源码快照、370项产物SHA清单、首层选择与梯度结构检查 |
| `equivalence.json`、`complete.json` | 300步与原实验一致、原checkpoint未变、诊断完成 |
| 本文与索引 | 静态合同＋精选实测＋完整参数/模块量目录 |

采样预测前时刻$t=0,30,44,50,70,88$；0号只采到0/30/44，因为随后已规则接管，不伪造不存在的ACT内部量；11和75各6个，共15个。所有控制步仍有physics与实际动作记录。

### 11.2 重新采集到新目录

先按README准备已有环境和资源，命令在仓库根目录执行。需要CUDA与可用GLFW显示；不为本文安装或升级依赖：

```bash
MUJOCO_GL=glfw ACT_PRETRAINED=0 python scripts/lift/tools/inspect_act_dataflow.py \
  --config outputs/lift/act_lift50_s42_h2_random100_v1/parameters.yaml \
  --output outputs/lift/act50_h2_dataflow_v2
```

工具拒绝已有目录，断言目标checkpoint身份；训练诊断不保存新权重，只更新内存副本。采样会同步CPU/GPU、显著增加开销，不能用于测速。原训练初始化曾用ImageNet，当前`ACT_PRETRAINED=0`只避免重新下载，随后加载完整训练权重。

查看某一量（不用仿真）：

```bash
python - <<'PY'
import json
from pathlib import Path
path = Path('outputs/lift/act50_h2_dataflow_v1/activations.jsonl')
for line in path.open():
    row = json.loads(line)
    if row['context'] == 'ep0011_t030' and row['name'].endswith('.Q'):
        print(row)
PY
```

### 11.3 不应由本文推断的内容

- 历史2000步的全部激活、每个batch、dropout掩码、AdamW动量与RNG状态没有保存，不能凭新诊断重建；本次训练样本不冒充历史batch。
- 掩码、残差、激活等按实际模块与公式展开；未逐元素打印所有conv中间值和千万权重。完整逐模块统计/参数清单可检索，完整大数组仅保留关键项。
- 注意力dropout前概率是捕获量的额外detached重算；不是训练那次实际逐头dropout掩码。原生MHA默认返回的平均权重另存，不将其当逐头矩阵。
- 物理数据仅控制步边界，未记录25个子步中每一次接触/solver迭代/所有约束矩阵；广义力快照不等于每个接触的完整受力历史。
- hooks不替换输出，3轮轨迹已逐项一致；这只验证该3初态和当前数值配置，不是任意硬件逐位一致证明。
- 程序中的评测真值、保持专家规则、padding未训练头、实际首层解码选择必须保留说明，不能用标准ACT示意图掩盖实现差异。

### 11.4 实现来源

- 数据/统计：[prepare_lift_splits.py](../../src/mlpj/lift/data/prepare_lift_splits.py)、[cache_lift_data.py](../../src/mlpj/lift/data/cache_lift_data.py)。
- 训练/样本：[train_act_lift.py](../../src/mlpj/lift/train/train_act_lift.py)。
- 模型：[detr_vae.py](../../third_party/lift/act_lift/detr/models/detr_vae.py)、[transformer.py](../../third_party/lift/act_lift/detr/models/transformer.py)、[backbone.py](../../third_party/lift/act_lift/detr/models/backbone.py)、[position_encoding.py](../../third_party/lift/act_lift/detr/models/position_encoding.py)。
- 推理：[eval_act_one.py](../../src/mlpj/lift/eval/eval_act_one.py)、[lift_protocol.py](../../src/mlpj/lift/eval/lift_protocol.py)、[run_act_validation.py](../../src/mlpj/lift/eval/run_act_validation.py)。
- 新采样工具：[inspect_act_dataflow.py](../../src/mlpj/lift/tools/inspect_act_dataflow.py)；控制器来源是已安装robosuite 1.5.1的OSC_POSE、PandaGripper、GRIP与MuJoCo实现。

本次未改动训练/推理生产逻辑、未覆盖模型/原实验、未commit/push/发布。
