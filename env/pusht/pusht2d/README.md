# 二维 PushT 环境要求与版本记录

用途：LeRobot原生ACT＋gym-pusht二维任务。此环境由已有三维环境克隆，移除副本中的Isaac Sim、Isaac Lab及CuRobo后补充依赖；不用于运行X5或Lift。原环境不修改。数据、训练和评测路线见[二维实验路线](../../../docs/pusht/PUSHT_2D_ROADMAP.md)。

## 软件组合

| 组件 | 固定版本 |
| --- | --- |
| Python | 3.11.17 |
| PyTorch / torchvision | 2.7.0 / 0.22.0，复用CUDA12.6构建 |
| NumPy | 1.26.0 |
| LeRobot | 0.3.3 |
| gym-pusht / Gymnasium | 0.1.6 / 0.29.1 |
| Pymunk / Pygame | 6.11.1 / 2.6.1 |
| datasets / PyArrow | 3.6.0 / 20.0.0 |
| TorchCodec / PyAV | 0.3.0 / 15.1.0 |
| FFmpeg | 系统6.1.1，共享库支持 |
| packaging | 24.2 |

运行平台为Linux x86_64、Ubuntu24.04.5、NVIDIA驱动570.86.10。训练与本次模型检查要求空闲CUDA设备；二维仿真与视频解码使用CPU。无窗口仿真采用SDL dummy后端，不需要Isaac/Vulkan/WebRTC。GPU空闲是运行时条件，不固定使用某个历史卡号。

## 约束与边界

[constraints.txt](constraints.txt)固定核心兼容选择，[resolved-additions.txt](resolved-additions.txt)记录模拟解析后新增/变更包的精确版本。最终本机全部版本快照另存installed-versions.txt。它们基于克隆环境，不是已验证的空白机器完整安装锁文件；二进制下载来源与哈希保留在输出目录的安装报告中。

现有Isaac依赖的packaging23.0与LeRobot的packaging>=24.2冲突，因此不能把本组合安装回原三维环境。相对原环境，Gymnasium1.2.1改为0.29.1、packaging23.0改为24.2、protobuf7.36.2改为6.33.6。Python、Torch、torchvision和NumPy保持原版本。

gym-pusht0.1.6声明opencv-python依赖，而LeRobot0.3.3声明opencv-python-headless依赖；两分发均固定4.11.0.86，共享cv2命名空间。这不是完全独立的两份模块，不能单独升级或卸载其中一个后假设另一份仍正常；任何变化后需重新检查OpenCV与无窗口环境。

LeRobot0.3.3的ACT默认Decoder层数为1，观测历史仅支持1帧；不能与作者自写7层ACT混淆。正式训练配置仍须独立冻结。本环境验收不下载ImageNet权重、不加载真实示范、不运行正式训练，也不提供任务成功率结论。

## 验收入口

在实际激活的二维Python环境中，从仓库根目录执行；输出目录必须是新路径：

```bash
python scripts/pusht/checks/pusht2d/check_environment.py \
  --output outputs/pusht/pusht2d/checks/environment_new
```

入口会预检并隔离一张空闲GPU；检查二维重置、随机性控制、RGB、动作响应、FFmpeg编码、TorchCodec CPU解码、OpenCV图像读取，以及合成batch2的原生ACT前向、有限梯度和二维推理输出。禁用预训练权重下载，使用固定随机种子与离线模式。它不覆盖真实数据统计、训练损失收敛、batch64显存或500回合评测。

2026-12-04验收通过，摘要见[validation-summary.json](validation-summary.json)：固定种子重置一致、96×96 RGB、11帧视频解码、原生ACT合成batch2前向/反向及100步二维动作块均通过，CUDA峰值allocated约428.43MiB。原生训练与评测入口的--help导入通过；不是正式训练、batch64容量或任务成功率验收。

克隆曾带入packaging、setuptools和wheel的重复元数据；已仅在副本中归档旧记录并重装packaging24.2、setuptools81.0.0、wheel0.45.1，最终无重复分发，pip check通过。Conda原生记录可能与后续pip调整不同，当前Python实际安装版本以installed-versions.txt及pip元数据为准，不用conda导出代替pip锁定。原三维环境安装前后pip freeze一致且pip check通过。

安装报告、下载来源/哈希、清理与修复日志保存在 `outputs/pusht/pusht2d/environment_setup_v1/`；环境验收产物位于 `outputs/pusht/pusht2d/checks/environment_v1/`。未验证空白机器完整安装，未下载真实示范或预训练模型。
