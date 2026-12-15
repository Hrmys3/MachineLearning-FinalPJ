# 真实ACT与EvalEnv联通及有界短回合

## 运行入口

[服务入口](../../scripts/pusht/checks/serve_act_policy.py)解析参数，[服务实现](../../src/mlpj/pusht/policy_server.py)核对训练记录、绑定所选权重并处理动作请求。新服务目录的 `server_source.py` 保存入口，另有 `policy_server.py` 和 `decoder.py` 保存实现与输出层约束。诊断和正式评测共用该服务。fixed92 使用[独立服务](../../experiments/pusht/fixed_layout92_act_v1/server.py)。

策略端`scripts/pusht/checks/serve_act_policy.py`使用固定XPolicyLab真实Model和PolicyServer，读取本机诊断checkpoint与统计量；仿真端`scripts/pusht/checks/check_act_eval_link.py`加载官方push_T/arx_x5布局0，默认通过原生EvalEnv发送一次观测并执行一次返回动作；可显式增加到最多51次。保留原假策略入口，互不替代。

客户端从`configs/pusht/eval_protocol_v1.yaml`读取覆盖阈值和连续动作数，启动前核对T与目标垫资产SHA256。每步`step_events.jsonl`和`result.json`保存动作后T/目标位姿、目标垫覆盖率、相对初始高度、连续达标数及原生终止标志；汇总记录首次达标、首次连续达标、最大/最终覆盖率。此检查只用布局0和最多51动作，不形成正式布局成功率。

两个终端均从仓库根目录执行。终端A使用已满足ACT/WebSocket服务端依赖的Python，终端B使用已满足Isaac/RoboDojo依赖的Python。先实时检查GPU，分别选两张空闲卡；独立脚本会再次守卫UUID、显存低于10MiB及利用率0。输出目录须不存在。

策略服务按[训练记录](DATA_AND_ACT.md#decoder末层输出修复)选择 Decoder 输出层，可用 `--decoder-output-layer -1` 明确要求末层。`protocol.json` 的 `decoder_output_layer` 记录实际使用的层。

正式训练权重的单动作联通可在服务端显式传`--checkpoint best`及对应`--checkpoint-dir outputs/pusht/train/train20_v1`或`train50_v1`；客户端同时传相同训练目录、`--checkpoint best`和服务生成的`--server-protocol <SERVER_OUTPUT>/protocol.json`，以核对权重文件名、权重及统计量SHA256。旧诊断命令未传这组绑定参数时保持原有行为。每组对照用新的服务端与客户端输出目录，并在换模型前停止前一个服务。

按[设备选择](../../README.md#选择解释器和-gpu)在对应终端中设置变量。等待终端 A 写入 `port.json` 后再执行终端 B 的命令。示例使用[短训练](../../README.md#分步训练-push-t)输出的 `outputs/pusht/act_smoke_new`。

```bash
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
# 终端A：只监听127.0.0.1，启动后从port.json读取端口
python scripts/pusht/checks/serve_act_policy.py \
  --checkpoint-dir outputs/pusht/act_smoke_new \
  --gpu-uuid "${POLICY_GPU_UUID:?}" --output outputs/pusht/checks/act_link_server_new

# 终端B：使用另一张空闲卡，保留物理CUDA/Vulkan编号，勿设置CUDA_VISIBLE_DEVICES
PORT=$(python -c 'import json, urllib.parse; print(urllib.parse.urlsplit(json.load(open("outputs/pusht/checks/act_link_server_new/port.json"))["url"]).port)')
python scripts/pusht/checks/check_act_eval_link.py \
  --device-id "${SIM_GPU_INDEX:?}" --gpu-uuid "${SIM_GPU_UUID:?}" \
  --port "${PORT:?}" --output outputs/pusht/checks/act_link_client_new
```

仿真进程结束后，在终端A按Ctrl+C关闭服务并写出服务结果，再检查两张卡释放。服务默认仅接受一次取动作请求，使用`--max-actions`可增加到最多51次，超出上限会被拒绝；不支持直接作为正式批量评测服务。运行期间的状态、图像、预测均只写入本机输出目录。

两端均显式禁用cudnn/matmul TF32，策略端关闭时间集成并从首个预测动作开始。仿真保持CPU物理、显式CUDA规划/相机、dt=.004、25Hz、原生夹爪0到1裁剪与行程映射、关节插值。没有额外动作缩放、臂目标裁剪或专家接管。

## 2026-11-19单动作证据

完整产物在`outputs/pusht/checks/act_eval_20261119_v1/`，小型记录见[summary.json](../../experiments/pusht/act_eval_link_20261119/summary.json)。运行代码基础6538def，两个检查脚本当时未提交，实际执行源码、启动命令和超时/收尾监督源码保存在该目录。模型last SHA256为`a00e0b85b1c054f5ac7bdc254263e754503d0a04bfea84cfde32eddb1b0cb726`，统计量仅来自episode0。

- 策略服务复用Python3.10.22、torch2.4.1+cu121、torchvision0.19.1+cu121、websockets16.1.1；无需安装或升级。训练产物来自torch2.7.0+cu126环境，本次实际加载和GPU推理通过，但未做两个PyTorch版本的逐值数值对照。
- 策略使用物理GPU6、仿真使用GPU3，启动前两卡及各进程内部均重新检查空闲。两个进程退出码均0、各自及总审计ok:true，结束两卡均2MiB/0%。没有结束或操作其他用户进程。
- reset、update_obs、get_action各1次。服务端收到的三路480×640×3 uint8图像逐像素SHA256与客户端发送相同，状态字段逐值相同；服务端预测与客户端收到的四个动作字段逐值相同，维度6+1+6+1。
- 实际调用EvalEnv.take_action一次，记录原生控制队列长度10和sim_step调用10次，物理dt=.004，总计0.04秒。左右臂最大实测关节变化分别0.0184140、0.1997251rad；右臂目标最大变化1.8889253rad，单个控制周期没有到达该目标，不能把通信通过写成目标精确跟踪。
- 左/右夹爪原始输出0.9994833、0.00469235，本次均未触发0到1裁剪；米制主关节目标0.04397210、-0.00974661与捕获的原生末控制目标一致。负米制值在本机原生行程范围内，不是归一化夹爪越界。此前离线出现的负归一化预测没有在本次在线帧触发，因此仍未在线覆盖越界裁剪情形。
- T物体位置和姿态保持记录值，位移0；头部前后PNG目视确认右臂移动且场景正常。保存三路执行前/后共6张PNG、真实机器人/物体状态、预测、夹爪映射、原生插值首末项和有效配置。未采接触力，不能据位移0断言没有接触。
- 服务端单次推理计时约0.488秒，客户端get_action往返约0.491秒，包含首请求开销；不是持续推理吞吐或25Hz实时性证据。服务端PyTorch峰值约641.95MiB，不是总显存。日志无[Error]/Traceback，保留已有无显示、材质引用和预训练参数弃用警告。

## 跨动作块运行协议

复用上述命令和独立的新输出目录，策略端追加`--max-actions 51`，仿真端追加`--steps 51`，两端的动作预算应一致。仍须分别核验空闲GPU，仿真结束后主动关闭策略服务。脚本保留默认单动作模式。

固定布局0、seed0、关闭时间集成、chunk50，每次观测后只执行一个14维动作；保持25Hz、每个动作10次dt=.004的原生物理步。预算51个动作，即2.04秒仿真时间。第1和51次请求应实际运行网络；中间49次从首个预测块取缓存动作。每次仍更新观测，但缓存阶段不会重新使用这些观测生成预测。

服务端通过内部DETRVAE前向钩子记录实际调用次数与输入哈希，逐次核对返回值等于反归一化后的缓存槽位；客户端记录逐步观测、状态、动作、夹爪裁剪与映射、原生控制插值和物理步数。保留第1、49、50、51步前后三路PNG、最终三路PNG及头部视频。视频含初始帧，因此51步对应52帧；25fps文件时长2.08秒，物理推进仍为2.04秒。视频帧率不代表墙钟实时性。

如环境原生终止则提前停止，保留已执行数量，不能跳过终止条件强行凑齐51步。未完成的预算使本次完整51步诊断不通过。此模式仍不支持正式批量评测。

## 2026-11-19跨动作块结果

完整产物位于`outputs/pusht/checks/act_rollout_20261119_v2/`，小型记录见[实验说明](../../experiments/pusht/act_rollout_20261119/README.md)和[summary.json](../../experiments/pusht/act_rollout_20261119/summary.json)。基础提交b2b9041，执行源码与未提交差异已冻结，checkpoint沿用上述同一SHA256，未重新训练。

- 两端及总审计通过，reset1次、观测与动作各51次，51/51完成。三路图像哈希、状态和预测双端完全一致，全部返回动作与对应缓存槽位反归一化值误差0。实际网络前向恰为2次，位于请求1、51；第二次使用第51次更新的观测，其图像和状态输入哈希均与第一次不同。
- 原生控制序列每次长度10，实际sim_step总计510次、2.04秒。没有改变原生终止判定，结束原因为动作预算，native_end_flag=false。原生success字段运行中初始为True，必须结合end_flag才可解释为任务成功；本次native_task_success=false，T位置与姿态未变。
- 第37次右夹爪原始输出-0.001069881，原生裁剪为0，米制主关节目标-0.01，与实际控制命令相同；其余101个左右夹爪值未裁剪。51次映射全部验证通过，本次覆盖了在线越界裁剪。
- 头部视频52帧（初始帧加51个动作后帧）、25fps，播放2.08秒；物理动作时间仍为2.04秒。保存块边界前三路图片和逐步状态/控制命令；头部初始、50步后及最终帧目视场景正常、右臂移动。未采接触力，不据T位移0推断没有接触。
- 两端退出码均0，日志无[Error]/Traceback；策略PyTorch峰值641.95MiB，结束GPU3/6均2MiB/0%。未安装依赖、修改上游或使用其他用户GPU进程。首轮v1因漏调run_reward导致执行前错误终止，完成0/51；已保留失败证据。补齐与原生run_eval相同的奖励条件注册后重跑v2，没有放宽成功条件。v2初次汇总审计的事件字段名错误也已保留，再通过CPU审计修正，没有重复仿真。

## 验收边界与下一步

这仍是20次更新诊断模型在官方布局0的短回合，不是示范初态回放、600步评测或推动成功率。两条训练示范与布局0不能直接视为匹配初态；关闭时间集成后51次动作仅含2次真正反馈推理。正式 train20/train50 的数据、valid20 选模与完整开发回合分别见[训练记录](DATA_AND_ACT.md)和[评测协议](EVAL_PROTOCOL.md)。
