# 真实ACT与EvalEnv联通及有界短回合

## 运行入口

[服务入口](../../scripts/pusht/checks/serve_act_policy.py)解析参数，[服务实现](../../src/mlpj/pusht/policy_server.py)核对训练记录、绑定所选权重并处理动作请求。新服务目录的 `server_source.py` 保存入口，另有 `policy_server.py` 和 `decoder.py` 保存实现与输出层约束。诊断和正式评测共用该服务。fixed92 使用[独立服务](../../experiments/pusht/fixed_layout92_act_v1/server.py)。

策略端`scripts/pusht/checks/serve_act_policy.py`使用固定XPolicyLab真实Model和PolicyServer，读取本机诊断checkpoint与统计量；仿真端`scripts/pusht/checks/check_act_eval_link.py`加载官方push_T/arx_x5布局0，默认通过原生EvalEnv发送一次观测并执行一次返回动作；可显式增加到最多51次。保留原假策略入口，互不替代。

客户端从`configs/pusht/eval_protocol_v1.yaml`读取覆盖阈值和连续动作数，启动前核对T与目标垫资产SHA256。每步`step_events.jsonl`和`result.json`保存动作后T/目标位姿、目标垫覆盖率、相对初始高度、连续达标数及原生终止标志；汇总记录首次达标、首次连续达标、最大/最终覆盖率。此检查只用布局0和最多51动作，不形成正式布局成功率。

两个终端均从仓库根目录执行。终端A使用已满足ACT/WebSocket服务端依赖的Python，终端B使用已满足Isaac/RoboDojo依赖的Python。先实时检查GPU，分别选两张空闲卡；独立脚本会再次守卫UUID、显存低于10MiB及利用率0。输出目录须不存在。

策略服务按[训练记录](DATA_AND_ACT.md#decoder末层输出修复)选择 Decoder 输出层，可用 `--decoder-output-layer -1` 明确要求末层。`protocol.json` 的 `decoder_output_layer` 记录实际使用的层。

正式训练权重的单动作联通可在服务端显式传`--checkpoint best`及对应`--checkpoint-dir outputs/pusht/train/train20_v1`或`train50_v1`；客户端同时传相同训练目录、`--checkpoint best`和服务生成的`--server-protocol <SERVER_OUTPUT>/protocol.json`，以核对权重文件名、权重及统计量SHA256。旧诊断命令未传这组绑定参数时保持原有行为。每组对照用新的服务端与客户端输出目录，并在换模型前停止前一个服务。

按[设备选择](RUN.md#选择解释器和-gpu)在对应终端中设置变量。等待终端 A 写入 `port.json` 后再执行终端 B 的命令。示例使用[短训练](RUN.md#分步训练-push-t)输出的 `outputs/pusht/act_smoke_new`。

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

## 跨动作块运行协议

复用上述命令和独立的新输出目录，策略端追加`--max-actions 51`，仿真端追加`--steps 51`，两端的动作预算应一致。仍须分别核验空闲GPU，仿真结束后主动关闭策略服务。脚本保留默认单动作模式。

固定布局0、seed0、关闭时间集成、chunk50，每次观测后只执行一个14维动作；保持25Hz、每个动作10次dt=.004的原生物理步。预算51个动作，即2.04秒仿真时间。第1和51次请求应实际运行网络；中间49次从首个预测块取缓存动作。每次仍更新观测，但缓存阶段不会重新使用这些观测生成预测。

服务端通过内部DETRVAE前向钩子记录实际调用次数与输入哈希，逐次核对返回值等于反归一化后的缓存槽位；客户端记录逐步观测、状态、动作、夹爪裁剪与映射、原生控制插值和物理步数。保留第1、49、50、51步前后三路PNG、最终三路PNG及头部视频。视频含初始帧，因此51步对应52帧；25fps文件时长2.08秒，物理推进仍为2.04秒。视频帧率不代表墙钟实时性。

如环境原生终止则提前停止，保留已执行数量，不能跳过终止条件强行凑齐51步。未完成的预算使本次完整51步诊断不通过。此模式仍不支持正式批量评测。
