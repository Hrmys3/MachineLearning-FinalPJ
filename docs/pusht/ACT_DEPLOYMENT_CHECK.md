# ACT训练端与部署端离线数值对照

## 运行方法与范围

入口为`scripts/pusht/checks/check_act_deployment.py`。在满足Push-T模型环境要求、已注册mlpj且有对应训练产物的环境中，从仓库根目录运行；每次使用新的输出目录和实时空闲GPU：

示例使用[短训练](RUN.md#分步训练-push-t)的输出，请先设置[策略 GPU UUID](RUN.md#选择解释器和-gpu)。

```bash
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
python scripts/pusht/checks/check_act_deployment.py \
  --checkpoint-dir outputs/pusht/act_smoke_new \
  --gpu-uuid "${POLICY_GPU_UUID:?}" \
  --output outputs/pusht/checks/act_deployment_new
```

默认episode0的12、179、358帧，时间集成关闭，每帧重置适配器计数；对应直接预测50步动作块的第一项。路径A使用项目Dataset、ACTPolicy及训练统计量；路径B独立从HDF5构建singular字段/color图像的运行时观测，调用固定XPolicyLab的真实`policy.ACT.model.Model`及其update_obs/get_action。两者加载同一 `policy_last.ckpt`，按[训练记录](DATA_AND_ACT.md#decoder末层输出修复)分别配置相同的 Decoder 输出层。可用 `--decoder-output-layer -1` 要求末层，核对 `protocol.json` 中的 `decoder_output_layer`。

脚本验证checkpoint SHA256、统计量重算、数据SHA256、训练源码SHA256及XPolicyLab版本；比较模型输入、完整(1,50,14)预测块、反归一化和左6/夹爪1/右6/夹爪1拆包。保存protocol.json、源码、逐帧NPZ、result.json和GPU前置快照。当前入口要求当前数据组件源码与该次训练冻结值相符；有意修改预处理后应先另建训练/验证协议，不能略过校验继续引用旧结果。

严格对照在检查进程内显式设置cudnn.allow_tf32=False和cuda.matmul.allow_tf32=False，使用rtol=1e-5、atol=1e-6；这不是对所有其他进程或正式训练环境的全局修改。每次GPU运行前内部再查UUID、显存低于10MiB且利用率为0%。
