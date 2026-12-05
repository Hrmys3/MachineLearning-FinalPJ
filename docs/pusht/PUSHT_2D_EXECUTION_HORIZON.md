# decoder7 执行长度对照

冻结20k decoder7 last，保持预测100步、10Hz、每轮300步、coverage>0.95、训练图像统计及关闭时间集成。只改变实际执行长度8/16/32。所有组使用开发初态800000—800099，不是独立测试集。

独立入口保留原训练配置与源码签名校验；加载后修改策略动作队列长度，并单独记录实际推理协议。每次启动检查真实环境图像的100步预测及8/16/32队列截取、补充时机。每轮保存动作、覆盖率、结果和完整视频；拒绝已有输出目录。

在已配置的二维PushT环境、仓库根目录运行：

```bash
python scripts/pusht/tools/pusht2d/eval_execution_horizon.py \
  --config configs/pusht/pusht2d/decoder7_20k_v1.json \
  --checkpoint outputs/pusht/pusht2d/train/decoder7_20k_v1/last.pt \
  --checkpoint-sha256 e274626b02f8779811f4894c18753ec1bdbeedb1104832c3dc56c15c541c4ce4 \
  --execution-steps 8 --seeds $(seq 800000 800099) \
  --output outputs/pusht/pusht2d/eval/decoder7_last_exec8_dev100_v1
```

32步组同时将execution-steps和输出目录中的exec8改为32和exec32。16步复用decoder7_last_dev100_v1；新入口16步在800000/800003回归，动作逐值一致，覆盖率1e-12容差一致。默认沿用原空闲GPU守卫；显式`--gpu-uuid <UUID>`允许最多32MiB图形占用，要求零利用率且没有计算进程，启动记录保留；不构成GPU资源锁。

```bash
python scripts/pusht/tools/pusht2d/summarize_execution_horizon.py \
  --eval8 outputs/pusht/pusht2d/eval/decoder7_last_exec8_dev100_v1 \
  --eval16 outputs/pusht/pusht2d/eval/decoder7_last_dev100_v1 \
  --eval32 outputs/pusht/pusht2d/eval/decoder7_last_exec32_dev100_v1 \
  --output outputs/pusht/pusht2d/analysis/decoder7_execution_horizon_v1
```

汇总核验模型哈希、初态顺序、回合完整性及视频解码帧数。报告成功率/Wilson区间、平均最大/最终覆盖、达到80%覆盖后的20个百分点退化、动作裁剪及逐初态配对成败。异常保留在100轮分母。单训练种子开发结果不能证明普遍最优执行长度。
