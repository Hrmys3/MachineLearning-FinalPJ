# ACT50/H2 参数、缓冲区与逐模块张量索引

本文是[完整数据流](ACT50_H2_DATAFLOW.md)的机器记录附录。统计采集于2026-12-04；它不替代主文中的计算关系。原始值在 `outputs/lift/act50_h2_dataflow_v1/`，不会把千万元素排成正文。

参数表列全部209个parameter；buffer表列全部81项。梯度与更新来自训练权重副本的一步新AdamW诊断，非历史优化器状态。`None`表示无grad；数值0表示有grad张量但全0，两者不能混用。

## 1. 全部参数

| 参数名称 | 形状 | 标量数 | requires_grad | 本次grad L2（裁剪前） | 本次一步更新L2 |
| --- | --- | ---: | --- | ---: | ---: |
| `transformer.encoder.layers.0.self_attn.in_proj_weight` | 768×256 | 196608 | True | 0.154865 | 0.0441158 |
| `transformer.encoder.layers.0.self_attn.in_proj_bias` | 768 | 768 | True | 0.0263803 | 0.00225867 |
| `transformer.encoder.layers.0.self_attn.out_proj.weight` | 256×256 | 65536 | True | 0.0946211 | 0.0255261 |
| `transformer.encoder.layers.0.self_attn.out_proj.bias` | 256 | 256 | True | 0.0269798 | 0.00159937 |
| `transformer.encoder.layers.0.linear1.weight` | 1024×256 | 262144 | True | 0.13203 | 0.0509455 |
| `transformer.encoder.layers.0.linear1.bias` | 1024 | 1024 | True | 0.0093526 | 0.00318896 |
| `transformer.encoder.layers.0.linear2.weight` | 256×1024 | 262144 | True | 0.137429 | 0.0508477 |
| `transformer.encoder.layers.0.linear2.bias` | 256 | 256 | True | 0.0119542 | 0.00159889 |
| `transformer.encoder.layers.0.norm1.weight` | 256 | 256 | True | 0.0126934 | 0.00159909 |
| `transformer.encoder.layers.0.norm1.bias` | 256 | 256 | True | 0.0149255 | 0.00159916 |
| `transformer.encoder.layers.0.norm2.weight` | 256 | 256 | True | 0.0121132 | 0.00159852 |
| `transformer.encoder.layers.0.norm2.bias` | 256 | 256 | True | 0.0146043 | 0.00159858 |
| `transformer.encoder.layers.1.self_attn.in_proj_weight` | 768×256 | 196608 | True | 0.164664 | 0.0441633 |
| `transformer.encoder.layers.1.self_attn.in_proj_bias` | 768 | 768 | True | 0.0119001 | 0.00225575 |
| `transformer.encoder.layers.1.self_attn.out_proj.weight` | 256×256 | 65536 | True | 0.0943514 | 0.0255332 |
| `transformer.encoder.layers.1.self_attn.out_proj.bias` | 256 | 256 | True | 0.0105978 | 0.00159803 |
| `transformer.encoder.layers.1.linear1.weight` | 1024×256 | 262144 | True | 0.112401 | 0.050851 |
| `transformer.encoder.layers.1.linear1.bias` | 1024 | 1024 | True | 0.0080551 | 0.00318647 |
| `transformer.encoder.layers.1.linear2.weight` | 256×1024 | 262144 | True | 0.127192 | 0.05074 |
| `transformer.encoder.layers.1.linear2.bias` | 256 | 256 | True | 0.0104372 | 0.00159592 |
| `transformer.encoder.layers.1.norm1.weight` | 256 | 256 | True | 0.0112769 | 0.00159877 |
| `transformer.encoder.layers.1.norm1.bias` | 256 | 256 | True | 0.012895 | 0.0015992 |
| `transformer.encoder.layers.1.norm2.weight` | 256 | 256 | True | 0.0113551 | 0.00159831 |
| `transformer.encoder.layers.1.norm2.bias` | 256 | 256 | True | 0.0136656 | 0.00159904 |
| `transformer.encoder.layers.2.self_attn.in_proj_weight` | 768×256 | 196608 | True | 0.15028 | 0.0440242 |
| `transformer.encoder.layers.2.self_attn.in_proj_bias` | 768 | 768 | True | 0.011999 | 0.00224718 |
| `transformer.encoder.layers.2.self_attn.out_proj.weight` | 256×256 | 65536 | True | 0.105882 | 0.0255383 |
| `transformer.encoder.layers.2.self_attn.out_proj.bias` | 256 | 256 | True | 0.00982133 | 0.00159832 |
| `transformer.encoder.layers.2.linear1.weight` | 1024×256 | 262144 | True | 0.1182 | 0.0506175 |
| `transformer.encoder.layers.2.linear1.bias` | 1024 | 1024 | True | 0.00842395 | 0.00317518 |
| `transformer.encoder.layers.2.linear2.weight` | 256×1024 | 262144 | True | 0.133777 | 0.0504696 |
| `transformer.encoder.layers.2.linear2.bias` | 256 | 256 | True | 0.0101935 | 0.00159746 |
| `transformer.encoder.layers.2.norm1.weight` | 256 | 256 | True | 0.0119007 | 0.00159851 |
| `transformer.encoder.layers.2.norm1.bias` | 256 | 256 | True | 0.0136224 | 0.00159839 |
| `transformer.encoder.layers.2.norm2.weight` | 256 | 256 | True | 0.0121168 | 0.00159919 |
| `transformer.encoder.layers.2.norm2.bias` | 256 | 256 | True | 0.0139374 | 0.00159921 |
| `transformer.encoder.layers.3.self_attn.in_proj_weight` | 768×256 | 196608 | True | 0.154346 | 0.043819 |
| `transformer.encoder.layers.3.self_attn.in_proj_bias` | 768 | 768 | True | 0.0118596 | 0.00224481 |
| `transformer.encoder.layers.3.self_attn.out_proj.weight` | 256×256 | 65536 | True | 0.10308 | 0.02554 |
| `transformer.encoder.layers.3.self_attn.out_proj.bias` | 256 | 256 | True | 0.0107224 | 0.00159913 |
| `transformer.encoder.layers.3.linear1.weight` | 1024×256 | 262144 | True | 0.125626 | 0.0507679 |
| `transformer.encoder.layers.3.linear1.bias` | 1024 | 1024 | True | 0.00857419 | 0.00318191 |
| `transformer.encoder.layers.3.linear2.weight` | 256×1024 | 262144 | True | 0.147023 | 0.0506219 |
| `transformer.encoder.layers.3.linear2.bias` | 256 | 256 | True | 0.0100933 | 0.00159835 |
| `transformer.encoder.layers.3.norm1.weight` | 256 | 256 | True | 0.0135024 | 0.0015991 |
| `transformer.encoder.layers.3.norm1.bias` | 256 | 256 | True | 0.0142849 | 0.00159933 |
| `transformer.encoder.layers.3.norm2.weight` | 256 | 256 | True | 0.0145661 | 0.00159911 |
| `transformer.encoder.layers.3.norm2.bias` | 256 | 256 | True | 0.0146759 | 0.0015994 |
| `transformer.decoder.layers.0.self_attn.in_proj_weight` | 768×256 | 196608 | True | 0.00175012 | 0.0336554 |
| `transformer.decoder.layers.0.self_attn.in_proj_bias` | 768 | 768 | True | 1.28186 | 0.00218283 |
| `transformer.decoder.layers.0.self_attn.out_proj.weight` | 256×256 | 65536 | True | 0.0532396 | 0.0252368 |
| `transformer.decoder.layers.0.self_attn.out_proj.bias` | 256 | 256 | True | 1.73528 | 0.00159999 |
| `transformer.decoder.layers.0.multihead_attn.in_proj_weight` | 768×256 | 196608 | True | 0.264246 | 0.044146 |
| `transformer.decoder.layers.0.multihead_attn.in_proj_bias` | 768 | 768 | True | 0.0167315 | 0.00225833 |
| `transformer.decoder.layers.0.multihead_attn.out_proj.weight` | 256×256 | 65536 | True | 0.216291 | 0.0255654 |
| `transformer.decoder.layers.0.multihead_attn.out_proj.bias` | 256 | 256 | True | 0.0133349 | 0.00159708 |
| `transformer.decoder.layers.0.linear1.weight` | 1024×256 | 262144 | True | 0.350513 | 0.047675 |
| `transformer.decoder.layers.0.linear1.bias` | 1024 | 1024 | True | 0.0227514 | 0.0029926 |
| `transformer.decoder.layers.0.linear2.weight` | 256×1024 | 262144 | True | 0.252251 | 0.0472521 |
| `transformer.decoder.layers.0.linear2.bias` | 256 | 256 | True | 0.0386938 | 0.00159964 |
| `transformer.decoder.layers.0.norm1.weight` | 256 | 256 | True | 0.00836798 | 0.00159332 |
| `transformer.decoder.layers.0.norm1.bias` | 256 | 256 | True | 0.0138594 | 0.00159878 |
| `transformer.decoder.layers.0.norm2.weight` | 256 | 256 | True | 0.0215516 | 0.00159944 |
| `transformer.decoder.layers.0.norm2.bias` | 256 | 256 | True | 0.0267324 | 0.00159915 |
| `transformer.decoder.layers.0.norm3.weight` | 256 | 256 | True | 0.0449086 | 0.00159952 |
| `transformer.decoder.layers.0.norm3.bias` | 256 | 256 | True | 0.0538405 | 0.00159975 |
| `transformer.decoder.layers.1.self_attn.in_proj_weight` | 768×256 | 196608 | True | 0 | 0 |
| `transformer.decoder.layers.1.self_attn.in_proj_bias` | 768 | 768 | True | 0 | 0 |
| `transformer.decoder.layers.1.self_attn.out_proj.weight` | 256×256 | 65536 | True | 0 | 0 |
| `transformer.decoder.layers.1.self_attn.out_proj.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.1.multihead_attn.in_proj_weight` | 768×256 | 196608 | True | 0 | 0 |
| `transformer.decoder.layers.1.multihead_attn.in_proj_bias` | 768 | 768 | True | 0 | 0 |
| `transformer.decoder.layers.1.multihead_attn.out_proj.weight` | 256×256 | 65536 | True | 0 | 0 |
| `transformer.decoder.layers.1.multihead_attn.out_proj.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.1.linear1.weight` | 1024×256 | 262144 | True | 0 | 0 |
| `transformer.decoder.layers.1.linear1.bias` | 1024 | 1024 | True | 0 | 0 |
| `transformer.decoder.layers.1.linear2.weight` | 256×1024 | 262144 | True | 0 | 0 |
| `transformer.decoder.layers.1.linear2.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.1.norm1.weight` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.1.norm1.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.1.norm2.weight` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.1.norm2.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.1.norm3.weight` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.1.norm3.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.2.self_attn.in_proj_weight` | 768×256 | 196608 | True | 0 | 0 |
| `transformer.decoder.layers.2.self_attn.in_proj_bias` | 768 | 768 | True | 0 | 0 |
| `transformer.decoder.layers.2.self_attn.out_proj.weight` | 256×256 | 65536 | True | 0 | 0 |
| `transformer.decoder.layers.2.self_attn.out_proj.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.2.multihead_attn.in_proj_weight` | 768×256 | 196608 | True | 0 | 0 |
| `transformer.decoder.layers.2.multihead_attn.in_proj_bias` | 768 | 768 | True | 0 | 0 |
| `transformer.decoder.layers.2.multihead_attn.out_proj.weight` | 256×256 | 65536 | True | 0 | 0 |
| `transformer.decoder.layers.2.multihead_attn.out_proj.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.2.linear1.weight` | 1024×256 | 262144 | True | 0 | 0 |
| `transformer.decoder.layers.2.linear1.bias` | 1024 | 1024 | True | 0 | 0 |
| `transformer.decoder.layers.2.linear2.weight` | 256×1024 | 262144 | True | 0 | 0 |
| `transformer.decoder.layers.2.linear2.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.2.norm1.weight` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.2.norm1.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.2.norm2.weight` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.2.norm2.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.2.norm3.weight` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.2.norm3.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.3.self_attn.in_proj_weight` | 768×256 | 196608 | True | 0 | 0 |
| `transformer.decoder.layers.3.self_attn.in_proj_bias` | 768 | 768 | True | 0 | 0 |
| `transformer.decoder.layers.3.self_attn.out_proj.weight` | 256×256 | 65536 | True | 0 | 0 |
| `transformer.decoder.layers.3.self_attn.out_proj.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.3.multihead_attn.in_proj_weight` | 768×256 | 196608 | True | 0 | 0 |
| `transformer.decoder.layers.3.multihead_attn.in_proj_bias` | 768 | 768 | True | 0 | 0 |
| `transformer.decoder.layers.3.multihead_attn.out_proj.weight` | 256×256 | 65536 | True | 0 | 0 |
| `transformer.decoder.layers.3.multihead_attn.out_proj.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.3.linear1.weight` | 1024×256 | 262144 | True | 0 | 0 |
| `transformer.decoder.layers.3.linear1.bias` | 1024 | 1024 | True | 0 | 0 |
| `transformer.decoder.layers.3.linear2.weight` | 256×1024 | 262144 | True | 0 | 0 |
| `transformer.decoder.layers.3.linear2.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.3.norm1.weight` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.3.norm1.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.3.norm2.weight` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.3.norm2.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.3.norm3.weight` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.layers.3.norm3.bias` | 256 | 256 | True | 0 | 0 |
| `transformer.decoder.norm.weight` | 256 | 256 | True | 0.0460733 | 0.00159946 |
| `transformer.decoder.norm.bias` | 256 | 256 | True | 0.0559915 | 0.00159966 |
| `encoder.layers.0.self_attn.in_proj_weight` | 768×256 | 196608 | True | 0.131364 | 0.0437865 |
| `encoder.layers.0.self_attn.in_proj_bias` | 768 | 768 | True | 0.0110433 | 0.00224083 |
| `encoder.layers.0.self_attn.out_proj.weight` | 256×256 | 65536 | True | 0.226856 | 0.0255496 |
| `encoder.layers.0.self_attn.out_proj.bias` | 256 | 256 | True | 0.0204697 | 0.00159859 |
| `encoder.layers.0.linear1.weight` | 1024×256 | 262144 | True | 0.136564 | 0.0481957 |
| `encoder.layers.0.linear1.bias` | 1024 | 1024 | True | 0.00902673 | 0.0030346 |
| `encoder.layers.0.linear2.weight` | 256×1024 | 262144 | True | 0.33947 | 0.0480631 |
| `encoder.layers.0.linear2.bias` | 256 | 256 | True | 0.0261808 | 0.00159914 |
| `encoder.layers.0.norm1.weight` | 256 | 256 | True | 0.0212737 | 0.00159851 |
| `encoder.layers.0.norm1.bias` | 256 | 256 | True | 0.0253226 | 0.00159906 |
| `encoder.layers.0.norm2.weight` | 256 | 256 | True | 0.0322499 | 0.00159907 |
| `encoder.layers.0.norm2.bias` | 256 | 256 | True | 0.0435197 | 0.00159974 |
| `encoder.layers.1.self_attn.in_proj_weight` | 768×256 | 196608 | True | 0.305309 | 0.0437886 |
| `encoder.layers.1.self_attn.in_proj_bias` | 768 | 768 | True | 0.0201349 | 0.00225213 |
| `encoder.layers.1.self_attn.out_proj.weight` | 256×256 | 65536 | True | 0.483734 | 0.0255721 |
| `encoder.layers.1.self_attn.out_proj.bias` | 256 | 256 | True | 0.0381957 | 0.00159931 |
| `encoder.layers.1.linear1.weight` | 1024×256 | 262144 | True | 0.351189 | 0.0400452 |
| `encoder.layers.1.linear1.bias` | 1024 | 1024 | True | 0.0215802 | 0.0025262 |
| `encoder.layers.1.linear2.weight` | 256×1024 | 262144 | True | 0.471067 | 0.0397407 |
| `encoder.layers.1.linear2.bias` | 256 | 256 | True | 0.0690755 | 0.00159987 |
| `encoder.layers.1.norm1.weight` | 256 | 256 | True | 0.0390292 | 0.00159876 |
| `encoder.layers.1.norm1.bias` | 256 | 256 | True | 0.0657342 | 0.00159946 |
| `encoder.layers.1.norm2.weight` | 256 | 256 | True | 0.0604601 | 0.00159973 |
| `encoder.layers.1.norm2.bias` | 256 | 256 | True | 0.0993798 | 0.00159972 |
| `encoder.layers.2.self_attn.in_proj_weight` | 768×256 | 196608 | True | 0.759387 | 0.0435042 |
| `encoder.layers.2.self_attn.in_proj_bias` | 768 | 768 | True | 0.0467593 | 0.00224737 |
| `encoder.layers.2.self_attn.out_proj.weight` | 256×256 | 65536 | True | 0.821049 | 0.0255788 |
| `encoder.layers.2.self_attn.out_proj.bias` | 256 | 256 | True | 0.0915981 | 0.00159945 |
| `encoder.layers.2.linear1.weight` | 1024×256 | 262144 | True | 0.90368 | 0.0375547 |
| `encoder.layers.2.linear1.bias` | 1024 | 1024 | True | 0.0538788 | 0.00236336 |
| `encoder.layers.2.linear2.weight` | 256×1024 | 262144 | True | 0.566284 | 0.0372948 |
| `encoder.layers.2.linear2.bias` | 256 | 256 | True | 0.155168 | 0.00159993 |
| `encoder.layers.2.norm1.weight` | 256 | 256 | True | 0.0753366 | 0.00159974 |
| `encoder.layers.2.norm1.bias` | 256 | 256 | True | 0.141911 | 0.00159993 |
| `encoder.layers.2.norm2.weight` | 256 | 256 | True | 0.11474 | 0.00159962 |
| `encoder.layers.2.norm2.bias` | 256 | 256 | True | 0.195751 | 0.00159976 |
| `encoder.layers.3.self_attn.in_proj_weight` | 768×256 | 196608 | True | 1.77983 | 0.0432956 |
| `encoder.layers.3.self_attn.in_proj_bias` | 768 | 768 | True | 0.1059 | 0.00225023 |
| `encoder.layers.3.self_attn.out_proj.weight` | 256×256 | 65536 | True | 1.37222 | 0.0255889 |
| `encoder.layers.3.self_attn.out_proj.bias` | 256 | 256 | True | 0.197393 | 0.00159995 |
| `encoder.layers.3.linear1.weight` | 1024×256 | 262144 | True | 2.37998 | 0.0370542 |
| `encoder.layers.3.linear1.bias` | 1024 | 1024 | True | 0.138517 | 0.00231921 |
| `encoder.layers.3.linear2.weight` | 256×1024 | 262144 | True | 0.654748 | 0.0369624 |
| `encoder.layers.3.linear2.bias` | 256 | 256 | True | 0.323742 | 0.00159998 |
| `encoder.layers.3.norm1.weight` | 256 | 256 | True | 0.114278 | 0.00159974 |
| `encoder.layers.3.norm1.bias` | 256 | 256 | True | 0.26754 | 0.00159996 |
| `encoder.layers.3.norm2.weight` | 256 | 256 | True | 0.463787 | 0.00159996 |
| `encoder.layers.3.norm2.bias` | 256 | 256 | True | 0.354257 | 0.00159996 |
| `action_head.weight` | 7×256 | 1792 | True | 1.68289 | 0.00423305 |
| `action_head.bias` | 7 | 7 | True | 0.110017 | 0.000264574 |
| `is_pad_head.weight` | 1×256 | 256 | True | None | 0 |
| `is_pad_head.bias` | 1 | 1 | True | None | 0 |
| `query_embed.weight` | 20×256 | 5120 | True | 0.00298418 | 0.00701267 |
| `input_proj.weight` | 256×512×1×1 | 131072 | True | 0.357705 | 0.0353012 |
| `input_proj.bias` | 256 | 256 | True | 0.0313596 | 0.00159962 |
| `backbones.0.0.body.conv1.weight` | 64×3×7×7 | 9408 | True | 0.441212 | 0.000907011 |
| `backbones.0.0.body.layer1.0.conv1.weight` | 64×64×3×3 | 36864 | True | 0.359401 | 0.00179357 |
| `backbones.0.0.body.layer1.0.conv2.weight` | 64×64×3×3 | 36864 | True | 0.262684 | 0.00191793 |
| `backbones.0.0.body.layer1.1.conv1.weight` | 64×64×3×3 | 36864 | True | 0.276767 | 0.00191814 |
| `backbones.0.0.body.layer1.1.conv2.weight` | 64×64×3×3 | 36864 | True | 0.212419 | 0.00191674 |
| `backbones.0.0.body.layer2.0.conv1.weight` | 128×64×3×3 | 73728 | True | 0.342086 | 0.00271237 |
| `backbones.0.0.body.layer2.0.conv2.weight` | 128×128×3×3 | 147456 | True | 0.247079 | 0.00383085 |
| `backbones.0.0.body.layer2.0.downsample.0.weight` | 128×64×1×1 | 8192 | True | 0.16441 | 0.000904248 |
| `backbones.0.0.body.layer2.1.conv1.weight` | 128×128×3×3 | 147456 | True | 0.265742 | 0.00382395 |
| `backbones.0.0.body.layer2.1.conv2.weight` | 128×128×3×3 | 147456 | True | 0.215622 | 0.00382595 |
| `backbones.0.0.body.layer3.0.conv1.weight` | 256×128×3×3 | 294912 | True | 0.291868 | 0.00538106 |
| `backbones.0.0.body.layer3.0.conv2.weight` | 256×256×3×3 | 589824 | True | 0.325828 | 0.00754639 |
| `backbones.0.0.body.layer3.0.downsample.0.weight` | 256×128×1×1 | 32768 | True | 0.119762 | 0.00180319 |
| `backbones.0.0.body.layer3.1.conv1.weight` | 256×256×3×3 | 589824 | True | 0.365438 | 0.00742843 |
| `backbones.0.0.body.layer3.1.conv2.weight` | 256×256×3×3 | 589824 | True | 0.297225 | 0.00743597 |
| `backbones.0.0.body.layer4.0.conv1.weight` | 512×256×3×3 | 1179648 | True | 0.410576 | 0.00972824 |
| `backbones.0.0.body.layer4.0.conv2.weight` | 512×512×3×3 | 2359296 | True | 0.425475 | 0.0122655 |
| `backbones.0.0.body.layer4.0.downsample.0.weight` | 512×256×1×1 | 131072 | True | 0.244433 | 0.00343359 |
| `backbones.0.0.body.layer4.1.conv1.weight` | 512×512×3×3 | 2359296 | True | 0.468223 | 0.0130986 |
| `backbones.0.0.body.layer4.1.conv2.weight` | 512×512×3×3 | 2359296 | True | 0.469065 | 0.0137222 |
| `input_proj_robot_state.weight` | 256×9 | 2304 | True | 0.0436707 | 0.00479086 |
| `input_proj_robot_state.bias` | 256 | 256 | True | 0.012699 | 0.00159794 |
| `cls_embed.weight` | 1×256 | 256 | True | 0.0171999 | 0.00159898 |
| `encoder_action_proj.weight` | 256×7 | 1792 | True | 0.0165607 | 0.00422527 |
| `encoder_action_proj.bias` | 256 | 256 | True | 0.0138156 | 0.00159867 |
| `encoder_joint_proj.weight` | 256×9 | 2304 | True | 0.00541142 | 0.00475779 |
| `encoder_joint_proj.bias` | 256 | 256 | True | 0.00191057 | 0.00159459 |
| `latent_proj.weight` | 64×256 | 16384 | True | 9.27534 | 0.0127985 |
| `latent_proj.bias` | 64 | 64 | True | 0.601676 | 0.000799988 |
| `latent_out_proj.weight` | 256×32 | 8192 | True | 0.00721018 | 0.00898265 |
| `latent_out_proj.bias` | 256 | 256 | True | 0.00205003 | 0.00158926 |
| `additional_pos_embed.weight` | 2×256 | 512 | True | 0.00296322 | 0.00224978 |

## 2. 全部缓冲区

FrozenBatchNorm的参数/统计量不是可训练Parameter；CVAE位置表为固定sin/cos buffer。

| 名称 | 形状 | dtype | min / max | mean / std |
| --- | --- | --- | --- | --- |
| `pos_table` | 1×22×256 | float32 | -0.999998 / 1 | 0.438587 / 0.554654 |
| `backbones.0.0.body.bn1.weight` | 64 | float32 | -5.1096e-08 / 0.525831 | 0.257577 / 0.122171 |
| `backbones.0.0.body.bn1.bias` | 64 | float32 | -0.664389 / 0.675976 | 0.18112 / 0.296603 |
| `backbones.0.0.body.bn1.running_mean` | 64 | float32 | -0.127347 / 0.126113 | 0.000847435 / 0.048505 |
| `backbones.0.0.body.bn1.running_var` | 64 | float32 | 1.0352e-13 / 13.7179 | 3.02049 / 2.92393 |
| `backbones.0.0.body.layer1.0.bn1.weight` | 64 | float32 | 0.16826 / 0.64402 | 0.339601 / 0.123854 |
| `backbones.0.0.body.layer1.0.bn1.bias` | 64 | float32 | -0.531535 / 0.329456 | -0.0341366 / 0.207914 |
| `backbones.0.0.body.layer1.0.bn1.running_mean` | 64 | float32 | -2.91678 / 1.3492 | -0.904856 / 0.887121 |
| `backbones.0.0.body.layer1.0.bn1.running_var` | 64 | float32 | 0.0671055 / 1.82797 | 0.532099 / 0.384681 |
| `backbones.0.0.body.layer1.0.bn2.weight` | 64 | float32 | 0.11363 / 0.624087 | 0.333055 / 0.121316 |
| `backbones.0.0.body.layer1.0.bn2.bias` | 64 | float32 | -0.40789 / 0.491247 | 0.00346287 / 0.199517 |
| `backbones.0.0.body.layer1.0.bn2.running_mean` | 64 | float32 | -0.690758 / 0.786813 | -0.0646382 / 0.244167 |
| `backbones.0.0.body.layer1.0.bn2.running_var` | 64 | float32 | 0.0177301 / 0.305412 | 0.0940635 / 0.0616072 |
| `backbones.0.0.body.layer1.1.bn1.weight` | 64 | float32 | 0.1831 / 0.46265 | 0.328692 / 0.0700331 |
| `backbones.0.0.body.layer1.1.bn1.bias` | 64 | float32 | -0.475517 / 0.231643 | -0.0835739 / 0.164246 |
| `backbones.0.0.body.layer1.1.bn1.running_mean` | 64 | float32 | -2.90651 / 1.02623 | -0.61655 / 0.851961 |
| `backbones.0.0.body.layer1.1.bn1.running_var` | 64 | float32 | 0.139254 / 1.06226 | 0.435907 / 0.175875 |
| `backbones.0.0.body.layer1.1.bn2.weight` | 64 | float32 | 0.0715255 / 0.760535 | 0.39243 / 0.158405 |
| `backbones.0.0.body.layer1.1.bn2.bias` | 64 | float32 | -0.420148 / 0.308034 | -0.0299839 / 0.152956 |
| `backbones.0.0.body.layer1.1.bn2.running_mean` | 64 | float32 | -0.57156 / 0.768174 | -0.0492384 / 0.211019 |
| `backbones.0.0.body.layer1.1.bn2.running_var` | 64 | float32 | 0.0169582 / 0.114688 | 0.0533762 / 0.0207693 |
| `backbones.0.0.body.layer2.0.bn1.weight` | 128 | float32 | 0.162031 / 0.408659 | 0.316419 / 0.0407059 |
| `backbones.0.0.body.layer2.0.bn1.bias` | 128 | float32 | -0.337563 / 0.49787 | -0.0673463 / 0.108641 |
| `backbones.0.0.body.layer2.0.bn1.running_mean` | 128 | float32 | -1.48223 / 0.859612 | -0.293953 / 0.43731 |
| `backbones.0.0.body.layer2.0.bn1.running_var` | 128 | float32 | 0.144623 / 1.29844 | 0.64511 / 0.170995 |
| `backbones.0.0.body.layer2.0.bn2.weight` | 128 | float32 | 0.135804 / 0.617299 | 0.327573 / 0.110284 |
| `backbones.0.0.body.layer2.0.bn2.bias` | 128 | float32 | -0.278612 / 0.161242 | -0.0035553 / 0.0900043 |
| `backbones.0.0.body.layer2.0.bn2.running_mean` | 128 | float32 | -1.09916 / 0.476732 | -0.199217 / 0.239493 |
| `backbones.0.0.body.layer2.0.bn2.running_var` | 128 | float32 | 0.0225368 / 0.243955 | 0.0754171 / 0.0404738 |
| `backbones.0.0.body.layer2.0.downsample.1.weight` | 128 | float32 | -0.00507563 / 0.587052 | 0.195085 / 0.101331 |
| `backbones.0.0.body.layer2.0.downsample.1.bias` | 128 | float32 | -0.278612 / 0.161242 | -0.0035553 / 0.0900043 |
| `backbones.0.0.body.layer2.0.downsample.1.running_mean` | 128 | float32 | -0.979392 / 1.30398 | -0.0660763 / 0.306739 |
| `backbones.0.0.body.layer2.0.downsample.1.running_var` | 128 | float32 | 0.0057049 / 0.264434 | 0.0728597 / 0.0529367 |
| `backbones.0.0.body.layer2.1.bn1.weight` | 128 | float32 | 0.198786 / 0.479532 | 0.321264 / 0.0473555 |
| `backbones.0.0.body.layer2.1.bn1.bias` | 128 | float32 | -0.679388 / -0.0395209 | -0.21025 / 0.100455 |
| `backbones.0.0.body.layer2.1.bn1.running_mean` | 128 | float32 | -1.17386 / 1.10541 | -0.295297 / 0.329835 |
| `backbones.0.0.body.layer2.1.bn1.running_var` | 128 | float32 | 0.100834 / 0.510197 | 0.224643 / 0.0753559 |
| `backbones.0.0.body.layer2.1.bn2.weight` | 128 | float32 | 0.0616608 / 0.650101 | 0.282911 / 0.12438 |
| `backbones.0.0.body.layer2.1.bn2.bias` | 128 | float32 | -0.539954 / 0.276766 | -0.151284 / 0.137384 |
| `backbones.0.0.body.layer2.1.bn2.running_mean` | 128 | float32 | -0.557878 / 0.545644 | -0.0601253 / 0.128482 |
| `backbones.0.0.body.layer2.1.bn2.running_var` | 128 | float32 | 0.0134403 / 0.0843676 | 0.0328464 / 0.0133831 |
| `backbones.0.0.body.layer3.0.bn1.weight` | 256 | float32 | 0.217624 / 0.515868 | 0.312275 / 0.0411891 |
| `backbones.0.0.body.layer3.0.bn1.bias` | 256 | float32 | -0.441696 / 0.206699 | -0.114786 / 0.092738 |
| `backbones.0.0.body.layer3.0.bn1.running_mean` | 256 | float32 | -1.4552 / 0.61394 | -0.324909 / 0.327677 |
| `backbones.0.0.body.layer3.0.bn1.running_var` | 256 | float32 | 0.138049 / 0.774624 | 0.25258 / 0.0928957 |
| `backbones.0.0.body.layer3.0.bn2.weight` | 256 | float32 | 0.185207 / 0.700149 | 0.32025 / 0.075559 |
| `backbones.0.0.body.layer3.0.bn2.bias` | 256 | float32 | -0.378243 / 0.143725 | -0.0307664 / 0.0886043 |
| `backbones.0.0.body.layer3.0.bn2.running_mean` | 256 | float32 | -0.618958 / 0.278705 | -0.124856 / 0.154505 |
| `backbones.0.0.body.layer3.0.bn2.running_var` | 256 | float32 | 0.0414903 / 0.32787 | 0.10328 / 0.0417965 |
| `backbones.0.0.body.layer3.0.downsample.1.weight` | 256 | float32 | 0.0236327 / 0.289002 | 0.0821036 / 0.0398644 |
| `backbones.0.0.body.layer3.0.downsample.1.bias` | 256 | float32 | -0.378243 / 0.143725 | -0.0307664 / 0.0886043 |
| `backbones.0.0.body.layer3.0.downsample.1.running_mean` | 256 | float32 | -0.286575 / 0.154109 | -0.0469901 / 0.0844232 |
| `backbones.0.0.body.layer3.0.downsample.1.running_var` | 256 | float32 | 0.00322833 / 0.0430159 | 0.0141859 / 0.00651705 |
| `backbones.0.0.body.layer3.1.bn1.weight` | 256 | float32 | 0.139844 / 0.478451 | 0.278211 / 0.055252 |
| `backbones.0.0.body.layer3.1.bn1.bias` | 256 | float32 | -0.636406 / 0.132207 | -0.237468 / 0.119764 |
| `backbones.0.0.body.layer3.1.bn1.running_mean` | 256 | float32 | -1.18487 / 1.53955 | -0.390264 / 0.336367 |
| `backbones.0.0.body.layer3.1.bn1.running_var` | 256 | float32 | 0.0674063 / 0.462863 | 0.148586 / 0.0479347 |
| `backbones.0.0.body.layer3.1.bn2.weight` | 256 | float32 | 0.0491983 / 0.638344 | 0.24585 / 0.12028 |
| `backbones.0.0.body.layer3.1.bn2.bias` | 256 | float32 | -0.725179 / 0.208646 | -0.163723 / 0.148607 |
| `backbones.0.0.body.layer3.1.bn2.running_mean` | 256 | float32 | -0.559937 / 0.411084 | -0.0833736 / 0.100263 |
| `backbones.0.0.body.layer3.1.bn2.running_var` | 256 | float32 | 0.005016 / 0.069144 | 0.0199774 / 0.00970988 |
| `backbones.0.0.body.layer4.0.bn1.weight` | 512 | float32 | 0.137076 / 0.429307 | 0.264318 / 0.0364453 |
| `backbones.0.0.body.layer4.0.bn1.bias` | 512 | float32 | -0.477669 / 0.146213 | -0.225722 / 0.0784716 |
| `backbones.0.0.body.layer4.0.bn1.running_mean` | 512 | float32 | -1.21764 / 0.977841 | -0.408856 / 0.246386 |
| `backbones.0.0.body.layer4.0.bn1.running_var` | 512 | float32 | 0.0623902 / 0.296101 | 0.129076 / 0.0314077 |
| `backbones.0.0.body.layer4.0.bn2.weight` | 512 | float32 | 0.140422 / 0.732236 | 0.424319 / 0.0682071 |
| `backbones.0.0.body.layer4.0.bn2.bias` | 512 | float32 | -0.401001 / 0.116527 | -0.197634 / 0.0654033 |
| `backbones.0.0.body.layer4.0.bn2.running_mean` | 512 | float32 | -0.320784 / 0.476678 | -0.143083 / 0.0639107 |
| `backbones.0.0.body.layer4.0.bn2.running_var` | 512 | float32 | 0.01272 / 0.0900745 | 0.0223698 / 0.00761454 |
| `backbones.0.0.body.layer4.0.downsample.1.weight` | 512 | float32 | -0.0527329 / 0.510279 | 0.250642 / 0.0764483 |
| `backbones.0.0.body.layer4.0.downsample.1.bias` | 512 | float32 | -0.401001 / 0.116527 | -0.197634 / 0.0654033 |
| `backbones.0.0.body.layer4.0.downsample.1.running_mean` | 512 | float32 | -0.24718 / 0.518637 | -0.0449821 / 0.0782989 |
| `backbones.0.0.body.layer4.0.downsample.1.running_var` | 512 | float32 | 0.00319616 / 0.0676888 | 0.0203607 / 0.0089225 |
| `backbones.0.0.body.layer4.1.bn1.weight` | 512 | float32 | 0.0969911 / 0.468488 | 0.2886 / 0.0500258 |
| `backbones.0.0.body.layer4.1.bn1.bias` | 512 | float32 | -0.587427 / 0.0566712 | -0.24174 / 0.105992 |
| `backbones.0.0.body.layer4.1.bn1.running_mean` | 512 | float32 | -1.07514 / 1.0943 | -0.595022 / 0.137725 |
| `backbones.0.0.body.layer4.1.bn1.running_var` | 512 | float32 | 0.0847953 / 0.272493 | 0.137892 / 0.0240635 |
| `backbones.0.0.body.layer4.1.bn2.weight` | 512 | float32 | 1.5788 / 2.40754 | 1.85381 / 0.106431 |
| `backbones.0.0.body.layer4.1.bn2.bias` | 512 | float32 | 0.0722172 / 0.651092 | 0.273822 / 0.081845 |
| `backbones.0.0.body.layer4.1.bn2.running_mean` | 512 | float32 | -0.0911831 / 0.0516649 | -0.0313929 / 0.0201974 |
| `backbones.0.0.body.layer4.1.bn2.running_var` | 512 | float32 | 0.00951864 / 0.0308746 | 0.0126966 / 0.00165913 |

## 3. 0号t=0推理：逐模块所有输入/输出

名称中 `#0/#1` 是该context内同一module的第1/2次调用；视觉骨干的两次调用分别为agentview与腕相机。`/0`等是tuple/list下标。Q/K/V为投影分头后量；softmax为dropout前重算，native attention输出是另一个记录。共用LayerNorm每次调用单列。

| 名称 | 真实形状 | dtype | min / max | mean / std |
| --- | --- | --- | --- | --- |
| `latent_out_proj#0.input/0` | 1×32 | float32 | 0 / 0 | 0 / 0 |
| `latent_out_proj#0.output` | 1×256 | float32 | -0.171874 / 0.183734 | 0.00393515 / 0.102725 |
| `backbones.0.0.body.conv1#0.input/0` | 1×3×128×128 | float32 | -1.98091 / 2.53978 | 1.84245 / 0.987738 |
| `backbones.0.0.body.conv1#0.output` | 1×64×64×64 | float32 | -26.3863 / 33.5288 | -0.0116974 / 2.33424 |
| `backbones.0.0.body.bn1#0.input/0` | 1×64×64×64 | float32 | -26.3863 / 33.5288 | -0.0116974 / 2.33424 |
| `backbones.0.0.body.bn1#0.output` | 1×64×64×64 | float32 | -3.86771 / 5.03282 | 0.160561 / 0.518229 |
| `backbones.0.0.body.relu#0.input/0` | 1×64×64×64 | float32 | 0 / 5.03282 | 0.276961 / 0.288182 |
| `backbones.0.0.body.relu#0.output` | 1×64×64×64 | float32 | 0 / 5.03282 | 0.276961 / 0.288182 |
| `backbones.0.0.body.maxpool#0.input/0` | 1×64×64×64 | float32 | 0 / 5.03282 | 0.276961 / 0.288182 |
| `backbones.0.0.body.maxpool#0.output` | 1×64×32×32 | float32 | 0 / 5.03282 | 0.322489 / 0.335017 |
| `backbones.0.0.body.layer1.0.conv1#0.input/0` | 1×64×32×32 | float32 | 0 / 5.03282 | 0.322489 / 0.335017 |
| `backbones.0.0.body.layer1.0.conv1#0.output` | 1×64×32×32 | float32 | -13.0861 / 4.63785 | -0.789861 / 1.07555 |
| `backbones.0.0.body.layer1.0.bn1#0.input/0` | 1×64×32×32 | float32 | -13.0861 / 4.63785 | -0.789861 / 1.07555 |
| `backbones.0.0.body.layer1.0.bn1#0.output` | 1×64×32×32 | float32 | -5.52925 / 2.02134 | 0.0274452 / 0.426871 |
| `backbones.0.0.body.layer1.0.relu#0.input/0` | 1×64×32×32 | float32 | 0 / 2.02134 | 0.167264 / 0.151224 |
| `backbones.0.0.body.layer1.0.relu#0.output` | 1×64×32×32 | float32 | 0 / 2.02134 | 0.167264 / 0.151224 |
| `backbones.0.0.body.layer1.0.conv2#0.input/0` | 1×64×32×32 | float32 | 0 / 2.02134 | 0.167264 / 0.151224 |
| `backbones.0.0.body.layer1.0.conv2#0.output` | 1×64×32×32 | float32 | -3.60961 / 2.57003 | -0.0636857 / 0.520376 |
| `backbones.0.0.body.layer1.0.bn2#0.input/0` | 1×64×32×32 | float32 | -3.60961 / 2.57003 | -0.0636857 / 0.520376 |
| `backbones.0.0.body.layer1.0.bn2#0.output` | 1×64×32×32 | float32 | -4.14442 / 3.17524 | 0.0153677 / 0.446231 |
| `backbones.0.0.body.layer1.0.relu#1.input/0` | 1×64×32×32 | float32 | 0 / 4.56187 | 0.390741 / 0.371439 |
| `backbones.0.0.body.layer1.0.relu#1.output` | 1×64×32×32 | float32 | 0 / 4.56187 | 0.390741 / 0.371439 |
| `backbones.0.0.body.layer1.0#0.input/0` | 1×64×32×32 | float32 | 0 / 5.03282 | 0.322489 / 0.335017 |
| `backbones.0.0.body.layer1.0#0.output` | 1×64×32×32 | float32 | 0 / 4.56187 | 0.390741 / 0.371439 |
| `backbones.0.0.body.layer1.1.conv1#0.input/0` | 1×64×32×32 | float32 | 0 / 4.56187 | 0.390741 / 0.371439 |
| `backbones.0.0.body.layer1.1.conv1#0.output` | 1×64×32×32 | float32 | -8.58887 / 5.07297 | -0.487959 / 0.947843 |
| `backbones.0.0.body.layer1.1.bn1#0.input/0` | 1×64×32×32 | float32 | -8.58887 / 5.07297 | -0.487959 / 0.947843 |
| `backbones.0.0.body.layer1.1.bn1#0.output` | 1×64×32×32 | float32 | -3.24157 / 2.13248 | -0.0171205 / 0.359775 |
| `backbones.0.0.body.layer1.1.relu#0.input/0` | 1×64×32×32 | float32 | 0 / 2.13248 | 0.123248 / 0.154433 |
| `backbones.0.0.body.layer1.1.relu#0.output` | 1×64×32×32 | float32 | 0 / 2.13248 | 0.123248 / 0.154433 |
| `backbones.0.0.body.layer1.1.conv2#0.input/0` | 1×64×32×32 | float32 | 0 / 2.13248 | 0.123248 / 0.154433 |
| `backbones.0.0.body.layer1.1.conv2#0.output` | 1×64×32×32 | float32 | -2.33384 / 2.41674 | -0.013753 / 0.347476 |
| `backbones.0.0.body.layer1.1.bn2#0.input/0` | 1×64×32×32 | float32 | -2.33384 / 2.41674 | -0.013753 / 0.347476 |
| `backbones.0.0.body.layer1.1.bn2#0.output` | 1×64×32×32 | float32 | -4.38397 / 3.21618 | 0.0127865 / 0.421114 |
| `backbones.0.0.body.layer1.1.relu#1.input/0` | 1×64×32×32 | float32 | 0 / 5.37228 | 0.476132 / 0.470344 |
| `backbones.0.0.body.layer1.1.relu#1.output` | 1×64×32×32 | float32 | 0 / 5.37228 | 0.476132 / 0.470344 |
| `backbones.0.0.body.layer1.1#0.input/0` | 1×64×32×32 | float32 | 0 / 4.56187 | 0.390741 / 0.371439 |
| `backbones.0.0.body.layer1.1#0.output` | 1×64×32×32 | float32 | 0 / 5.37228 | 0.476132 / 0.470344 |
| `backbones.0.0.body.layer1#0.input/0` | 1×64×32×32 | float32 | 0 / 5.03282 | 0.322489 / 0.335017 |
| `backbones.0.0.body.layer1#0.output` | 1×64×32×32 | float32 | 0 / 5.37228 | 0.476132 / 0.470344 |
| `backbones.0.0.body.layer2.0.conv1#0.input/0` | 1×64×32×32 | float32 | 0 / 5.37228 | 0.476132 / 0.470344 |
| `backbones.0.0.body.layer2.0.conv1#0.output` | 1×128×16×16 | float32 | -5.95565 / 4.94227 | -0.279851 / 0.825019 |
| `backbones.0.0.body.layer2.0.bn1#0.input/0` | 1×128×16×16 | float32 | -5.95565 / 4.94227 | -0.279851 / 0.825019 |
| `backbones.0.0.body.layer2.0.bn1#0.output` | 1×128×16×16 | float32 | -2.24462 / 2.23704 | -0.0628618 / 0.294168 |
| `backbones.0.0.body.layer2.0.relu#0.input/0` | 1×128×16×16 | float32 | 0 / 2.23704 | 0.0687508 / 0.159451 |
| `backbones.0.0.body.layer2.0.relu#0.output` | 1×128×16×16 | float32 | 0 / 2.23704 | 0.0687508 / 0.159451 |
| `backbones.0.0.body.layer2.0.conv2#0.input/0` | 1×128×16×16 | float32 | 0 / 2.23704 | 0.0687508 / 0.159451 |
| `backbones.0.0.body.layer2.0.conv2#0.output` | 1×128×16×16 | float32 | -2.84407 / 2.36017 | -0.19744 / 0.334245 |
| `backbones.0.0.body.layer2.0.bn2#0.input/0` | 1×128×16×16 | float32 | -2.84407 / 2.36017 | -0.19744 / 0.334245 |
| `backbones.0.0.body.layer2.0.bn2#0.output` | 1×128×16×16 | float32 | -2.57183 / 3.46533 | 0.00662216 / 0.362452 |
| `backbones.0.0.body.layer2.0.downsample.0#0.input/0` | 1×64×32×32 | float32 | 0 / 5.37228 | 0.476132 / 0.470344 |
| `backbones.0.0.body.layer2.0.downsample.0#0.output` | 1×128×16×16 | float32 | -2.87612 / 3.42177 | -0.110729 / 0.426413 |
| `backbones.0.0.body.layer2.0.downsample.1#0.input/0` | 1×128×16×16 | float32 | -2.87612 / 3.42177 | -0.110729 / 0.426413 |
| `backbones.0.0.body.layer2.0.downsample.1#0.output` | 1×128×16×16 | float32 | -3.46456 / 1.83736 | -0.0369317 / 0.235601 |
| `backbones.0.0.body.layer2.0.downsample#0.input/0` | 1×64×32×32 | float32 | 0 / 5.37228 | 0.476132 / 0.470344 |
| `backbones.0.0.body.layer2.0.downsample#0.output` | 1×128×16×16 | float32 | -3.46456 / 1.83736 | -0.0369317 / 0.235601 |
| `backbones.0.0.body.layer2.0.relu#1.input/0` | 1×128×16×16 | float32 | 0 / 3.41396 | 0.151647 / 0.24496 |
| `backbones.0.0.body.layer2.0.relu#1.output` | 1×128×16×16 | float32 | 0 / 3.41396 | 0.151647 / 0.24496 |
| `backbones.0.0.body.layer2.0#0.input/0` | 1×64×32×32 | float32 | 0 / 5.37228 | 0.476132 / 0.470344 |
| `backbones.0.0.body.layer2.0#0.output` | 1×128×16×16 | float32 | 0 / 3.41396 | 0.151647 / 0.24496 |
| `backbones.0.0.body.layer2.1.conv1#0.input/0` | 1×128×16×16 | float32 | 0 / 3.41396 | 0.151647 / 0.24496 |
| `backbones.0.0.body.layer2.1.conv1#0.output` | 1×128×16×16 | float32 | -4.15895 / 3.59333 | -0.22927 / 0.539477 |
| `backbones.0.0.body.layer2.1.bn1#0.input/0` | 1×128×16×16 | float32 | -4.15895 / 3.59333 | -0.22927 / 0.539477 |
| `backbones.0.0.body.layer2.1.bn1#0.output` | 1×128×16×16 | float32 | -2.55973 / 3.24306 | -0.162849 / 0.311542 |
| `backbones.0.0.body.layer2.1.relu#0.input/0` | 1×128×16×16 | float32 | 0 / 3.24306 | 0.0436984 / 0.121315 |
| `backbones.0.0.body.layer2.1.relu#0.output` | 1×128×16×16 | float32 | 0 / 3.24306 | 0.0436984 / 0.121315 |
| `backbones.0.0.body.layer2.1.conv2#0.input/0` | 1×128×16×16 | float32 | 0 / 3.24306 | 0.0436984 / 0.121315 |
| `backbones.0.0.body.layer2.1.conv2#0.output` | 1×128×16×16 | float32 | -1.72505 / 1.73385 | -0.0627117 / 0.212635 |
| `backbones.0.0.body.layer2.1.bn2#0.input/0` | 1×128×16×16 | float32 | -1.72505 / 1.73385 | -0.0627117 / 0.212635 |
| `backbones.0.0.body.layer2.1.bn2#0.output` | 1×128×16×16 | float32 | -4.42156 / 2.96245 | -0.151681 / 0.340913 |
| `backbones.0.0.body.layer2.1.relu#1.input/0` | 1×128×16×16 | float32 | 0 / 4.2704 | 0.154606 / 0.281557 |
| `backbones.0.0.body.layer2.1.relu#1.output` | 1×128×16×16 | float32 | 0 / 4.2704 | 0.154606 / 0.281557 |
| `backbones.0.0.body.layer2.1#0.input/0` | 1×128×16×16 | float32 | 0 / 3.41396 | 0.151647 / 0.24496 |
| `backbones.0.0.body.layer2.1#0.output` | 1×128×16×16 | float32 | 0 / 4.2704 | 0.154606 / 0.281557 |
| `backbones.0.0.body.layer2#0.input/0` | 1×64×32×32 | float32 | 0 / 5.37228 | 0.476132 / 0.470344 |
| `backbones.0.0.body.layer2#0.output` | 1×128×16×16 | float32 | 0 / 4.2704 | 0.154606 / 0.281557 |
| `backbones.0.0.body.layer3.0.conv1#0.input/0` | 1×128×16×16 | float32 | 0 / 4.2704 | 0.154606 / 0.281557 |
| `backbones.0.0.body.layer3.0.conv1#0.output` | 1×256×8×8 | float32 | -4.17212 / 4.22087 | -0.370036 / 0.589486 |
| `backbones.0.0.body.layer3.0.bn1#0.input/0` | 1×256×8×8 | float32 | -4.17212 / 4.22087 | -0.370036 / 0.589486 |
| `backbones.0.0.body.layer3.0.bn1#0.output` | 1×256×8×8 | float32 | -2.17268 / 3.05544 | -0.14521 / 0.330988 |
| `backbones.0.0.body.layer3.0.relu#0.input/0` | 1×256×8×8 | float32 | 0 / 3.05544 | 0.0666933 / 0.157812 |
| `backbones.0.0.body.layer3.0.relu#0.output` | 1×256×8×8 | float32 | 0 / 3.05544 | 0.0666933 / 0.157812 |
| `backbones.0.0.body.layer3.0.conv2#0.input/0` | 1×256×8×8 | float32 | 0 / 3.05544 | 0.0666933 / 0.157812 |
| `backbones.0.0.body.layer3.0.conv2#0.output` | 1×256×8×8 | float32 | -2.27295 / 2.7712 | -0.0939043 / 0.327505 |
| `backbones.0.0.body.layer3.0.bn2#0.input/0` | 1×256×8×8 | float32 | -2.27295 / 2.7712 | -0.0939043 / 0.327505 |
| `backbones.0.0.body.layer3.0.bn2#0.output` | 1×256×8×8 | float32 | -2.0056 / 4.39352 | 0.00703474 / 0.321601 |
| `backbones.0.0.body.layer3.0.downsample.0#0.input/0` | 1×128×16×16 | float32 | 0 / 4.2704 | 0.154606 / 0.281557 |
| `backbones.0.0.body.layer3.0.downsample.0#0.output` | 1×256×8×8 | float32 | -1.67936 / 1.5014 | -0.0570987 / 0.157401 |
| `backbones.0.0.body.layer3.0.downsample.1#0.input/0` | 1×256×8×8 | float32 | -1.67936 / 1.5014 | -0.0570987 / 0.157401 |
| `backbones.0.0.body.layer3.0.downsample.1#0.output` | 1×256×8×8 | float32 | -1.42111 / 1.11364 | -0.0380608 / 0.138018 |
| `backbones.0.0.body.layer3.0.downsample#0.input/0` | 1×128×16×16 | float32 | 0 / 4.2704 | 0.154606 / 0.281557 |
| `backbones.0.0.body.layer3.0.downsample#0.output` | 1×256×8×8 | float32 | -1.42111 / 1.11364 | -0.0380608 / 0.138018 |
| `backbones.0.0.body.layer3.0.relu#1.input/0` | 1×256×8×8 | float32 | 0 / 4.94858 | 0.123796 / 0.207324 |
| `backbones.0.0.body.layer3.0.relu#1.output` | 1×256×8×8 | float32 | 0 / 4.94858 | 0.123796 / 0.207324 |
| `backbones.0.0.body.layer3.0#0.input/0` | 1×128×16×16 | float32 | 0 / 4.2704 | 0.154606 / 0.281557 |
| `backbones.0.0.body.layer3.0#0.output` | 1×256×8×8 | float32 | 0 / 4.94858 | 0.123796 / 0.207324 |
| `backbones.0.0.body.layer3.1.conv1#0.input/0` | 1×256×8×8 | float32 | 0 / 4.94858 | 0.123796 / 0.207324 |
| `backbones.0.0.body.layer3.1.conv1#0.output` | 1×256×8×8 | float32 | -3.23415 / 2.54092 | -0.370578 / 0.526861 |
| `backbones.0.0.body.layer3.1.bn1#0.input/0` | 1×256×8×8 | float32 | -3.23415 / 2.54092 | -0.370578 / 0.526861 |
| `backbones.0.0.body.layer3.1.bn1#0.output` | 1×256×8×8 | float32 | -1.91485 / 1.87496 | -0.218306 / 0.320586 |
| `backbones.0.0.body.layer3.1.relu#0.input/0` | 1×256×8×8 | float32 | 0 / 1.87496 | 0.0370735 / 0.102128 |
| `backbones.0.0.body.layer3.1.relu#0.output` | 1×256×8×8 | float32 | 0 / 1.87496 | 0.0370735 / 0.102128 |
| `backbones.0.0.body.layer3.1.conv2#0.input/0` | 1×256×8×8 | float32 | 0 / 1.87496 | 0.0370735 / 0.102128 |
| `backbones.0.0.body.layer3.1.conv2#0.output` | 1×256×8×8 | float32 | -1.24512 / 0.902757 | -0.0947435 / 0.178652 |
| `backbones.0.0.body.layer3.1.bn2#0.input/0` | 1×256×8×8 | float32 | -1.24512 / 0.902757 | -0.0947435 / 0.178652 |
| `backbones.0.0.body.layer3.1.bn2#0.output` | 1×256×8×8 | float32 | -3.02369 / 1.80327 | -0.18572 / 0.317144 |
| `backbones.0.0.body.layer3.1.relu#1.input/0` | 1×256×8×8 | float32 | 0 / 3.81804 | 0.114138 / 0.21334 |
| `backbones.0.0.body.layer3.1.relu#1.output` | 1×256×8×8 | float32 | 0 / 3.81804 | 0.114138 / 0.21334 |
| `backbones.0.0.body.layer3.1#0.input/0` | 1×256×8×8 | float32 | 0 / 4.94858 | 0.123796 / 0.207324 |
| `backbones.0.0.body.layer3.1#0.output` | 1×256×8×8 | float32 | 0 / 3.81804 | 0.114138 / 0.21334 |
| `backbones.0.0.body.layer3#0.input/0` | 1×128×16×16 | float32 | 0 / 4.2704 | 0.154606 / 0.281557 |
| `backbones.0.0.body.layer3#0.output` | 1×256×8×8 | float32 | 0 / 3.81804 | 0.114138 / 0.21334 |
| `backbones.0.0.body.layer4.0.conv1#0.input/0` | 1×256×8×8 | float32 | 0 / 3.81804 | 0.114138 / 0.21334 |
| `backbones.0.0.body.layer4.0.conv1#0.output` | 1×512×4×4 | float32 | -2.65831 / 2.55514 | -0.367021 / 0.421861 |
| `backbones.0.0.body.layer4.0.bn1#0.input/0` | 1×512×4×4 | float32 | -2.65831 / 2.55514 | -0.367021 / 0.421861 |
| `backbones.0.0.body.layer4.0.bn1#0.output` | 1×512×4×4 | float32 | -1.55574 / 1.8484 | -0.191234 / 0.25828 |
| `backbones.0.0.body.layer4.0.relu#0.input/0` | 1×512×4×4 | float32 | 0 / 1.8484 | 0.0316629 / 0.101636 |
| `backbones.0.0.body.layer4.0.relu#0.output` | 1×512×4×4 | float32 | 0 / 1.8484 | 0.0316629 / 0.101636 |
| `backbones.0.0.body.layer4.0.conv2#0.input/0` | 1×512×4×4 | float32 | 0 / 1.8484 | 0.0316629 / 0.101636 |
| `backbones.0.0.body.layer4.0.conv2#0.output` | 1×512×4×4 | float32 | -1.02917 / 0.814091 | -0.132817 / 0.173743 |
| `backbones.0.0.body.layer4.0.bn2#0.input/0` | 1×512×4×4 | float32 | -1.02917 / 0.814091 | -0.132817 / 0.173743 |
| `backbones.0.0.body.layer4.0.bn2#0.output` | 1×512×4×4 | float32 | -2.8306 / 2.67045 | -0.162477 / 0.476189 |
| `backbones.0.0.body.layer4.0.downsample.0#0.input/0` | 1×256×8×8 | float32 | 0 / 3.81804 | 0.114138 / 0.21334 |
| `backbones.0.0.body.layer4.0.downsample.0#0.output` | 1×512×4×4 | float32 | -1.06716 / 1.21266 | -0.0502466 / 0.168172 |
| `backbones.0.0.body.layer4.0.downsample.1#0.input/0` | 1×512×4×4 | float32 | -1.06716 / 1.21266 | -0.0502466 / 0.168172 |
| `backbones.0.0.body.layer4.0.downsample.1#0.output` | 1×512×4×4 | float32 | -2.17432 / 2.2119 | -0.206863 / 0.266061 |
| `backbones.0.0.body.layer4.0.downsample#0.input/0` | 1×256×8×8 | float32 | 0 / 3.81804 | 0.114138 / 0.21334 |
| `backbones.0.0.body.layer4.0.downsample#0.output` | 1×512×4×4 | float32 | -2.17432 / 2.2119 | -0.206863 / 0.266061 |
| `backbones.0.0.body.layer4.0.relu#1.input/0` | 1×512×4×4 | float32 | 0 / 4.53225 | 0.0835008 / 0.244414 |
| `backbones.0.0.body.layer4.0.relu#1.output` | 1×512×4×4 | float32 | 0 / 4.53225 | 0.0835008 / 0.244414 |
| `backbones.0.0.body.layer4.0#0.input/0` | 1×256×8×8 | float32 | 0 / 3.81804 | 0.114138 / 0.21334 |
| `backbones.0.0.body.layer4.0#0.output` | 1×512×4×4 | float32 | 0 / 4.53225 | 0.0835008 / 0.244414 |
| `backbones.0.0.body.layer4.1.conv1#0.input/0` | 1×512×4×4 | float32 | 0 / 4.53225 | 0.0835008 / 0.244414 |
| `backbones.0.0.body.layer4.1.conv1#0.output` | 1×512×4×4 | float32 | -2.48472 / 3.49959 | -0.521204 / 0.424357 |
| `backbones.0.0.body.layer4.1.bn1#0.input/0` | 1×512×4×4 | float32 | -2.48472 / 3.49959 | -0.521204 / 0.424357 |
| `backbones.0.0.body.layer4.1.bn1#0.output` | 1×512×4×4 | float32 | -1.93454 / 1.50837 | -0.182386 / 0.329495 |
| `backbones.0.0.body.layer4.1.relu#0.input/0` | 1×512×4×4 | float32 | 0 / 1.50837 | 0.0509573 / 0.122501 |
| `backbones.0.0.body.layer4.1.relu#0.output` | 1×512×4×4 | float32 | 0 / 1.50837 | 0.0509573 / 0.122501 |
| `backbones.0.0.body.layer4.1.conv2#0.input/0` | 1×512×4×4 | float32 | 0 / 1.50837 | 0.0509573 / 0.122501 |
| `backbones.0.0.body.layer4.1.conv2#0.output` | 1×512×4×4 | float32 | -0.711124 / 0.510433 | -0.0923048 / 0.138594 |
| `backbones.0.0.body.layer4.1.bn2#0.input/0` | 1×512×4×4 | float32 | -0.711124 / 0.510433 | -0.0923048 / 0.138594 |
| `backbones.0.0.body.layer4.1.bn2#0.output` | 1×512×4×4 | float32 | -9.6123 / 9.93469 | -0.717186 / 2.2565 |
| `backbones.0.0.body.layer4.1.relu#1.input/0` | 1×512×4×4 | float32 | 0 / 11.3645 | 0.592843 / 1.21465 |
| `backbones.0.0.body.layer4.1.relu#1.output` | 1×512×4×4 | float32 | 0 / 11.3645 | 0.592843 / 1.21465 |
| `backbones.0.0.body.layer4.1#0.input/0` | 1×512×4×4 | float32 | 0 / 4.53225 | 0.0835008 / 0.244414 |
| `backbones.0.0.body.layer4.1#0.output` | 1×512×4×4 | float32 | 0 / 11.3645 | 0.592843 / 1.21465 |
| `backbones.0.0.body.layer4#0.input/0` | 1×256×8×8 | float32 | 0 / 3.81804 | 0.114138 / 0.21334 |
| `backbones.0.0.body.layer4#0.output` | 1×512×4×4 | float32 | 0 / 11.3645 | 0.592843 / 1.21465 |
| `backbones.0.0.body#0.input/0` | 1×3×128×128 | float32 | -1.98091 / 2.53978 | 1.84245 / 0.987738 |
| `backbones.0.0.body#0.output/0` | 1×512×4×4 | float32 | 0 / 11.3645 | 0.592843 / 1.21465 |
| `backbones.0.0#0.input/0` | 1×3×128×128 | float32 | -1.98091 / 2.53978 | 1.84245 / 0.987738 |
| `backbones.0.0#0.output/0` | 1×512×4×4 | float32 | 0 / 11.3645 | 0.592843 / 1.21465 |
| `backbones.0.1#0.input/0` | 1×512×4×4 | float32 | 0 / 11.3645 | 0.592843 / 1.21465 |
| `backbones.0.1#0.output` | 1×256×4×4 | float32 | -1 / 1 | 0.486458 / 0.513184 |
| `backbones.0#0.input/0` | 1×3×128×128 | float32 | -1.98091 / 2.53978 | 1.84245 / 0.987738 |
| `backbones.0#0.output/0/0` | 1×512×4×4 | float32 | 0 / 11.3645 | 0.592843 / 1.21465 |
| `backbones.0#0.output/1/0` | 1×256×4×4 | float32 | -1 / 1 | 0.486458 / 0.513184 |
| `input_proj#0.input/0` | 1×512×4×4 | float32 | 0 / 11.3645 | 0.592843 / 1.21465 |
| `input_proj#0.output` | 1×256×4×4 | float32 | -4.5455 / 5.09214 | -0.0690341 / 0.88245 |
| `backbones.0.0.body.conv1#1.input/0` | 1×3×128×128 | float32 | -1.89566 / 2.53978 | 1.72197 / 1.20048 |
| `backbones.0.0.body.conv1#1.output` | 1×64×64×64 | float32 | -29.7954 / 30.8089 | -0.0142534 / 2.42998 |
| `backbones.0.0.body.bn1#1.input/0` | 1×64×64×64 | float32 | -29.7954 / 30.8089 | -0.0142534 / 2.42998 |
| `backbones.0.0.body.bn1#1.output` | 1×64×64×64 | float32 | -3.15795 / 3.89235 | 0.161507 / 0.527504 |
| `backbones.0.0.body.relu#1.input/0` | 1×64×64×64 | float32 | 0 / 3.89235 | 0.278685 / 0.297724 |
| `backbones.0.0.body.relu#1.output` | 1×64×64×64 | float32 | 0 / 3.89235 | 0.278685 / 0.297724 |
| `backbones.0.0.body.maxpool#1.input/0` | 1×64×64×64 | float32 | 0 / 3.89235 | 0.278685 / 0.297724 |
| `backbones.0.0.body.maxpool#1.output` | 1×64×32×32 | float32 | 0 / 3.89235 | 0.329511 / 0.365449 |
| `backbones.0.0.body.layer1.0.conv1#1.input/0` | 1×64×32×32 | float32 | 0 / 3.89235 | 0.329511 / 0.365449 |
| `backbones.0.0.body.layer1.0.conv1#1.output` | 1×64×32×32 | float32 | -14.7909 / 5.82156 | -0.800345 / 1.16671 |
| `backbones.0.0.body.layer1.0.bn1#1.input/0` | 1×64×32×32 | float32 | -14.7909 / 5.82156 | -0.800345 / 1.16671 |
| `backbones.0.0.body.layer1.0.bn1#1.output` | 1×64×32×32 | float32 | -6.19882 / 2.11831 | 0.022106 / 0.474232 |
| `backbones.0.0.body.layer1.0.relu#2.input/0` | 1×64×32×32 | float32 | 0 / 2.11831 | 0.17402 / 0.16007 |
| `backbones.0.0.body.layer1.0.relu#2.output` | 1×64×32×32 | float32 | 0 / 2.11831 | 0.17402 / 0.16007 |
| `backbones.0.0.body.layer1.0.conv2#1.input/0` | 1×64×32×32 | float32 | 0 / 2.11831 | 0.17402 / 0.16007 |
| `backbones.0.0.body.layer1.0.conv2#1.output` | 1×64×32×32 | float32 | -3.70455 / 2.73993 | -0.0701032 / 0.540433 |
| `backbones.0.0.body.layer1.0.bn2#1.input/0` | 1×64×32×32 | float32 | -3.70455 / 2.73993 | -0.0701032 / 0.540433 |
| `backbones.0.0.body.layer1.0.bn2#1.output` | 1×64×32×32 | float32 | -4.1749 / 4.23128 | 0.00787105 / 0.475314 |
| `backbones.0.0.body.layer1.0.relu#3.input/0` | 1×64×32×32 | float32 | 0 / 4.53553 | 0.395677 / 0.385657 |
| `backbones.0.0.body.layer1.0.relu#3.output` | 1×64×32×32 | float32 | 0 / 4.53553 | 0.395677 / 0.385657 |
| `backbones.0.0.body.layer1.0#1.input/0` | 1×64×32×32 | float32 | 0 / 3.89235 | 0.329511 / 0.365449 |
| `backbones.0.0.body.layer1.0#1.output` | 1×64×32×32 | float32 | 0 / 4.53553 | 0.395677 / 0.385657 |
| `backbones.0.0.body.layer1.1.conv1#1.input/0` | 1×64×32×32 | float32 | 0 / 4.53553 | 0.395677 / 0.385657 |
| `backbones.0.0.body.layer1.1.conv1#1.output` | 1×64×32×32 | float32 | -8.46018 / 5.45495 | -0.497103 / 0.975921 |
| `backbones.0.0.body.layer1.1.bn1#1.input/0` | 1×64×32×32 | float32 | -8.46018 / 5.45495 | -0.497103 / 0.975921 |
| `backbones.0.0.body.layer1.1.bn1#1.output` | 1×64×32×32 | float32 | -3.00559 / 2.1868 | -0.0224487 / 0.38364 |
| `backbones.0.0.body.layer1.1.relu#2.input/0` | 1×64×32×32 | float32 | 0 / 2.1868 | 0.126537 / 0.160653 |
| `backbones.0.0.body.layer1.1.relu#2.output` | 1×64×32×32 | float32 | 0 / 2.1868 | 0.126537 / 0.160653 |
| `backbones.0.0.body.layer1.1.conv2#1.input/0` | 1×64×32×32 | float32 | 0 / 2.1868 | 0.126537 / 0.160653 |
| `backbones.0.0.body.layer1.1.conv2#1.output` | 1×64×32×32 | float32 | -2.14757 / 2.17061 | -0.0183684 / 0.358489 |
| `backbones.0.0.body.layer1.1.bn2#1.input/0` | 1×64×32×32 | float32 | -2.14757 / 2.17061 | -0.0183684 / 0.358489 |
| `backbones.0.0.body.layer1.1.bn2#1.output` | 1×64×32×32 | float32 | -4.26589 / 3.22031 | 0.00282082 / 0.440293 |
| `backbones.0.0.body.layer1.1.relu#3.input/0` | 1×64×32×32 | float32 | 0 / 5.72902 | 0.476484 / 0.476699 |
| `backbones.0.0.body.layer1.1.relu#3.output` | 1×64×32×32 | float32 | 0 / 5.72902 | 0.476484 / 0.476699 |
| `backbones.0.0.body.layer1.1#1.input/0` | 1×64×32×32 | float32 | 0 / 4.53553 | 0.395677 / 0.385657 |
| `backbones.0.0.body.layer1.1#1.output` | 1×64×32×32 | float32 | 0 / 5.72902 | 0.476484 / 0.476699 |
| `backbones.0.0.body.layer1#1.input/0` | 1×64×32×32 | float32 | 0 / 3.89235 | 0.329511 / 0.365449 |
| `backbones.0.0.body.layer1#1.output` | 1×64×32×32 | float32 | 0 / 5.72902 | 0.476484 / 0.476699 |
| `backbones.0.0.body.layer2.0.conv1#1.input/0` | 1×64×32×32 | float32 | 0 / 5.72902 | 0.476484 / 0.476699 |
| `backbones.0.0.body.layer2.0.conv1#1.output` | 1×128×16×16 | float32 | -6.72854 / 4.87209 | -0.291892 / 0.80891 |
| `backbones.0.0.body.layer2.0.bn1#1.input/0` | 1×128×16×16 | float32 | -6.72854 / 4.87209 | -0.291892 / 0.80891 |
| `backbones.0.0.body.layer2.0.bn1#1.output` | 1×128×16×16 | float32 | -2.56269 / 2.24809 | -0.0675235 / 0.290147 |
| `backbones.0.0.body.layer2.0.relu#2.input/0` | 1×128×16×16 | float32 | 0 / 2.24809 | 0.0655076 / 0.150289 |
| `backbones.0.0.body.layer2.0.relu#2.output` | 1×128×16×16 | float32 | 0 / 2.24809 | 0.0655076 / 0.150289 |
| `backbones.0.0.body.layer2.0.conv2#1.input/0` | 1×128×16×16 | float32 | 0 / 2.24809 | 0.0655076 / 0.150289 |
| `backbones.0.0.body.layer2.0.conv2#1.output` | 1×128×16×16 | float32 | -2.63907 / 1.9047 | -0.193066 / 0.311494 |
| `backbones.0.0.body.layer2.0.bn2#1.input/0` | 1×128×16×16 | float32 | -2.63907 / 1.9047 | -0.193066 / 0.311494 |
| `backbones.0.0.body.layer2.0.bn2#1.output` | 1×128×16×16 | float32 | -2.78424 / 2.57395 | 0.01323 / 0.342387 |
| `backbones.0.0.body.layer2.0.downsample.0#1.input/0` | 1×64×32×32 | float32 | 0 / 5.72902 | 0.476484 / 0.476699 |
| `backbones.0.0.body.layer2.0.downsample.0#1.output` | 1×128×16×16 | float32 | -2.82485 / 3.5953 | -0.116193 / 0.438246 |
| `backbones.0.0.body.layer2.0.downsample.1#1.input/0` | 1×128×16×16 | float32 | -2.82485 / 3.5953 | -0.116193 / 0.438246 |
| `backbones.0.0.body.layer2.0.downsample.1#1.output` | 1×128×16×16 | float32 | -2.53986 / 1.75575 | -0.041991 / 0.242232 |
| `backbones.0.0.body.layer2.0.downsample#1.input/0` | 1×64×32×32 | float32 | 0 / 5.72902 | 0.476484 / 0.476699 |
| `backbones.0.0.body.layer2.0.downsample#1.output` | 1×128×16×16 | float32 | -2.53986 / 1.75575 | -0.041991 / 0.242232 |
| `backbones.0.0.body.layer2.0.relu#3.input/0` | 1×128×16×16 | float32 | 0 / 2.69219 | 0.147651 / 0.241206 |
| `backbones.0.0.body.layer2.0.relu#3.output` | 1×128×16×16 | float32 | 0 / 2.69219 | 0.147651 / 0.241206 |
| `backbones.0.0.body.layer2.0#1.input/0` | 1×64×32×32 | float32 | 0 / 5.72902 | 0.476484 / 0.476699 |
| `backbones.0.0.body.layer2.0#1.output` | 1×128×16×16 | float32 | 0 / 2.69219 | 0.147651 / 0.241206 |
| `backbones.0.0.body.layer2.1.conv1#1.input/0` | 1×128×16×16 | float32 | 0 / 2.69219 | 0.147651 / 0.241206 |
| `backbones.0.0.body.layer2.1.conv1#1.output` | 1×128×16×16 | float32 | -3.70459 / 2.90413 | -0.216505 / 0.534276 |
| `backbones.0.0.body.layer2.1.bn1#1.input/0` | 1×128×16×16 | float32 | -3.70459 / 2.90413 | -0.216505 / 0.534276 |
| `backbones.0.0.body.layer2.1.bn1#1.output` | 1×128×16×16 | float32 | -2.58154 / 1.89039 | -0.154827 / 0.312289 |
| `backbones.0.0.body.layer2.1.relu#2.input/0` | 1×128×16×16 | float32 | 0 / 1.89039 | 0.0474392 / 0.124725 |
| `backbones.0.0.body.layer2.1.relu#2.output` | 1×128×16×16 | float32 | 0 / 1.89039 | 0.0474392 / 0.124725 |
| `backbones.0.0.body.layer2.1.conv2#1.input/0` | 1×128×16×16 | float32 | 0 / 1.89039 | 0.0474392 / 0.124725 |
| `backbones.0.0.body.layer2.1.conv2#1.output` | 1×128×16×16 | float32 | -1.65292 / 1.40693 | -0.0731515 / 0.230565 |
| `backbones.0.0.body.layer2.1.bn2#1.input/0` | 1×128×16×16 | float32 | -1.65292 / 1.40693 | -0.0731515 / 0.230565 |
| `backbones.0.0.body.layer2.1.bn2#1.output` | 1×128×16×16 | float32 | -3.97067 / 2.5412 | -0.168624 / 0.363934 |
| `backbones.0.0.body.layer2.1.relu#3.input/0` | 1×128×16×16 | float32 | 0 / 3.98016 | 0.152 / 0.279728 |
| `backbones.0.0.body.layer2.1.relu#3.output` | 1×128×16×16 | float32 | 0 / 3.98016 | 0.152 / 0.279728 |
| `backbones.0.0.body.layer2.1#1.input/0` | 1×128×16×16 | float32 | 0 / 2.69219 | 0.147651 / 0.241206 |
| `backbones.0.0.body.layer2.1#1.output` | 1×128×16×16 | float32 | 0 / 3.98016 | 0.152 / 0.279728 |
| `backbones.0.0.body.layer2#1.input/0` | 1×64×32×32 | float32 | 0 / 5.72902 | 0.476484 / 0.476699 |
| `backbones.0.0.body.layer2#1.output` | 1×128×16×16 | float32 | 0 / 3.98016 | 0.152 / 0.279728 |
| `backbones.0.0.body.layer3.0.conv1#1.input/0` | 1×128×16×16 | float32 | 0 / 3.98016 | 0.152 / 0.279728 |
| `backbones.0.0.body.layer3.0.conv1#1.output` | 1×256×8×8 | float32 | -4.10619 / 3.34438 | -0.340661 / 0.60312 |
| `backbones.0.0.body.layer3.0.bn1#1.input/0` | 1×256×8×8 | float32 | -4.10619 / 3.34438 | -0.340661 / 0.60312 |
| `backbones.0.0.body.layer3.0.bn1#1.output` | 1×256×8×8 | float32 | -1.7151 / 2.4343 | -0.126282 / 0.341205 |
| `backbones.0.0.body.layer3.0.relu#2.input/0` | 1×256×8×8 | float32 | 0 / 2.4343 | 0.077472 / 0.169919 |
| `backbones.0.0.body.layer3.0.relu#2.output` | 1×256×8×8 | float32 | 0 / 2.4343 | 0.077472 / 0.169919 |
| `backbones.0.0.body.layer3.0.conv2#1.input/0` | 1×256×8×8 | float32 | 0 / 2.4343 | 0.077472 / 0.169919 |
| `backbones.0.0.body.layer3.0.conv2#1.output` | 1×256×8×8 | float32 | -2.34453 / 1.97962 | -0.0934207 / 0.344551 |
| `backbones.0.0.body.layer3.0.bn2#1.input/0` | 1×256×8×8 | float32 | -2.34453 / 1.97962 | -0.0934207 / 0.344551 |
| `backbones.0.0.body.layer3.0.bn2#1.output` | 1×256×8×8 | float32 | -1.99933 / 4.38766 | 0.00876386 / 0.347281 |
| `backbones.0.0.body.layer3.0.downsample.0#1.input/0` | 1×128×16×16 | float32 | 0 / 3.98016 | 0.152 / 0.279728 |
| `backbones.0.0.body.layer3.0.downsample.0#1.output` | 1×256×8×8 | float32 | -1.52892 / 0.866884 | -0.0565684 / 0.147657 |
| `backbones.0.0.body.layer3.0.downsample.1#1.input/0` | 1×256×8×8 | float32 | -1.52892 / 0.866884 | -0.0565684 / 0.147657 |
| `backbones.0.0.body.layer3.0.downsample.1#1.output` | 1×256×8×8 | float32 | -1.47405 / 0.638387 | -0.0384846 / 0.134381 |
| `backbones.0.0.body.layer3.0.downsample#1.input/0` | 1×128×16×16 | float32 | 0 / 3.98016 | 0.152 / 0.279728 |
| `backbones.0.0.body.layer3.0.downsample#1.output` | 1×256×8×8 | float32 | -1.47405 / 0.638387 | -0.0384846 / 0.134381 |
| `backbones.0.0.body.layer3.0.relu#3.input/0` | 1×256×8×8 | float32 | 0 / 3.99418 | 0.131401 / 0.223733 |
| `backbones.0.0.body.layer3.0.relu#3.output` | 1×256×8×8 | float32 | 0 / 3.99418 | 0.131401 / 0.223733 |
| `backbones.0.0.body.layer3.0#1.input/0` | 1×128×16×16 | float32 | 0 / 3.98016 | 0.152 / 0.279728 |
| `backbones.0.0.body.layer3.0#1.output` | 1×256×8×8 | float32 | 0 / 3.99418 | 0.131401 / 0.223733 |
| `backbones.0.0.body.layer3.1.conv1#1.input/0` | 1×256×8×8 | float32 | 0 / 3.99418 | 0.131401 / 0.223733 |
| `backbones.0.0.body.layer3.1.conv1#1.output` | 1×256×8×8 | float32 | -2.86431 / 2.87188 | -0.337674 / 0.537154 |
| `backbones.0.0.body.layer3.1.bn1#1.input/0` | 1×256×8×8 | float32 | -2.86431 / 2.87188 | -0.337674 / 0.537154 |
| `backbones.0.0.body.layer3.1.bn1#1.output` | 1×256×8×8 | float32 | -2.12378 / 1.9642 | -0.192546 / 0.337143 |
| `backbones.0.0.body.layer3.1.relu#2.input/0` | 1×256×8×8 | float32 | 0 / 1.9642 | 0.052767 / 0.134861 |
| `backbones.0.0.body.layer3.1.relu#2.output` | 1×256×8×8 | float32 | 0 / 1.9642 | 0.052767 / 0.134861 |
| `backbones.0.0.body.layer3.1.conv2#1.input/0` | 1×256×8×8 | float32 | 0 / 1.9642 | 0.052767 / 0.134861 |
| `backbones.0.0.body.layer3.1.conv2#1.output` | 1×256×8×8 | float32 | -1.81967 / 1.37929 | -0.14775 / 0.244001 |
| `backbones.0.0.body.layer3.1.bn2#1.input/0` | 1×256×8×8 | float32 | -1.81967 / 1.37929 | -0.14775 / 0.244001 |
| `backbones.0.0.body.layer3.1.bn2#1.output` | 1×256×8×8 | float32 | -4.0766 / 2.06888 | -0.282876 / 0.435701 |
| `backbones.0.0.body.layer3.1.relu#3.input/0` | 1×256×8×8 | float32 | 0 / 2.73703 | 0.115183 / 0.230858 |
| `backbones.0.0.body.layer3.1.relu#3.output` | 1×256×8×8 | float32 | 0 / 2.73703 | 0.115183 / 0.230858 |
| `backbones.0.0.body.layer3.1#1.input/0` | 1×256×8×8 | float32 | 0 / 3.99418 | 0.131401 / 0.223733 |
| `backbones.0.0.body.layer3.1#1.output` | 1×256×8×8 | float32 | 0 / 2.73703 | 0.115183 / 0.230858 |
| `backbones.0.0.body.layer3#1.input/0` | 1×128×16×16 | float32 | 0 / 3.98016 | 0.152 / 0.279728 |
| `backbones.0.0.body.layer3#1.output` | 1×256×8×8 | float32 | 0 / 2.73703 | 0.115183 / 0.230858 |
| `backbones.0.0.body.layer4.0.conv1#1.input/0` | 1×256×8×8 | float32 | 0 / 2.73703 | 0.115183 / 0.230858 |
| `backbones.0.0.body.layer4.0.conv1#1.output` | 1×512×4×4 | float32 | -3.08013 / 2.18838 | -0.327167 / 0.417761 |
| `backbones.0.0.body.layer4.0.bn1#1.input/0` | 1×512×4×4 | float32 | -3.08013 / 2.18838 | -0.327167 / 0.417761 |
| `backbones.0.0.body.layer4.0.bn1#1.output` | 1×512×4×4 | float32 | -1.60393 / 1.27149 | -0.162108 / 0.263022 |
| `backbones.0.0.body.layer4.0.relu#2.input/0` | 1×512×4×4 | float32 | 0 / 1.27149 | 0.0393244 / 0.10607 |
| `backbones.0.0.body.layer4.0.relu#2.output` | 1×512×4×4 | float32 | 0 / 1.27149 | 0.0393244 / 0.10607 |
| `backbones.0.0.body.layer4.0.conv2#1.input/0` | 1×512×4×4 | float32 | 0 / 1.27149 | 0.0393244 / 0.10607 |
| `backbones.0.0.body.layer4.0.conv2#1.output` | 1×512×4×4 | float32 | -1.0908 / 0.771425 | -0.142707 / 0.176245 |
| `backbones.0.0.body.layer4.0.bn2#1.input/0` | 1×512×4×4 | float32 | -1.0908 / 0.771425 | -0.142707 / 0.176245 |
| `backbones.0.0.body.layer4.0.bn2#1.output` | 1×512×4×4 | float32 | -2.38445 / 2.18209 | -0.190456 / 0.482426 |
| `backbones.0.0.body.layer4.0.downsample.0#1.input/0` | 1×256×8×8 | float32 | 0 / 2.73703 | 0.115183 / 0.230858 |
| `backbones.0.0.body.layer4.0.downsample.0#1.output` | 1×512×4×4 | float32 | -1.13293 / 1.29145 | -0.0568035 / 0.209879 |
| `backbones.0.0.body.layer4.0.downsample.1#1.input/0` | 1×512×4×4 | float32 | -1.13293 / 1.29145 | -0.0568035 / 0.209879 |
| `backbones.0.0.body.layer4.0.downsample.1#1.output` | 1×512×4×4 | float32 | -2.36072 / 2.25813 | -0.217447 / 0.33585 |
| `backbones.0.0.body.layer4.0.downsample#1.input/0` | 1×256×8×8 | float32 | 0 / 2.73703 | 0.115183 / 0.230858 |
| `backbones.0.0.body.layer4.0.downsample#1.output` | 1×512×4×4 | float32 | -2.36072 / 2.25813 | -0.217447 / 0.33585 |
| `backbones.0.0.body.layer4.0.relu#3.input/0` | 1×512×4×4 | float32 | 0 / 2.54809 | 0.060495 / 0.180917 |
| `backbones.0.0.body.layer4.0.relu#3.output` | 1×512×4×4 | float32 | 0 / 2.54809 | 0.060495 / 0.180917 |
| `backbones.0.0.body.layer4.0#1.input/0` | 1×256×8×8 | float32 | 0 / 2.73703 | 0.115183 / 0.230858 |
| `backbones.0.0.body.layer4.0#1.output` | 1×512×4×4 | float32 | 0 / 2.54809 | 0.060495 / 0.180917 |
| `backbones.0.0.body.layer4.1.conv1#1.input/0` | 1×512×4×4 | float32 | 0 / 2.54809 | 0.060495 / 0.180917 |
| `backbones.0.0.body.layer4.1.conv1#1.output` | 1×512×4×4 | float32 | -1.91175 / 2.33044 | -0.406914 / 0.318507 |
| `backbones.0.0.body.layer4.1.bn1#1.input/0` | 1×512×4×4 | float32 | -1.91175 / 2.33044 | -0.406914 / 0.318507 |
| `backbones.0.0.body.layer4.1.bn1#1.output` | 1×512×4×4 | float32 | -1.83302 / 0.932409 | -0.0916493 / 0.252935 |
| `backbones.0.0.body.layer4.1.relu#2.input/0` | 1×512×4×4 | float32 | 0 / 0.932409 | 0.0556766 / 0.105483 |
| `backbones.0.0.body.layer4.1.relu#2.output` | 1×512×4×4 | float32 | 0 / 0.932409 | 0.0556766 / 0.105483 |
| `backbones.0.0.body.layer4.1.conv2#1.input/0` | 1×512×4×4 | float32 | 0 / 0.932409 | 0.0556766 / 0.105483 |
| `backbones.0.0.body.layer4.1.conv2#1.output` | 1×512×4×4 | float32 | -0.662249 / 0.66973 | -0.093641 / 0.137476 |
| `backbones.0.0.body.layer4.1.bn2#1.input/0` | 1×512×4×4 | float32 | -0.662249 / 0.66973 | -0.093641 / 0.137476 |
| `backbones.0.0.body.layer4.1.bn2#1.output` | 1×512×4×4 | float32 | -10.3671 / 11.8368 | -0.747385 / 2.25971 |
| `backbones.0.0.body.layer4.1.relu#3.input/0` | 1×512×4×4 | float32 | 0 / 13.1105 | 0.590929 / 1.20843 |
| `backbones.0.0.body.layer4.1.relu#3.output` | 1×512×4×4 | float32 | 0 / 13.1105 | 0.590929 / 1.20843 |
| `backbones.0.0.body.layer4.1#1.input/0` | 1×512×4×4 | float32 | 0 / 2.54809 | 0.060495 / 0.180917 |
| `backbones.0.0.body.layer4.1#1.output` | 1×512×4×4 | float32 | 0 / 13.1105 | 0.590929 / 1.20843 |
| `backbones.0.0.body.layer4#1.input/0` | 1×256×8×8 | float32 | 0 / 2.73703 | 0.115183 / 0.230858 |
| `backbones.0.0.body.layer4#1.output` | 1×512×4×4 | float32 | 0 / 13.1105 | 0.590929 / 1.20843 |
| `backbones.0.0.body#1.input/0` | 1×3×128×128 | float32 | -1.89566 / 2.53978 | 1.72197 / 1.20048 |
| `backbones.0.0.body#1.output/0` | 1×512×4×4 | float32 | 0 / 13.1105 | 0.590929 / 1.20843 |
| `backbones.0.0#1.input/0` | 1×3×128×128 | float32 | -1.89566 / 2.53978 | 1.72197 / 1.20048 |
| `backbones.0.0#1.output/0` | 1×512×4×4 | float32 | 0 / 13.1105 | 0.590929 / 1.20843 |
| `backbones.0.1#1.input/0` | 1×512×4×4 | float32 | 0 / 13.1105 | 0.590929 / 1.20843 |
| `backbones.0.1#1.output` | 1×256×4×4 | float32 | -1 / 1 | 0.486458 / 0.513184 |
| `backbones.0#1.input/0` | 1×3×128×128 | float32 | -1.89566 / 2.53978 | 1.72197 / 1.20048 |
| `backbones.0#1.output/0/0` | 1×512×4×4 | float32 | 0 / 13.1105 | 0.590929 / 1.20843 |
| `backbones.0#1.output/1/0` | 1×256×4×4 | float32 | -1 / 1 | 0.486458 / 0.513184 |
| `input_proj#1.input/0` | 1×512×4×4 | float32 | 0 / 13.1105 | 0.590929 / 1.20843 |
| `input_proj#1.output` | 1×256×4×4 | float32 | -4.3107 / 3.55532 | -0.104304 / 0.910046 |
| `input_proj_robot_state#0.input/0` | 1×9 | float32 | -2.19627 / 1.80316 | -0.0928506 / 1.19788 |
| `input_proj_robot_state#0.output` | 1×256 | float32 | -2.14861 / 2.09894 | -0.0147599 / 0.771397 |
| `transformer.encoder.layers.0.self_attn#0.input/0` | 34×1×256 | float32 | -4.30526 / 5.1735 | 0.378087 / 1.05377 |
| `transformer.encoder.layers.0.self_attn#0.input/1` | 34×1×256 | float32 | -4.30526 / 5.1735 | 0.378087 / 1.05377 |
| `transformer.encoder.layers.0.self_attn#0.kwargs/value` | 34×1×256 | float32 | -4.5455 / 5.09214 | -0.0818894 / 0.88015 |
| `transformer.encoder.layers.0.self_attn#0.output/0` | 34×1×256 | float32 | -1.66576 / 1.99558 | 0.0360135 / 0.444103 |
| `transformer.encoder.layers.0.self_attn#0.output/1` | 1×34×34 | float32 | 0.00270396 / 0.388504 | 0.0294118 / 0.0452761 |
| `transformer.encoder.layers.0.self_attn#0.Q` | 1×8×34×32 | float32 | -3.70698 / 4.62483 | 0.0208077 / 1.03077 |
| `transformer.encoder.layers.0.self_attn#0.K` | 1×8×34×32 | float32 | -3.81569 / 3.77218 | -0.00179399 / 0.882374 |
| `transformer.encoder.layers.0.self_attn#0.V` | 1×8×34×32 | float32 | -3.25323 / 3.11717 | -0.0406496 / 0.663582 |
| `transformer.encoder.layers.0.self_attn#0.finite_masked_logits` | 9248 | float32 | -7.09249 / 5.62932 | -0.919499 / 1.32756 |
| `transformer.encoder.layers.0.self_attn#0.softmax_before_dropout` | 1×8×34×34 | float32 | 1.14293e-05 / 0.980243 | 0.0294118 / 0.0726896 |
| `transformer.encoder.layers.0.self_attn#0.head_context_before_dropout` | 1×8×34×32 | float32 | -2.44779 / 1.64415 | -0.0261507 / 0.410763 |
| `transformer.encoder.layers.0.self_attn#0.entropy` | 1×8×34 | float32 | 0.157557 / 3.43878 | 2.61855 / 0.87815 |
| `transformer.encoder.layers.0.dropout1#0.input/0` | 34×1×256 | float32 | -1.66576 / 1.99558 | 0.0360135 / 0.444103 |
| `transformer.encoder.layers.0.dropout1#0.output` | 34×1×256 | float32 | -1.66576 / 1.99558 | 0.0360135 / 0.444103 |
| `transformer.encoder.layers.0.norm1#0.input/0` | 34×1×256 | float32 | -5.05383 / 5.66181 | -0.0458759 / 0.986708 |
| `transformer.encoder.layers.0.norm1#0.output` | 34×1×256 | float32 | -3.60318 / 3.92891 | 0.000171444 / 1.00084 |
| `transformer.encoder.layers.0.linear1#0.input/0` | 34×1×256 | float32 | -3.60318 / 3.92891 | 0.000171444 / 1.00084 |
| `transformer.encoder.layers.0.linear1#0.output` | 34×1×1024 | float32 | -2.48526 / 2.28331 | -0.113982 / 0.656633 |
| `transformer.encoder.layers.0.dropout#0.input/0` | 34×1×1024 | float32 | 0 / 2.28331 | 0.207835 / 0.3454 |
| `transformer.encoder.layers.0.dropout#0.output` | 34×1×1024 | float32 | 0 / 2.28331 | 0.207835 / 0.3454 |
| `transformer.encoder.layers.0.linear2#0.input/0` | 34×1×1024 | float32 | 0 / 2.28331 | 0.207835 / 0.3454 |
| `transformer.encoder.layers.0.linear2#0.output` | 34×1×256 | float32 | -1.84816 / 1.96429 | 0.0342747 / 0.531805 |
| `transformer.encoder.layers.0.dropout2#0.input/0` | 34×1×256 | float32 | -1.84816 / 1.96429 | 0.0342747 / 0.531805 |
| `transformer.encoder.layers.0.dropout2#0.output` | 34×1×256 | float32 | -1.84816 / 1.96429 | 0.0342747 / 0.531805 |
| `transformer.encoder.layers.0.norm2#0.input/0` | 34×1×256 | float32 | -4.10151 / 5.58711 | 0.0344462 / 1.1952 |
| `transformer.encoder.layers.0.norm2#0.output` | 34×1×256 | float32 | -3.49364 / 4.47986 | 0.000387483 / 1.00232 |
| `transformer.encoder.layers.0#0.input/0` | 34×1×256 | float32 | -4.5455 / 5.09214 | -0.0818894 / 0.88015 |
| `transformer.encoder.layers.0#0.kwargs/pos` | 34×1×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.encoder.layers.0#0.output` | 34×1×256 | float32 | -3.49364 / 4.47986 | 0.000387483 / 1.00232 |
| `transformer.encoder.layers.1.self_attn#0.input/0` | 34×1×256 | float32 | -4.27251 / 5.18562 | 0.460364 / 1.139 |
| `transformer.encoder.layers.1.self_attn#0.input/1` | 34×1×256 | float32 | -4.27251 / 5.18562 | 0.460364 / 1.139 |
| `transformer.encoder.layers.1.self_attn#0.kwargs/value` | 34×1×256 | float32 | -3.49364 / 4.47986 | 0.000387483 / 1.00232 |
| `transformer.encoder.layers.1.self_attn#0.output/0` | 34×1×256 | float32 | -1.84202 / 1.70209 | 0.0443501 / 0.596263 |
| `transformer.encoder.layers.1.self_attn#0.output/1` | 1×34×34 | float32 | 0.00369541 / 0.217014 | 0.0294118 / 0.0264276 |
| `transformer.encoder.layers.1.self_attn#0.Q` | 1×8×34×32 | float32 | -3.81451 / 3.70049 | -0.00573755 / 1.13645 |
| `transformer.encoder.layers.1.self_attn#0.K` | 1×8×34×32 | float32 | -4.00143 / 3.89391 | -0.00515524 / 0.914784 |
| `transformer.encoder.layers.1.self_attn#0.V` | 1×8×34×32 | float32 | -2.55677 / 2.53575 | 0.0198956 / 0.739816 |
| `transformer.encoder.layers.1.self_attn#0.finite_masked_logits` | 9248 | float32 | -6.06593 / 7.30889 | -0.263211 / 1.72598 |
| `transformer.encoder.layers.1.self_attn#0.softmax_before_dropout` | 1×8×34×34 | float32 | 1.6513e-06 / 0.996617 | 0.0294118 / 0.0585218 |
| `transformer.encoder.layers.1.self_attn#0.head_context_before_dropout` | 1×8×34×32 | float32 | -2.01598 / 1.80914 | 0.018132 / 0.574264 |
| `transformer.encoder.layers.1.self_attn#0.entropy` | 1×8×34 | float32 | 0.0318337 / 3.47093 | 2.76742 / 0.778265 |
| `transformer.encoder.layers.1.dropout1#0.input/0` | 34×1×256 | float32 | -1.84202 / 1.70209 | 0.0443501 / 0.596263 |
| `transformer.encoder.layers.1.dropout1#0.output` | 34×1×256 | float32 | -1.84202 / 1.70209 | 0.0443501 / 0.596263 |
| `transformer.encoder.layers.1.norm1#0.input/0` | 34×1×256 | float32 | -3.55069 / 4.85871 | 0.0447376 / 1.23188 |
| `transformer.encoder.layers.1.norm1#0.output` | 34×1×256 | float32 | -2.94708 / 3.79845 | 9.5938e-05 / 1.00052 |
| `transformer.encoder.layers.1.linear1#0.input/0` | 34×1×256 | float32 | -2.94708 / 3.79845 | 9.5938e-05 / 1.00052 |
| `transformer.encoder.layers.1.linear1#0.output` | 34×1×1024 | float32 | -2.70974 / 2.99973 | -0.0658553 / 0.674214 |
| `transformer.encoder.layers.1.dropout#0.input/0` | 34×1×1024 | float32 | 0 / 2.99973 | 0.236531 / 0.377589 |
| `transformer.encoder.layers.1.dropout#0.output` | 34×1×1024 | float32 | 0 / 2.99973 | 0.236531 / 0.377589 |
| `transformer.encoder.layers.1.linear2#0.input/0` | 34×1×1024 | float32 | 0 / 2.99973 | 0.236531 / 0.377589 |
| `transformer.encoder.layers.1.linear2#0.output` | 34×1×256 | float32 | -1.93969 / 2.17715 | 0.0136381 / 0.610415 |
| `transformer.encoder.layers.1.dropout2#0.input/0` | 34×1×256 | float32 | -1.93969 / 2.17715 | 0.0136381 / 0.610415 |
| `transformer.encoder.layers.1.dropout2#0.output` | 34×1×256 | float32 | -1.93969 / 2.17715 | 0.0136381 / 0.610415 |
| `transformer.encoder.layers.1.norm2#0.input/0` | 34×1×256 | float32 | -3.93463 / 3.93533 | 0.013734 / 1.28619 |
| `transformer.encoder.layers.1.norm2#0.output` | 34×1×256 | float32 | -3.14301 / 3.23291 | 0.000808641 / 1.00102 |
| `transformer.encoder.layers.1#0.input/0` | 34×1×256 | float32 | -3.49364 / 4.47986 | 0.000387483 / 1.00232 |
| `transformer.encoder.layers.1#0.kwargs/pos` | 34×1×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.encoder.layers.1#0.output` | 34×1×256 | float32 | -3.14301 / 3.23291 | 0.000808641 / 1.00102 |
| `transformer.encoder.layers.2.self_attn#0.input/0` | 34×1×256 | float32 | -4.2495 / 4.47819 | 0.460785 / 1.12435 |
| `transformer.encoder.layers.2.self_attn#0.input/1` | 34×1×256 | float32 | -4.2495 / 4.47819 | 0.460785 / 1.12435 |
| `transformer.encoder.layers.2.self_attn#0.kwargs/value` | 34×1×256 | float32 | -3.14301 / 3.23291 | 0.000808641 / 1.00102 |
| `transformer.encoder.layers.2.self_attn#0.output/0` | 34×1×256 | float32 | -2.30446 / 2.21394 | -0.0052246 / 0.667523 |
| `transformer.encoder.layers.2.self_attn#0.output/1` | 1×34×34 | float32 | 0.00460953 / 0.406675 | 0.0294118 / 0.0597718 |
| `transformer.encoder.layers.2.self_attn#0.Q` | 1×8×34×32 | float32 | -4.29798 / 3.83161 | -0.0153364 / 1.14191 |
| `transformer.encoder.layers.2.self_attn#0.K` | 1×8×34×32 | float32 | -3.89475 / 3.47365 | 0.0312088 / 0.986388 |
| `transformer.encoder.layers.2.self_attn#0.V` | 1×8×34×32 | float32 | -3.10293 / 3.01874 | 0.0161376 / 0.734004 |
| `transformer.encoder.layers.2.self_attn#0.finite_masked_logits` | 9248 | float32 | -6.07266 / 7.64265 | -0.770122 / 1.83548 |
| `transformer.encoder.layers.2.self_attn#0.softmax_before_dropout` | 1×8×34×34 | float32 | 1.24883e-06 / 0.999076 | 0.0294118 / 0.100508 |
| `transformer.encoder.layers.2.self_attn#0.head_context_before_dropout` | 1×8×34×32 | float32 | -3.01213 / 2.40567 | 0.0191591 / 0.671571 |
| `transformer.encoder.layers.2.self_attn#0.entropy` | 1×8×34 | float32 | 0.0104871 / 3.493 | 2.14911 / 1.50303 |
| `transformer.encoder.layers.2.dropout1#0.input/0` | 34×1×256 | float32 | -2.30446 / 2.21394 | -0.0052246 / 0.667523 |
| `transformer.encoder.layers.2.dropout1#0.output` | 34×1×256 | float32 | -2.30446 / 2.21394 | -0.0052246 / 0.667523 |
| `transformer.encoder.layers.2.norm1#0.input/0` | 34×1×256 | float32 | -3.70274 / 4.20788 | -0.00441596 / 1.3473 |
| `transformer.encoder.layers.2.norm1#0.output` | 34×1×256 | float32 | -2.71258 / 3.20949 | 0.000247969 / 1.0002 |
| `transformer.encoder.layers.2.linear1#0.input/0` | 34×1×256 | float32 | -2.71258 / 3.20949 | 0.000247969 / 1.0002 |
| `transformer.encoder.layers.2.linear1#0.output` | 34×1×1024 | float32 | -2.64526 / 2.80519 | -0.0177629 / 0.698571 |
| `transformer.encoder.layers.2.dropout#0.input/0` | 34×1×1024 | float32 | 0 / 2.80519 | 0.26845 / 0.414062 |
| `transformer.encoder.layers.2.dropout#0.output` | 34×1×1024 | float32 | 0 / 2.80519 | 0.26845 / 0.414062 |
| `transformer.encoder.layers.2.linear2#0.input/0` | 34×1×1024 | float32 | 0 / 2.80519 | 0.26845 / 0.414062 |
| `transformer.encoder.layers.2.linear2#0.output` | 34×1×256 | float32 | -2.18719 / 2.82897 | -0.0435682 / 0.721549 |
| `transformer.encoder.layers.2.dropout2#0.input/0` | 34×1×256 | float32 | -2.18719 / 2.82897 | -0.0435682 / 0.721549 |
| `transformer.encoder.layers.2.dropout2#0.output` | 34×1×256 | float32 | -2.18719 / 2.82897 | -0.0435682 / 0.721549 |
| `transformer.encoder.layers.2.norm2#0.input/0` | 34×1×256 | float32 | -3.84716 / 4.12752 | -0.0433202 / 1.38211 |
| `transformer.encoder.layers.2.norm2#0.output` | 34×1×256 | float32 | -2.71711 / 3.13565 | 0.000123855 / 1.00082 |
| `transformer.encoder.layers.2#0.input/0` | 34×1×256 | float32 | -3.14301 / 3.23291 | 0.000808641 / 1.00102 |
| `transformer.encoder.layers.2#0.kwargs/pos` | 34×1×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.encoder.layers.2#0.output` | 34×1×256 | float32 | -2.71711 / 3.13565 | 0.000123855 / 1.00082 |
| `transformer.encoder.layers.3.self_attn#0.input/0` | 34×1×256 | float32 | -4.28296 / 4.55939 | 0.4601 / 1.11789 |
| `transformer.encoder.layers.3.self_attn#0.input/1` | 34×1×256 | float32 | -4.28296 / 4.55939 | 0.4601 / 1.11789 |
| `transformer.encoder.layers.3.self_attn#0.kwargs/value` | 34×1×256 | float32 | -2.71711 / 3.13565 | 0.000123855 / 1.00082 |
| `transformer.encoder.layers.3.self_attn#0.output/0` | 34×1×256 | float32 | -1.97121 / 2.22273 | 0.0201337 / 0.753807 |
| `transformer.encoder.layers.3.self_attn#0.output/1` | 1×34×34 | float32 | 0.00685484 / 0.268217 | 0.0294118 / 0.0298787 |
| `transformer.encoder.layers.3.self_attn#0.Q` | 1×8×34×32 | float32 | -4.1534 / 3.68287 | -0.0454035 / 1.03987 |
| `transformer.encoder.layers.3.self_attn#0.K` | 1×8×34×32 | float32 | -3.89351 / 3.19483 | 0.0394103 / 0.946618 |
| `transformer.encoder.layers.3.self_attn#0.V` | 1×8×34×32 | float32 | -2.84345 / 2.4609 | 0.0226083 / 0.702377 |
| `transformer.encoder.layers.3.self_attn#0.finite_masked_logits` | 9248 | float32 | -5.52045 / 8.33734 | 0.0116814 / 1.47735 |
| `transformer.encoder.layers.3.self_attn#0.softmax_before_dropout` | 1×8×34×34 | float32 | 9.56232e-07 / 0.997529 | 0.0294118 / 0.0654914 |
| `transformer.encoder.layers.3.self_attn#0.head_context_before_dropout` | 1×8×34×32 | float32 | -2.50408 / 2.42801 | 0.0652134 / 0.659805 |
| `transformer.encoder.layers.3.self_attn#0.entropy` | 1×8×34 | float32 | 0.0191396 / 3.50261 | 2.85332 / 0.945942 |
| `transformer.encoder.layers.3.dropout1#0.input/0` | 34×1×256 | float32 | -1.97121 / 2.22273 | 0.0201337 / 0.753807 |
| `transformer.encoder.layers.3.dropout1#0.output` | 34×1×256 | float32 | -1.97121 / 2.22273 | 0.0201337 / 0.753807 |
| `transformer.encoder.layers.3.norm1#0.input/0` | 34×1×256 | float32 | -4.23942 / 4.31689 | 0.0202575 / 1.3746 |
| `transformer.encoder.layers.3.norm1#0.output` | 34×1×256 | float32 | -3.07738 / 3.21177 | 0.000200047 / 1.0002 |
| `transformer.encoder.layers.3.linear1#0.input/0` | 34×1×256 | float32 | -3.07738 / 3.21177 | 0.000200047 / 1.0002 |
| `transformer.encoder.layers.3.linear1#0.output` | 34×1×1024 | float32 | -2.49274 / 2.74473 | -0.0504508 / 0.714826 |
| `transformer.encoder.layers.3.dropout#0.input/0` | 34×1×1024 | float32 | 0 / 2.74473 | 0.258065 / 0.420233 |
| `transformer.encoder.layers.3.dropout#0.output` | 34×1×1024 | float32 | 0 / 2.74473 | 0.258065 / 0.420233 |
| `transformer.encoder.layers.3.linear2#0.input/0` | 34×1×1024 | float32 | 0 / 2.74473 | 0.258065 / 0.420233 |
| `transformer.encoder.layers.3.linear2#0.output` | 34×1×256 | float32 | -2.65076 / 2.24489 | -0.052243 / 0.749918 |
| `transformer.encoder.layers.3.dropout2#0.input/0` | 34×1×256 | float32 | -2.65076 / 2.24489 | -0.052243 / 0.749918 |
| `transformer.encoder.layers.3.dropout2#0.output` | 34×1×256 | float32 | -2.65076 / 2.24489 | -0.052243 / 0.749918 |
| `transformer.encoder.layers.3.norm2#0.input/0` | 34×1×256 | float32 | -4.46978 / 4.28979 | -0.0520429 / 1.44025 |
| `transformer.encoder.layers.3.norm2#0.output` | 34×1×256 | float32 | -2.90582 / 3.14014 | 0.000106906 / 1.00456 |
| `transformer.encoder.layers.3#0.input/0` | 34×1×256 | float32 | -2.71711 / 3.13565 | 0.000123855 / 1.00082 |
| `transformer.encoder.layers.3#0.kwargs/pos` | 34×1×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.encoder.layers.3#0.output` | 34×1×256 | float32 | -2.90582 / 3.14014 | 0.000106906 / 1.00456 |
| `transformer.encoder#0.input/0` | 34×1×256 | float32 | -4.5455 / 5.09214 | -0.0818894 / 0.88015 |
| `transformer.encoder#0.kwargs/pos` | 34×1×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.encoder#0.output` | 34×1×256 | float32 | -2.90582 / 3.14014 | 0.000106906 / 1.00456 |
| `transformer.decoder.layers.0.self_attn#0.input/0` | 20×1×256 | float32 | -3.2951 / 3.4811 | 0.00363679 / 1.00246 |
| `transformer.decoder.layers.0.self_attn#0.input/1` | 20×1×256 | float32 | -3.2951 / 3.4811 | 0.00363679 / 1.00246 |
| `transformer.decoder.layers.0.self_attn#0.kwargs/value` | 20×1×256 | float32 | 0 / 0 | 0 / 0 |
| `transformer.decoder.layers.0.self_attn#0.output/0` | 20×1×256 | float32 | -0.0322439 / 0.0293742 | -0.000162012 / 0.00694798 |
| `transformer.decoder.layers.0.self_attn#0.output/1` | 1×20×20 | float32 | 0.0192015 / 0.198903 | 0.05 / 0.0245115 |
| `transformer.decoder.layers.0.self_attn#0.Q` | 1×8×20×32 | float32 | -2.71959 / 2.58389 | -6.30287e-05 / 0.740944 |
| `transformer.decoder.layers.0.self_attn#0.K` | 1×8×20×32 | float32 | -2.5855 / 2.50048 | -0.00558665 / 0.733397 |
| `transformer.decoder.layers.0.self_attn#0.V` | 1×8×20×32 | float32 | -0.00697566 / 0.00703156 | -6.13069e-05 / 0.00191815 |
| `transformer.decoder.layers.0.self_attn#0.finite_masked_logits` | 3200 | float32 | -2.46222 / 5.60495 | -0.00607277 / 0.72966 |
| `transformer.decoder.layers.0.self_attn#0.softmax_before_dropout` | 1×8×20×20 | float32 | 0.000570414 / 0.946308 | 0.05 / 0.0681051 |
| `transformer.decoder.layers.0.self_attn#0.head_context_before_dropout` | 1×8×20×32 | float32 | -0.00697566 / 0.00703156 | -6.13069e-05 / 0.00191815 |
| `transformer.decoder.layers.0.self_attn#0.entropy` | 1×8×20 | float32 | 0.358769 / 2.94141 | 2.55838 / 0.48199 |
| `transformer.decoder.layers.0.dropout1#0.input/0` | 20×1×256 | float32 | -0.0322439 / 0.0293742 | -0.000162012 / 0.00694798 |
| `transformer.decoder.layers.0.dropout1#0.output` | 20×1×256 | float32 | -0.0322439 / 0.0293742 | -0.000162012 / 0.00694798 |
| `transformer.decoder.layers.0.norm1#0.input/0` | 20×1×256 | float32 | -0.0322439 / 0.0293742 | -0.000162012 / 0.00694798 |
| `transformer.decoder.layers.0.norm1#0.output` | 20×1×256 | float32 | -4.22105 / 3.87967 | -0.000344799 / 0.911955 |
| `transformer.decoder.layers.0.multihead_attn#0.kwargs/query` | 20×1×256 | float32 | -6.17323 / 6.2012 | 0.00329199 / 1.3604 |
| `transformer.decoder.layers.0.multihead_attn#0.kwargs/key` | 34×1×256 | float32 | -4.04616 / 3.98498 | 0.460083 / 1.14942 |
| `transformer.decoder.layers.0.multihead_attn#0.kwargs/value` | 34×1×256 | float32 | -2.90582 / 3.14014 | 0.000106906 / 1.00456 |
| `transformer.decoder.layers.0.multihead_attn#0.output/0` | 20×1×256 | float32 | -5.00239 / 4.96152 | 0.00719653 / 1.39451 |
| `transformer.decoder.layers.0.multihead_attn#0.output/1` | 1×20×34 | float32 | 0.00215021 / 0.498377 | 0.0294118 / 0.0500306 |
| `transformer.decoder.layers.0.multihead_attn#0.Q` | 1×8×20×32 | float32 | -4.50393 / 4.70254 | -0.0192493 / 1.12055 |
| `transformer.decoder.layers.0.multihead_attn#0.K` | 1×8×34×32 | float32 | -3.46776 / 4.15784 | -0.0704828 / 1.11106 |
| `transformer.decoder.layers.0.multihead_attn#0.V` | 1×8×34×32 | float32 | -3.65256 / 3.38406 | -0.0463136 / 1.09477 |
| `transformer.decoder.layers.0.multihead_attn#0.finite_masked_logits` | 5440 | float32 | -10.4879 / 9.59686 | 0.244563 / 3.13438 |
| `transformer.decoder.layers.0.multihead_attn#0.softmax_before_dropout` | 1×8×20×34 | float32 | 1.25964e-09 / 0.995878 | 0.0294118 / 0.0883949 |
| `transformer.decoder.layers.0.multihead_attn#0.head_context_before_dropout` | 1×8×20×32 | float32 | -3.05294 / 3.37909 | 0.00717693 / 1.01855 |
| `transformer.decoder.layers.0.multihead_attn#0.entropy` | 1×8×20 | float32 | 0.0296679 / 3.51411 | 2.33937 / 1.35127 |
| `transformer.decoder.layers.0.dropout2#0.input/0` | 20×1×256 | float32 | -5.00239 / 4.96152 | 0.00719653 / 1.39451 |
| `transformer.decoder.layers.0.dropout2#0.output` | 20×1×256 | float32 | -5.00239 / 4.96152 | 0.00719653 / 1.39451 |
| `transformer.decoder.layers.0.norm2#0.input/0` | 20×1×256 | float32 | -8.85876 / 6.93279 | 0.00685173 / 1.77029 |
| `transformer.decoder.layers.0.norm2#0.output` | 20×1×256 | float32 | -4.38449 / 3.42842 | 0.00046601 / 1.00738 |
| `transformer.decoder.layers.0.linear1#0.input/0` | 20×1×256 | float32 | -4.38449 / 3.42842 | 0.00046601 / 1.00738 |
| `transformer.decoder.layers.0.linear1#0.output` | 20×1×1024 | float32 | -3.2967 / 2.28457 | -0.377214 / 0.753343 |
| `transformer.decoder.layers.0.dropout#0.input/0` | 20×1×1024 | float32 | 0 / 2.28457 | 0.137497 / 0.288661 |
| `transformer.decoder.layers.0.dropout#0.output` | 20×1×1024 | float32 | 0 / 2.28457 | 0.137497 / 0.288661 |
| `transformer.decoder.layers.0.linear2#0.input/0` | 20×1×1024 | float32 | 0 / 2.28457 | 0.137497 / 0.288661 |
| `transformer.decoder.layers.0.linear2#0.output` | 20×1×256 | float32 | -5.03227 / 3.90163 | 0.0131464 / 0.708262 |
| `transformer.decoder.layers.0.dropout3#0.input/0` | 20×1×256 | float32 | -5.03227 / 3.90163 | 0.0131464 / 0.708262 |
| `transformer.decoder.layers.0.dropout3#0.output` | 20×1×256 | float32 | -5.03227 / 3.90163 | 0.0131464 / 0.708262 |
| `transformer.decoder.layers.0.norm3#0.input/0` | 20×1×256 | float32 | -6.8813 / 6.43269 | 0.0136124 / 1.52654 |
| `transformer.decoder.layers.0.norm3#0.output` | 20×1×256 | float32 | -4.79859 / 3.70943 | 7.00256e-06 / 1.01283 |
| `transformer.decoder.layers.0#0.input/0` | 20×1×256 | float32 | 0 / 0 | 0 / 0 |
| `transformer.decoder.layers.0#0.input/1` | 34×1×256 | float32 | -2.90582 / 3.14014 | 0.000106906 / 1.00456 |
| `transformer.decoder.layers.0#0.kwargs/pos` | 34×1×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.decoder.layers.0#0.kwargs/query_pos` | 20×1×256 | float32 | -3.2951 / 3.4811 | 0.00363679 / 1.00246 |
| `transformer.decoder.layers.0#0.output` | 20×1×256 | float32 | -4.79859 / 3.70943 | 7.00256e-06 / 1.01283 |
| `transformer.decoder.norm#0.input/0` | 20×1×256 | float32 | -4.79859 / 3.70943 | 7.00256e-06 / 1.01283 |
| `transformer.decoder.norm#0.output` | 20×1×256 | float32 | -4.63749 / 3.60013 | 0.000419446 / 0.986172 |
| `transformer.decoder.layers.1.self_attn#0.input/0` | 20×1×256 | float32 | -6.07043 / 6.10211 | 0.00364379 / 1.42779 |
| `transformer.decoder.layers.1.self_attn#0.input/1` | 20×1×256 | float32 | -6.07043 / 6.10211 | 0.00364379 / 1.42779 |
| `transformer.decoder.layers.1.self_attn#0.kwargs/value` | 20×1×256 | float32 | -4.79859 / 3.70943 | 7.00256e-06 / 1.01283 |
| `transformer.decoder.layers.1.self_attn#0.output/0` | 20×1×256 | float32 | -2.05721 / 2.15637 | -0.0285995 / 0.720077 |
| `transformer.decoder.layers.1.self_attn#0.output/1` | 1×20×20 | float32 | 0.0200811 / 0.110409 | 0.05 / 0.0140355 |
| `transformer.decoder.layers.1.self_attn#0.Q` | 1×8×20×32 | float32 | -3.50898 / 3.33136 | 0.0137544 / 1.04224 |
| `transformer.decoder.layers.1.self_attn#0.K` | 1×8×20×32 | float32 | -3.83635 / 3.89472 | 0.0218321 / 1.0523 |
| `transformer.decoder.layers.1.self_attn#0.V` | 1×8×20×32 | float32 | -2.59828 / 1.95607 | -0.100536 / 0.739255 |
| `transformer.decoder.layers.1.self_attn#0.finite_masked_logits` | 3200 | float32 | -3.98997 / 3.65311 | -0.173031 / 1.03494 |
| `transformer.decoder.layers.1.self_attn#0.softmax_before_dropout` | 1×8×20×20 | float32 | 0.00153961 / 0.439038 | 0.05 / 0.0417089 |
| `transformer.decoder.layers.1.self_attn#0.head_context_before_dropout` | 1×8×20×32 | float32 | -2.43131 / 1.66383 | -0.105959 / 0.695954 |
| `transformer.decoder.layers.1.self_attn#0.entropy` | 1×8×20 | float32 | 2.08746 / 2.90032 | 2.71571 / 0.123216 |
| `transformer.decoder.layers.1.dropout1#0.input/0` | 20×1×256 | float32 | -2.05721 / 2.15637 | -0.0285995 / 0.720077 |
| `transformer.decoder.layers.1.dropout1#0.output` | 20×1×256 | float32 | -2.05721 / 2.15637 | -0.0285995 / 0.720077 |
| `transformer.decoder.layers.1.norm1#0.input/0` | 20×1×256 | float32 | -4.65193 / 4.19524 | -0.0285925 / 1.21975 |
| `transformer.decoder.layers.1.norm1#0.output` | 20×1×256 | float32 | -3.76898 / 3.43281 | -5.03343e-10 / 0.999997 |
| `transformer.decoder.layers.1.multihead_attn#0.kwargs/query` | 20×1×256 | float32 | -5.5579 / 5.21598 | 0.00363679 / 1.42162 |
| `transformer.decoder.layers.1.multihead_attn#0.kwargs/key` | 34×1×256 | float32 | -4.04616 / 3.98498 | 0.460083 / 1.14942 |
| `transformer.decoder.layers.1.multihead_attn#0.kwargs/value` | 34×1×256 | float32 | -2.90582 / 3.14014 | 0.000106906 / 1.00456 |
| `transformer.decoder.layers.1.multihead_attn#0.output/0` | 20×1×256 | float32 | -1.89363 / 1.53113 | 0.0232899 / 0.624051 |
| `transformer.decoder.layers.1.multihead_attn#0.output/1` | 1×20×34 | float32 | 0.019455 / 0.0819982 | 0.0294118 / 0.00555699 |
| `transformer.decoder.layers.1.multihead_attn#0.Q` | 1×8×20×32 | float32 | -4.49326 / 3.30218 | 0.0230006 / 0.989925 |
| `transformer.decoder.layers.1.multihead_attn#0.K` | 1×8×34×32 | float32 | -3.09089 / 3.3442 | 0.0923056 / 0.908227 |
| `transformer.decoder.layers.1.multihead_attn#0.V` | 1×8×34×32 | float32 | -2.10459 / 2.2865 | 0.0265027 / 0.693435 |
| `transformer.decoder.layers.1.multihead_attn#0.finite_masked_logits` | 5440 | float32 | -2.53098 / 2.80863 | -0.111079 / 0.834021 |
| `transformer.decoder.layers.1.multihead_attn#0.softmax_before_dropout` | 1×8×20×34 | float32 | 0.00140233 / 0.393625 | 0.0294118 / 0.0153929 |
| `transformer.decoder.layers.1.multihead_attn#0.head_context_before_dropout` | 1×8×20×32 | float32 | -1.84907 / 2.07715 | 0.0272577 / 0.628638 |
| `transformer.decoder.layers.1.multihead_attn#0.entropy` | 1×8×20 | float32 | 2.72728 / 3.52404 | 3.44077 / 0.110311 |
| `transformer.decoder.layers.1.dropout2#0.input/0` | 20×1×256 | float32 | -1.89363 / 1.53113 | 0.0232899 / 0.624051 |
| `transformer.decoder.layers.1.dropout2#0.output` | 20×1×256 | float32 | -1.89363 / 1.53113 | 0.0232899 / 0.624051 |
| `transformer.decoder.layers.1.norm2#0.input/0` | 20×1×256 | float32 | -3.60888 / 3.51541 | 0.0232899 / 1.18085 |
| `transformer.decoder.layers.1.norm2#0.output` | 20×1×256 | float32 | -3.19263 / 2.87412 | 2.26389e-09 / 0.999996 |
| `transformer.decoder.layers.1.linear1#0.input/0` | 20×1×256 | float32 | -3.19263 / 2.87412 | 2.26389e-09 / 0.999996 |
| `transformer.decoder.layers.1.linear1#0.output` | 20×1×1024 | float32 | -2.00179 / 2.59727 | -0.0068022 / 0.631935 |
| `transformer.decoder.layers.1.dropout#0.input/0` | 20×1×1024 | float32 | 0 / 2.59727 | 0.246003 / 0.369432 |
| `transformer.decoder.layers.1.dropout#0.output` | 20×1×1024 | float32 | 0 / 2.59727 | 0.246003 / 0.369432 |
| `transformer.decoder.layers.1.linear2#0.input/0` | 20×1×1024 | float32 | 0 / 2.59727 | 0.246003 / 0.369432 |
| `transformer.decoder.layers.1.linear2#0.output` | 20×1×256 | float32 | -1.89728 / 1.88015 | 0.00919134 / 0.55546 |
| `transformer.decoder.layers.1.dropout3#0.input/0` | 20×1×256 | float32 | -1.89728 / 1.88015 | 0.00919134 / 0.55546 |
| `transformer.decoder.layers.1.dropout3#0.output` | 20×1×256 | float32 | -1.89728 / 1.88015 | 0.00919134 / 0.55546 |
| `transformer.decoder.layers.1.norm3#0.input/0` | 20×1×256 | float32 | -4.24806 / 3.38374 | 0.00919134 / 1.14201 |
| `transformer.decoder.layers.1.norm3#0.output` | 20×1×256 | float32 | -3.77927 / 2.98135 | -4.55521e-09 / 0.999996 |
| `transformer.decoder.layers.1#0.input/0` | 20×1×256 | float32 | -4.79859 / 3.70943 | 7.00256e-06 / 1.01283 |
| `transformer.decoder.layers.1#0.input/1` | 34×1×256 | float32 | -2.90582 / 3.14014 | 0.000106906 / 1.00456 |
| `transformer.decoder.layers.1#0.kwargs/pos` | 34×1×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.decoder.layers.1#0.kwargs/query_pos` | 20×1×256 | float32 | -3.2951 / 3.4811 | 0.00363679 / 1.00246 |
| `transformer.decoder.layers.1#0.output` | 20×1×256 | float32 | -3.77927 / 2.98135 | -4.55521e-09 / 0.999996 |
| `transformer.decoder.norm#1.input/0` | 20×1×256 | float32 | -3.77927 / 2.98135 | -4.55521e-09 / 0.999996 |
| `transformer.decoder.norm#1.output` | 20×1×256 | float32 | -3.72733 / 2.93638 | 0.000314689 / 0.986011 |
| `transformer.decoder.layers.2.self_attn#0.input/0` | 20×1×256 | float32 | -6.824 / 4.77649 | 0.00363679 / 1.42176 |
| `transformer.decoder.layers.2.self_attn#0.input/1` | 20×1×256 | float32 | -6.824 / 4.77649 | 0.00363679 / 1.42176 |
| `transformer.decoder.layers.2.self_attn#0.kwargs/value` | 20×1×256 | float32 | -3.77927 / 2.98135 | -4.55521e-09 / 0.999996 |
| `transformer.decoder.layers.2.self_attn#0.output/0` | 20×1×256 | float32 | -1.90713 / 1.8983 | 0.0247117 / 0.667846 |
| `transformer.decoder.layers.2.self_attn#0.output/1` | 1×20×20 | float32 | 0.0214934 / 0.0959427 | 0.05 / 0.0133801 |
| `transformer.decoder.layers.2.self_attn#0.Q` | 1×8×20×32 | float32 | -3.20184 / 3.40695 | 0.00430511 / 0.982236 |
| `transformer.decoder.layers.2.self_attn#0.K` | 1×8×20×32 | float32 | -3.59616 / 3.48856 | 0.0205158 / 0.987234 |
| `transformer.decoder.layers.2.self_attn#0.V` | 1×8×20×32 | float32 | -2.07701 / 2.07087 | -0.0261359 / 0.715213 |
| `transformer.decoder.layers.2.self_attn#0.finite_masked_logits` | 3200 | float32 | -3.36232 / 3.52507 | 0.0503639 / 0.998967 |
| `transformer.decoder.layers.2.self_attn#0.softmax_before_dropout` | 1×8×20×20 | float32 | 0.00332652 / 0.356071 | 0.05 / 0.0384317 |
| `transformer.decoder.layers.2.self_attn#0.head_context_before_dropout` | 1×8×20×32 | float32 | -1.78587 / 1.83222 | -0.0253655 / 0.692185 |
| `transformer.decoder.layers.2.self_attn#0.entropy` | 1×8×20 | float32 | 2.34871 / 2.94166 | 2.75346 / 0.117502 |
| `transformer.decoder.layers.2.dropout1#0.input/0` | 20×1×256 | float32 | -1.90713 / 1.8983 | 0.0247117 / 0.667846 |
| `transformer.decoder.layers.2.dropout1#0.output` | 20×1×256 | float32 | -1.90713 / 1.8983 | 0.0247117 / 0.667846 |
| `transformer.decoder.layers.2.norm1#0.input/0` | 20×1×256 | float32 | -3.79537 / 3.78949 | 0.0247117 / 1.22536 |
| `transformer.decoder.layers.2.norm1#0.output` | 20×1×256 | float32 | -3.11866 / 3.08084 | -6.02819e-09 / 0.999997 |
| `transformer.decoder.layers.2.multihead_attn#0.kwargs/query` | 20×1×256 | float32 | -6.16339 / 4.75136 | 0.00363678 / 1.419 |
| `transformer.decoder.layers.2.multihead_attn#0.kwargs/key` | 34×1×256 | float32 | -4.04616 / 3.98498 | 0.460083 / 1.14942 |
| `transformer.decoder.layers.2.multihead_attn#0.kwargs/value` | 34×1×256 | float32 | -2.90582 / 3.14014 | 0.000106906 / 1.00456 |
| `transformer.decoder.layers.2.multihead_attn#0.output/0` | 20×1×256 | float32 | -1.77139 / 2.09944 | 0.0253097 / 0.608918 |
| `transformer.decoder.layers.2.multihead_attn#0.output/1` | 1×20×34 | float32 | 0.0195538 / 0.0956353 | 0.0294118 / 0.00685252 |
| `transformer.decoder.layers.2.multihead_attn#0.Q` | 1×8×20×32 | float32 | -3.63069 / 3.61545 | 0.0374675 / 1.0014 |
| `transformer.decoder.layers.2.multihead_attn#0.K` | 1×8×34×32 | float32 | -3.22499 / 3.6366 | 0.0731473 / 0.968461 |
| `transformer.decoder.layers.2.multihead_attn#0.V` | 1×8×34×32 | float32 | -2.25667 / 2.23318 | 0.00661777 / 0.703382 |
| `transformer.decoder.layers.2.multihead_attn#0.finite_masked_logits` | 5440 | float32 | -3.13026 / 3.42777 | 0.140026 / 0.891959 |
| `transformer.decoder.layers.2.multihead_attn#0.softmax_before_dropout` | 1×8×20×34 | float32 | 0.000912591 / 0.367819 | 0.0294118 / 0.0166338 |
| `transformer.decoder.layers.2.multihead_attn#0.head_context_before_dropout` | 1×8×20×32 | float32 | -1.51867 / 1.71469 | 0.00545609 / 0.626751 |
| `transformer.decoder.layers.2.multihead_attn#0.entropy` | 1×8×20 | float32 | 2.85388 / 3.51977 | 3.43177 / 0.103164 |
| `transformer.decoder.layers.2.dropout2#0.input/0` | 20×1×256 | float32 | -1.77139 / 2.09944 | 0.0253097 / 0.608918 |
| `transformer.decoder.layers.2.dropout2#0.output` | 20×1×256 | float32 | -1.77139 / 2.09944 | 0.0253097 / 0.608918 |
| `transformer.decoder.layers.2.norm2#0.input/0` | 20×1×256 | float32 | -3.85757 / 3.24084 | 0.0253097 / 1.10337 |
| `transformer.decoder.layers.2.norm2#0.output` | 20×1×256 | float32 | -3.51129 / 2.94419 | -2.71964e-09 / 0.999996 |
| `transformer.decoder.layers.2.linear1#0.input/0` | 20×1×256 | float32 | -3.51129 / 2.94419 | -2.71964e-09 / 0.999996 |
| `transformer.decoder.layers.2.linear1#0.output` | 20×1×1024 | float32 | -2.06731 / 2.31663 | 0.00369361 / 0.621446 |
| `transformer.decoder.layers.2.dropout#0.input/0` | 20×1×1024 | float32 | 0 / 2.31663 | 0.248243 / 0.363421 |
| `transformer.decoder.layers.2.dropout#0.output` | 20×1×1024 | float32 | 0 / 2.31663 | 0.248243 / 0.363421 |
| `transformer.decoder.layers.2.linear2#0.input/0` | 20×1×1024 | float32 | 0 / 2.31663 | 0.248243 / 0.363421 |
| `transformer.decoder.layers.2.linear2#0.output` | 20×1×256 | float32 | -1.62384 / 1.817 | 0.0268033 / 0.561757 |
| `transformer.decoder.layers.2.dropout3#0.input/0` | 20×1×256 | float32 | -1.62384 / 1.817 | 0.0268033 / 0.561757 |
| `transformer.decoder.layers.2.dropout3#0.output` | 20×1×256 | float32 | -1.62384 / 1.817 | 0.0268033 / 0.561757 |
| `transformer.decoder.layers.2.norm3#0.input/0` | 20×1×256 | float32 | -3.47653 / 3.16987 | 0.0268033 / 1.15594 |
| `transformer.decoder.layers.2.norm3#0.output` | 20×1×256 | float32 | -2.98652 / 2.73339 | 2.64796e-09 / 0.999996 |
| `transformer.decoder.layers.2#0.input/0` | 20×1×256 | float32 | -3.77927 / 2.98135 | -4.55521e-09 / 0.999996 |
| `transformer.decoder.layers.2#0.input/1` | 34×1×256 | float32 | -2.90582 / 3.14014 | 0.000106906 / 1.00456 |
| `transformer.decoder.layers.2#0.kwargs/pos` | 34×1×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.decoder.layers.2#0.kwargs/query_pos` | 20×1×256 | float32 | -3.2951 / 3.4811 | 0.00363679 / 1.00246 |
| `transformer.decoder.layers.2#0.output` | 20×1×256 | float32 | -2.98652 / 2.73339 | 2.64796e-09 / 0.999996 |
| `transformer.decoder.norm#2.input/0` | 20×1×256 | float32 | -2.98652 / 2.73339 | 2.64796e-09 / 0.999996 |
| `transformer.decoder.norm#2.output` | 20×1×256 | float32 | -2.9591 / 2.67998 | 0.000211055 / 0.985828 |
| `transformer.decoder.layers.3.self_attn#0.input/0` | 20×1×256 | float32 | -5.58287 / 4.73497 | 0.00363679 / 1.42228 |
| `transformer.decoder.layers.3.self_attn#0.input/1` | 20×1×256 | float32 | -5.58287 / 4.73497 | 0.00363679 / 1.42228 |
| `transformer.decoder.layers.3.self_attn#0.kwargs/value` | 20×1×256 | float32 | -2.98652 / 2.73339 | 2.64796e-09 / 0.999996 |
| `transformer.decoder.layers.3.self_attn#0.output/0` | 20×1×256 | float32 | -2.04413 / 1.74276 | -0.0291799 / 0.620798 |
| `transformer.decoder.layers.3.self_attn#0.output/1` | 1×20×20 | float32 | 0.0209778 / 0.117494 | 0.05 / 0.0142293 |
| `transformer.decoder.layers.3.self_attn#0.Q` | 1×8×20×32 | float32 | -3.28658 / 3.49165 | -0.0702168 / 0.981578 |
| `transformer.decoder.layers.3.self_attn#0.K` | 1×8×20×32 | float32 | -3.71515 / 3.84368 | -0.0102565 / 1.01719 |
| `transformer.decoder.layers.3.self_attn#0.V` | 1×8×20×32 | float32 | -2.48949 / 1.85073 | 0.0207918 / 0.667774 |
| `transformer.decoder.layers.3.self_attn#0.finite_masked_logits` | 3200 | float32 | -3.96156 / 3.8172 | -0.193844 / 0.932368 |
| `transformer.decoder.layers.3.self_attn#0.softmax_before_dropout` | 1×8×20×20 | float32 | 0.00233165 / 0.456435 | 0.05 / 0.0394389 |
| `transformer.decoder.layers.3.self_attn#0.head_context_before_dropout` | 1×8×20×32 | float32 | -2.25523 / 1.59444 | 0.0207612 / 0.652746 |
| `transformer.decoder.layers.3.self_attn#0.entropy` | 1×8×20 | float32 | 2.01945 / 2.93344 | 2.74604 / 0.136666 |
| `transformer.decoder.layers.3.dropout1#0.input/0` | 20×1×256 | float32 | -2.04413 / 1.74276 | -0.0291799 / 0.620798 |
| `transformer.decoder.layers.3.dropout1#0.output` | 20×1×256 | float32 | -2.04413 / 1.74276 | -0.0291799 / 0.620798 |
| `transformer.decoder.layers.3.norm1#0.input/0` | 20×1×256 | float32 | -3.82044 / 3.04464 | -0.0291799 / 1.14343 |
| `transformer.decoder.layers.3.norm1#0.output` | 20×1×256 | float32 | -3.3328 / 2.70934 | -1.43683e-09 / 0.999996 |
| `transformer.decoder.layers.3.multihead_attn#0.kwargs/query` | 20×1×256 | float32 | -5.10897 / 4.8782 | 0.00363679 / 1.41012 |
| `transformer.decoder.layers.3.multihead_attn#0.kwargs/key` | 34×1×256 | float32 | -4.04616 / 3.98498 | 0.460083 / 1.14942 |
| `transformer.decoder.layers.3.multihead_attn#0.kwargs/value` | 34×1×256 | float32 | -2.90582 / 3.14014 | 0.000106906 / 1.00456 |
| `transformer.decoder.layers.3.multihead_attn#0.output/0` | 20×1×256 | float32 | -2.13142 / 1.82671 | -0.0239068 / 0.698734 |
| `transformer.decoder.layers.3.multihead_attn#0.output/1` | 1×20×34 | float32 | 0.0227626 / 0.122416 | 0.0294118 / 0.00618312 |
| `transformer.decoder.layers.3.multihead_attn#0.Q` | 1×8×20×32 | float32 | -3.71072 / 3.26022 | 0.0577022 / 0.987047 |
| `transformer.decoder.layers.3.multihead_attn#0.K` | 1×8×34×32 | float32 | -3.71463 / 2.75718 | -0.120096 / 0.897279 |
| `transformer.decoder.layers.3.multihead_attn#0.V` | 1×8×34×32 | float32 | -2.63637 / 2.38281 | 0.0304005 / 0.750467 |
| `transformer.decoder.layers.3.multihead_attn#0.finite_masked_logits` | 5440 | float32 | -3.05439 / 3.22319 | -0.00300562 / 0.970842 |
| `transformer.decoder.layers.3.multihead_attn#0.softmax_before_dropout` | 1×8×20×34 | float32 | 0.00114155 / 0.651744 | 0.0294118 / 0.0168738 |
| `transformer.decoder.layers.3.multihead_attn#0.head_context_before_dropout` | 1×8×20×32 | float32 | -2.43198 / 2.02737 | 0.0288539 / 0.687257 |
| `transformer.decoder.layers.3.multihead_attn#0.entropy` | 1×8×20 | float32 | 1.77799 / 3.51866 | 3.4413 / 0.176491 |
| `transformer.decoder.layers.3.dropout2#0.input/0` | 20×1×256 | float32 | -2.13142 / 1.82671 | -0.0239068 / 0.698734 |
| `transformer.decoder.layers.3.dropout2#0.output` | 20×1×256 | float32 | -2.13142 / 1.82671 | -0.0239068 / 0.698734 |
| `transformer.decoder.layers.3.norm2#0.input/0` | 20×1×256 | float32 | -3.63768 / 3.26505 | -0.0239068 / 1.18807 |
| `transformer.decoder.layers.3.norm2#0.output` | 20×1×256 | float32 | -3.02637 / 2.78075 | -2.09007e-09 / 0.999996 |
| `transformer.decoder.layers.3.linear1#0.input/0` | 20×1×256 | float32 | -3.02637 / 2.78075 | -2.09007e-09 / 0.999996 |
| `transformer.decoder.layers.3.linear1#0.output` | 20×1×1024 | float32 | -2.24313 / 2.31621 | -0.041866 / 0.623996 |
| `transformer.decoder.layers.3.dropout#0.input/0` | 20×1×1024 | float32 | 0 / 2.31621 | 0.227374 / 0.348514 |
| `transformer.decoder.layers.3.dropout#0.output` | 20×1×1024 | float32 | 0 / 2.31621 | 0.227374 / 0.348514 |
| `transformer.decoder.layers.3.linear2#0.input/0` | 20×1×1024 | float32 | 0 / 2.31621 | 0.227374 / 0.348514 |
| `transformer.decoder.layers.3.linear2#0.output` | 20×1×256 | float32 | -1.57424 / 1.59289 | -0.0610909 / 0.534463 |
| `transformer.decoder.layers.3.dropout3#0.input/0` | 20×1×256 | float32 | -1.57424 / 1.59289 | -0.0610909 / 0.534463 |
| `transformer.decoder.layers.3.dropout3#0.output` | 20×1×256 | float32 | -1.57424 / 1.59289 | -0.0610909 / 0.534463 |
| `transformer.decoder.layers.3.norm3#0.input/0` | 20×1×256 | float32 | -3.68658 / 2.73104 | -0.0610909 / 1.12672 |
| `transformer.decoder.layers.3.norm3#0.output` | 20×1×256 | float32 | -3.21321 / 2.47922 | 5.00544e-09 / 0.999996 |
| `transformer.decoder.layers.3#0.input/0` | 20×1×256 | float32 | -2.98652 / 2.73339 | 2.64796e-09 / 0.999996 |
| `transformer.decoder.layers.3#0.input/1` | 34×1×256 | float32 | -2.90582 / 3.14014 | 0.000106906 / 1.00456 |
| `transformer.decoder.layers.3#0.kwargs/pos` | 34×1×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.decoder.layers.3#0.kwargs/query_pos` | 20×1×256 | float32 | -3.2951 / 3.4811 | 0.00363679 / 1.00246 |
| `transformer.decoder.layers.3#0.output` | 20×1×256 | float32 | -3.21321 / 2.47922 | 5.00544e-09 / 0.999996 |
| `transformer.decoder.norm#3.input/0` | 20×1×256 | float32 | -3.21321 / 2.47922 | 5.00544e-09 / 0.999996 |
| `transformer.decoder.norm#3.output` | 20×1×256 | float32 | -3.17606 / 2.44416 | -4.7236e-06 / 0.985664 |
| `transformer.decoder.norm#4.input/0` | 20×1×256 | float32 | -3.21321 / 2.47922 | 5.00544e-09 / 0.999996 |
| `transformer.decoder.norm#4.output` | 20×1×256 | float32 | -3.17606 / 2.44416 | -4.7236e-06 / 0.985664 |
| `transformer.decoder#0.input/0` | 20×1×256 | float32 | 0 / 0 | 0 / 0 |
| `transformer.decoder#0.input/1` | 34×1×256 | float32 | -2.90582 / 3.14014 | 0.000106906 / 1.00456 |
| `transformer.decoder#0.kwargs/pos` | 34×1×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.decoder#0.kwargs/query_pos` | 20×1×256 | float32 | -3.2951 / 3.4811 | 0.00363679 / 1.00246 |
| `transformer.decoder#0.output` | 4×20×1×256 | float32 | -4.63749 / 3.60013 | 0.000235117 / 0.985919 |
| `transformer#0.input/0` | 1×256×4×8 | float32 | -4.5455 / 5.09214 | -0.0866692 / 0.896527 |
| `transformer#0.input/2` | 20×256 | float32 | -3.2951 / 3.4811 | 0.00363679 / 1.00246 |
| `transformer#0.input/3` | 1×256×4×8 | float32 | -1 / 1 | 0.486458 / 0.513184 |
| `transformer#0.input/4` | 1×256 | float32 | -0.171874 / 0.183734 | 0.00393515 / 0.102725 |
| `transformer#0.input/5` | 1×256 | float32 | -2.14861 / 2.09894 | -0.0147599 / 0.771397 |
| `transformer#0.input/6` | 2×256 | float32 | -3.15172 / 3.20139 | 0.0362582 / 1.02095 |
| `transformer#0.output` | 4×1×20×256 | float32 | -4.63749 / 3.60013 | 0.000235117 / 0.985919 |
| `action_head#0.input/0` | 1×20×256 | float32 | -4.63749 / 3.60013 | 0.000419446 / 0.986172 |
| `action_head#0.output` | 1×20×7 | float32 | -0.906805 / 2.29325 | 0.233032 / 0.95992 |
| `is_pad_head#0.input/0` | 1×20×256 | float32 | -4.63749 / 3.60013 | 0.000419446 / 0.986172 |
| `is_pad_head#0.output` | 1×20×1 | float32 | -0.84682 / -0.417036 | -0.692649 / 0.100603 |
| `MODEL#0.input/0` | 1×9 | float32 | -2.19627 / 1.80316 | -0.0928506 / 1.19788 |
| `MODEL#0.input/1` | 1×2×3×128×128 | float32 | -1.98091 / 2.53978 | 1.78221 / 1.10092 |
| `MODEL#0.output/0` | 1×20×7 | float32 | -0.906805 / 2.29325 | 0.233032 / 0.95992 |
| `MODEL#0.output/1` | 1×20×1 | float32 | -0.84682 / -0.417036 | -0.692649 / 0.100603 |

## 4. 训练副本诊断：逐模块所有输入/输出

名称中 `#0/#1` 是该context内同一module的第1/2次调用；视觉骨干的两次调用分别为agentview与腕相机。`/0`等是tuple/list下标。Q/K/V为投影分头后量；softmax为dropout前重算，native attention输出是另一个记录。共用LayerNorm每次调用单列。

| 名称 | 真实形状 | dtype | min / max | mean / std |
| --- | --- | --- | --- | --- |
| `encoder_action_proj#0.input/0` | 8×20×7 | float32 | -2.76812 / 2.3353 | -0.156451 / 0.688999 |
| `encoder_action_proj#0.output` | 8×20×256 | float32 | -2.13446 / 2.36976 | 0.0110219 / 0.453568 |
| `encoder_joint_proj#0.input/0` | 8×9 | float32 | -2.28367 / 1.68056 | 0.0934244 / 1.12004 |
| `encoder_joint_proj#0.output` | 8×256 | float32 | -2.40519 / 2.22614 | 0.0490193 / 0.688359 |
| `encoder.layers.0.self_attn#0.input/0` | 22×8×256 | float32 | -3.20644 / 3.46043 | 0.448036 / 0.776658 |
| `encoder.layers.0.self_attn#0.input/1` | 22×8×256 | float32 | -3.20644 / 3.46043 | 0.448036 / 0.776658 |
| `encoder.layers.0.self_attn#0.kwargs/value` | 22×8×256 | float32 | -3.21563 / 2.84934 | 0.00944928 / 0.512915 |
| `encoder.layers.0.self_attn#0.kwargs/key_padding_mask` | 8×22 | bool | 0 / 1 | 0.107955 / 0.310323 |
| `encoder.layers.0.self_attn#0.output/0` | 22×8×256 | float32 | -5.91939 / 3.69587 | -0.039637 / 1.02864 |
| `encoder.layers.0.self_attn#0.output/1` | 8×22×22 | float32 | 0 / 0.87959 | 0.0453635 / 0.141928 |
| `encoder.layers.0.self_attn#0.Q` | 8×8×22×32 | float32 | -2.84952 / 2.79973 | -0.0243071 / 0.839477 |
| `encoder.layers.0.self_attn#0.K` | 8×8×22×32 | float32 | -2.74057 / 2.96755 | 0.0189897 / 0.660947 |
| `encoder.layers.0.self_attn#0.V` | 8×8×22×32 | float32 | -3.29316 / 4.84347 | 0.0180454 / 0.392773 |
| `encoder.layers.0.self_attn#0.finite_masked_logits` | 27632 | float32 | -3.69741 / 7.44928 | -0.588497 / 1.30015 |
| `encoder.layers.0.self_attn#0.softmax_before_dropout` | 8×8×22×22 | float32 | 0 / 0.997862 | 0.0454545 / 0.16157 |
| `encoder.layers.0.self_attn#0.head_context_before_dropout` | 8×8×22×32 | float32 | -3.27737 / 4.83411 | 0.00845449 / 0.952595 |
| `encoder.layers.0.self_attn#0.entropy` | 8×8×22 | float32 | 0.0167263 / 3.07905 | 1.16556 / 1.12821 |
| `encoder.layers.0.dropout1#0.input/0` | 22×8×256 | float32 | -5.91939 / 3.69587 | -0.039637 / 1.02864 |
| `encoder.layers.0.dropout1#0.output` | 22×8×256 | float32 | -6.5771 / 4.10652 | -0.0342682 / 1.08537 |
| `encoder.layers.0.norm1#0.input/0` | 22×8×256 | float32 | -6.66529 / 5.7743 | -0.0248189 / 1.21174 |
| `encoder.layers.0.norm1#0.output` | 22×8×256 | float32 | -5.23913 / 4.20349 | -0.000288172 / 1.00938 |
| `encoder.layers.0.linear1#0.input/0` | 22×8×256 | float32 | -5.23913 / 4.20349 | -0.000288172 / 1.00938 |
| `encoder.layers.0.linear1#0.output` | 22×8×1024 | float32 | -2.44625 / 2.74168 | 0.0403713 / 0.661351 |
| `encoder.layers.0.dropout#0.input/0` | 22×8×1024 | float32 | 0 / 2.74168 | 0.286466 / 0.405036 |
| `encoder.layers.0.dropout#0.output` | 22×8×1024 | float32 | 0 / 2.99121 | 0.286101 / 0.437596 |
| `encoder.layers.0.linear2#0.input/0` | 22×8×1024 | float32 | 0 / 2.99121 | 0.286101 / 0.437596 |
| `encoder.layers.0.linear2#0.output` | 22×8×256 | float32 | -6.41195 / 4.58437 | -0.0135546 / 1.06128 |
| `encoder.layers.0.dropout2#0.input/0` | 22×8×256 | float32 | -6.41195 / 4.58437 | -0.0135546 / 1.06128 |
| `encoder.layers.0.dropout2#0.output` | 22×8×256 | float32 | -7.12439 / 5.09375 | -0.0137211 / 1.11948 |
| `encoder.layers.0.norm2#0.input/0` | 22×8×256 | float32 | -11.944 / 9.10195 | -0.0140093 / 1.96871 |
| `encoder.layers.0.norm2#0.output` | 22×8×256 | float32 | -6.31542 / 6.07833 | -0.000698444 / 1.01543 |
| `encoder.layers.0#0.input/0` | 22×8×256 | float32 | -3.21563 / 2.84934 | 0.00944928 / 0.512915 |
| `encoder.layers.0#0.kwargs/src_key_padding_mask` | 8×22 | bool | 0 / 1 | 0.107955 / 0.310323 |
| `encoder.layers.0#0.kwargs/pos` | 22×1×256 | float32 | -0.999998 / 1 | 0.438587 / 0.554654 |
| `encoder.layers.0#0.output` | 22×8×256 | float32 | -6.31542 / 6.07833 | -0.000698444 / 1.01543 |
| `encoder.layers.1.self_attn#0.input/0` | 22×8×256 | float32 | -5.31542 / 6.07833 | 0.437888 / 1.15163 |
| `encoder.layers.1.self_attn#0.input/1` | 22×8×256 | float32 | -5.31542 / 6.07833 | 0.437888 / 1.15163 |
| `encoder.layers.1.self_attn#0.kwargs/value` | 22×8×256 | float32 | -6.31542 / 6.07833 | -0.000698444 / 1.01543 |
| `encoder.layers.1.self_attn#0.kwargs/key_padding_mask` | 8×22 | bool | 0 / 1 | 0.107955 / 0.310323 |
| `encoder.layers.1.self_attn#0.output/0` | 22×8×256 | float32 | -7.12511 / 5.49252 | -0.0158015 / 0.852522 |
| `encoder.layers.1.self_attn#0.output/1` | 8×22×22 | float32 | 0 / 0.493382 | 0.0454897 / 0.0434054 |
| `encoder.layers.1.self_attn#0.Q` | 8×8×22×32 | float32 | -3.02296 / 2.33883 | 0.0166318 / 0.78566 |
| `encoder.layers.1.self_attn#0.K` | 8×8×22×32 | float32 | -3.13829 / 3.3808 | -0.0110289 / 0.869248 |
| `encoder.layers.1.self_attn#0.V` | 8×8×22×32 | float32 | -2.73051 / 2.90489 | 0.00430418 / 0.837636 |
| `encoder.layers.1.self_attn#0.finite_masked_logits` | 27632 | float32 | -1.89999 / 2.49209 | 0.256252 / 0.565778 |
| `encoder.layers.1.self_attn#0.softmax_before_dropout` | 8×8×22×22 | float32 | 0 / 0.567402 | 0.0454545 / 0.0446856 |
| `encoder.layers.1.self_attn#0.head_context_before_dropout` | 8×8×22×32 | float32 | -2.34799 / 2.33556 | 0.00288505 / 0.791891 |
| `encoder.layers.1.self_attn#0.entropy` | 8×8×22 | float32 | 0.97932 / 3.08226 | 2.79057 / 0.652028 |
| `encoder.layers.1.dropout1#0.input/0` | 22×8×256 | float32 | -7.12511 / 5.49252 | -0.0158015 / 0.852522 |
| `encoder.layers.1.dropout1#0.output` | 22×8×256 | float32 | -7.91679 / 6.10281 | -0.0166897 / 0.901257 |
| `encoder.layers.1.norm1#0.input/0` | 22×8×256 | float32 | -13.8584 / 11.7079 | -0.0173881 / 1.77177 |
| `encoder.layers.1.norm1#0.output` | 22×8×256 | float32 | -8.34985 / 6.9704 | -0.00127401 / 1.02896 |
| `encoder.layers.1.linear1#0.input/0` | 22×8×256 | float32 | -8.34985 / 6.9704 | -0.00127401 / 1.02896 |
| `encoder.layers.1.linear1#0.output` | 22×8×1024 | float32 | -2.06689 / 1.56732 | -0.199538 / 0.51433 |
| `encoder.layers.1.dropout#0.input/0` | 22×8×1024 | float32 | 0 / 1.56732 | 0.122201 / 0.215271 |
| `encoder.layers.1.dropout#0.output` | 22×8×1024 | float32 | 0 / 1.74147 | 0.122109 / 0.230493 |
| `encoder.layers.1.linear2#0.input/0` | 22×8×1024 | float32 | 0 / 1.74147 | 0.122109 / 0.230493 |
| `encoder.layers.1.linear2#0.output` | 22×8×256 | float32 | -4.40228 / 2.81771 | -0.00812142 / 0.496991 |
| `encoder.layers.1.dropout2#0.input/0` | 22×8×256 | float32 | -4.40228 / 2.81771 | -0.00812142 / 0.496991 |
| `encoder.layers.1.dropout2#0.output` | 22×8×256 | float32 | -4.89142 / 3.13079 | -0.00872814 / 0.523213 |
| `encoder.layers.1.norm2#0.input/0` | 22×8×256 | float32 | -12.3623 / 9.86664 | -0.0100022 / 1.51247 |
| `encoder.layers.1.norm2#0.output` | 22×8×256 | float32 | -8.94471 / 7.33643 | -0.00163513 / 1.03579 |
| `encoder.layers.1#0.input/0` | 22×8×256 | float32 | -6.31542 / 6.07833 | -0.000698444 / 1.01543 |
| `encoder.layers.1#0.kwargs/src_key_padding_mask` | 8×22 | bool | 0 / 1 | 0.107955 / 0.310323 |
| `encoder.layers.1#0.kwargs/pos` | 22×1×256 | float32 | -0.999998 / 1 | 0.438587 / 0.554654 |
| `encoder.layers.1#0.output` | 22×8×256 | float32 | -8.94471 / 7.33643 | -0.00163513 / 1.03579 |
| `encoder.layers.2.self_attn#0.input/0` | 22×8×256 | float32 | -7.94471 / 7.33643 | 0.436952 / 1.14533 |
| `encoder.layers.2.self_attn#0.input/1` | 22×8×256 | float32 | -7.94471 / 7.33643 | 0.436952 / 1.14533 |
| `encoder.layers.2.self_attn#0.kwargs/value` | 22×8×256 | float32 | -8.94471 / 7.33643 | -0.00163513 / 1.03579 |
| `encoder.layers.2.self_attn#0.kwargs/key_padding_mask` | 8×22 | bool | 0 / 1 | 0.107955 / 0.310323 |
| `encoder.layers.2.self_attn#0.output/0` | 22×8×256 | float32 | -5.71358 / 4.49006 | -0.009863 / 0.566959 |
| `encoder.layers.2.self_attn#0.output/1` | 8×22×22 | float32 | 0 / 0.502709 | 0.0454071 / 0.0434495 |
| `encoder.layers.2.self_attn#0.Q` | 8×8×22×32 | float32 | -3.18155 / 2.40041 | 0.00257584 / 0.81288 |
| `encoder.layers.2.self_attn#0.K` | 8×8×22×32 | float32 | -2.94596 / 3.11414 | 0.00568027 / 0.867077 |
| `encoder.layers.2.self_attn#0.V` | 8×8×22×32 | float32 | -2.20196 / 2.19708 | 0.00344433 / 0.595523 |
| `encoder.layers.2.self_attn#0.finite_masked_logits` | 27632 | float32 | -1.94476 / 2.92718 | 0.334401 / 0.605038 |
| `encoder.layers.2.self_attn#0.softmax_before_dropout` | 8×8×22×22 | float32 | 0 / 0.54697 | 0.0454545 / 0.0443712 |
| `encoder.layers.2.self_attn#0.head_context_before_dropout` | 8×8×22×32 | float32 | -1.78039 / 1.84222 | 0.00384854 / 0.573158 |
| `encoder.layers.2.self_attn#0.entropy` | 8×8×22 | float32 | 0.999976 / 3.08375 | 2.79747 / 0.654333 |
| `encoder.layers.2.dropout1#0.input/0` | 22×8×256 | float32 | -5.71358 / 4.49006 | -0.009863 / 0.566959 |
| `encoder.layers.2.dropout1#0.output` | 22×8×256 | float32 | -6.34843 / 4.98896 | -0.00922891 / 0.600522 |
| `encoder.layers.2.norm1#0.input/0` | 22×8×256 | float32 | -15.0237 / 11.9506 | -0.010864 / 1.56713 |
| `encoder.layers.2.norm1#0.output` | 22×8×256 | float32 | -10.7306 / 7.92827 | -0.00244938 / 1.05193 |
| `encoder.layers.2.linear1#0.input/0` | 22×8×256 | float32 | -10.7306 / 7.92827 | -0.00244938 / 1.05193 |
| `encoder.layers.2.linear1#0.output` | 22×8×1024 | float32 | -2.02188 / 1.02483 | -0.250359 / 0.437773 |
| `encoder.layers.2.dropout#0.input/0` | 22×8×1024 | float32 | 0 / 1.02483 | 0.0660049 / 0.114449 |
| `encoder.layers.2.dropout#0.output` | 22×8×1024 | float32 | 0 / 1.13869 | 0.0660602 / 0.12266 |
| `encoder.layers.2.linear2#0.input/0` | 22×8×1024 | float32 | 0 / 1.13869 | 0.0660602 / 0.12266 |
| `encoder.layers.2.linear2#0.output` | 22×8×256 | float32 | -3.76657 / 2.42093 | -0.00764664 / 0.252367 |
| `encoder.layers.2.dropout2#0.input/0` | 22×8×256 | float32 | -3.76657 / 2.42093 | -0.00764664 / 0.252367 |
| `encoder.layers.2.dropout2#0.output` | 22×8×256 | float32 | -4.18508 / 2.68992 | -0.00803801 / 0.268422 |
| `encoder.layers.2.norm2#0.input/0` | 22×8×256 | float32 | -13.2016 / 10.0169 | -0.0104874 / 1.2919 |
| `encoder.layers.2.norm2#0.output` | 22×8×256 | float32 | -10.8822 / 8.2604 | -0.00279782 / 1.06015 |
| `encoder.layers.2#0.input/0` | 22×8×256 | float32 | -8.94471 / 7.33643 | -0.00163513 / 1.03579 |
| `encoder.layers.2#0.kwargs/src_key_padding_mask` | 8×22 | bool | 0 / 1 | 0.107955 / 0.310323 |
| `encoder.layers.2#0.kwargs/pos` | 22×1×256 | float32 | -0.999998 / 1 | 0.438587 / 0.554654 |
| `encoder.layers.2#0.output` | 22×8×256 | float32 | -10.8822 / 8.2604 | -0.00279782 / 1.06015 |
| `encoder.layers.3.self_attn#0.input/0` | 22×8×256 | float32 | -9.88224 / 8.2604 | 0.435789 / 1.15505 |
| `encoder.layers.3.self_attn#0.input/1` | 22×8×256 | float32 | -9.88224 / 8.2604 | 0.435789 / 1.15505 |
| `encoder.layers.3.self_attn#0.kwargs/value` | 22×8×256 | float32 | -10.8822 / 8.2604 | -0.00279782 / 1.06015 |
| `encoder.layers.3.self_attn#0.kwargs/key_padding_mask` | 8×22 | bool | 0 / 1 | 0.107955 / 0.310323 |
| `encoder.layers.3.self_attn#0.output/0` | 22×8×256 | float32 | -3.99509 / 3.5698 | -0.0120052 / 0.36485 |
| `encoder.layers.3.self_attn#0.output/1` | 8×22×22 | float32 | 0 / 0.477033 | 0.0455273 / 0.0423771 |
| `encoder.layers.3.self_attn#0.Q` | 8×8×22×32 | float32 | -2.92557 / 2.60259 | -0.0322572 / 0.821352 |
| `encoder.layers.3.self_attn#0.K` | 8×8×22×32 | float32 | -2.88484 / 2.94977 | 0.0095779 / 0.865868 |
| `encoder.layers.3.self_attn#0.V` | 8×8×22×32 | float32 | -1.48843 / 1.82226 | 0.0114337 / 0.449874 |
| `encoder.layers.3.self_attn#0.finite_masked_logits` | 27632 | float32 | -1.63765 / 2.02041 | 0.481609 / 0.560601 |
| `encoder.layers.3.self_attn#0.softmax_before_dropout` | 8×8×22×22 | float32 | 0 / 0.523471 | 0.0454545 / 0.0423414 |
| `encoder.layers.3.self_attn#0.head_context_before_dropout` | 8×8×22×32 | float32 | -1.22227 / 1.52651 | 0.0112085 / 0.43922 |
| `encoder.layers.3.self_attn#0.entropy` | 8×8×22 | float32 | 1.02101 / 3.08777 | 2.82313 / 0.659944 |
| `encoder.layers.3.dropout1#0.input/0` | 22×8×256 | float32 | -3.99509 / 3.5698 | -0.0120052 / 0.36485 |
| `encoder.layers.3.dropout1#0.output` | 22×8×256 | float32 | -4.43899 / 3.96645 | -0.0121294 / 0.385054 |
| `encoder.layers.3.norm1#0.input/0` | 22×8×256 | float32 | -15.0185 / 12.0061 | -0.0149272 / 1.39723 |
| `encoder.layers.3.norm1#0.output` | 22×8×256 | float32 | -12.1087 / 9.88934 | -0.00329267 / 1.0763 |
| `encoder.layers.3.linear1#0.input/0` | 22×8×256 | float32 | -12.1087 / 9.88934 | -0.00329267 / 1.0763 |
| `encoder.layers.3.linear1#0.output` | 22×8×1024 | float32 | -1.99331 / 0.548136 | -0.255421 / 0.396552 |
| `encoder.layers.3.dropout#0.input/0` | 22×8×1024 | float32 | 0 / 0.548136 | 0.0341992 / 0.0643558 |
| `encoder.layers.3.dropout#0.output` | 22×8×1024 | float32 | 0 / 0.60904 | 0.0342826 / 0.0688391 |
| `encoder.layers.3.linear2#0.input/0` | 22×8×1024 | float32 | 0 / 0.60904 | 0.0342826 / 0.0688391 |
| `encoder.layers.3.linear2#0.output` | 22×8×256 | float32 | -0.89596 / 0.800926 | -0.000632383 / 0.0571454 |
| `encoder.layers.3.dropout2#0.input/0` | 22×8×256 | float32 | -0.89596 / 0.800926 | -0.000632383 / 0.0571454 |
| `encoder.layers.3.dropout2#0.output` | 22×8×256 | float32 | -0.995511 / 0.889918 | -0.000739889 / 0.0600516 |
| `encoder.layers.3.norm2#0.input/0` | 22×8×256 | float32 | -12.2571 / 9.91271 | -0.00403256 / 1.10306 |
| `encoder.layers.3.norm2#0.output` | 22×8×256 | float32 | -10.5894 / 8.65169 | 0.000467551 / 0.967098 |
| `encoder.layers.3#0.input/0` | 22×8×256 | float32 | -10.8822 / 8.2604 | -0.00279782 / 1.06015 |
| `encoder.layers.3#0.kwargs/src_key_padding_mask` | 8×22 | bool | 0 / 1 | 0.107955 / 0.310323 |
| `encoder.layers.3#0.kwargs/pos` | 22×1×256 | float32 | -0.999998 / 1 | 0.438587 / 0.554654 |
| `encoder.layers.3#0.output` | 22×8×256 | float32 | -10.5894 / 8.65169 | 0.000467551 / 0.967098 |
| `encoder#0.input/0` | 22×8×256 | float32 | -3.21563 / 2.84934 | 0.00944928 / 0.512915 |
| `encoder#0.kwargs/pos` | 22×1×256 | float32 | -0.999998 / 1 | 0.438587 / 0.554654 |
| `encoder#0.kwargs/src_key_padding_mask` | 8×22 | bool | 0 / 1 | 0.107955 / 0.310323 |
| `encoder#0.output` | 22×8×256 | float32 | -10.5894 / 8.65169 | 0.000467551 / 0.967098 |
| `latent_proj#0.input/0` | 8×256 | float32 | -9.97544 / 8.54247 | 0.000452032 / 0.967039 |
| `latent_proj#0.output` | 8×64 | float32 | -0.0542526 / 0.0650123 | -0.00153108 / 0.0197952 |
| `latent_out_proj#0.input/0` | 8×32 | float32 | -3.56774 / 2.35623 | 0.0288782 / 0.951764 |
| `latent_out_proj#0.output` | 8×256 | float32 | -2.23639 / 2.08279 | 0.0159106 / 0.574903 |
| `backbones.0.0.body.conv1#0.input/0` | 8×3×128×128 | float32 | -2.01516 / 2.64 | 1.82041 / 0.964961 |
| `backbones.0.0.body.conv1#0.output` | 8×64×64×64 | float32 | -25.7899 / 33.4102 | -0.011425 / 2.30096 |
| `backbones.0.0.body.bn1#0.input/0` | 8×64×64×64 | float32 | -25.7899 / 33.4102 | -0.011425 / 2.30096 |
| `backbones.0.0.body.bn1#0.output` | 8×64×64×64 | float32 | -2.88662 / 3.56905 | 0.160919 / 0.513622 |
| `backbones.0.0.body.relu#0.input/0` | 8×64×64×64 | float32 | 0 / 3.56905 | 0.276234 / 0.285887 |
| `backbones.0.0.body.relu#0.output` | 8×64×64×64 | float32 | 0 / 3.56905 | 0.276234 / 0.285887 |
| `backbones.0.0.body.maxpool#0.input/0` | 8×64×64×64 | float32 | 0 / 3.56905 | 0.276234 / 0.285887 |
| `backbones.0.0.body.maxpool#0.output` | 8×64×32×32 | float32 | 0 / 3.56905 | 0.32065 / 0.330754 |
| `backbones.0.0.body.layer1.0.conv1#0.input/0` | 8×64×32×32 | float32 | 0 / 3.56905 | 0.32065 / 0.330754 |
| `backbones.0.0.body.layer1.0.conv1#0.output` | 8×64×32×32 | float32 | -12.1707 / 5.11643 | -0.786991 / 1.0648 |
| `backbones.0.0.body.layer1.0.bn1#0.input/0` | 8×64×32×32 | float32 | -12.1707 / 5.11643 | -0.786991 / 1.0648 |
| `backbones.0.0.body.layer1.0.bn1#0.output` | 8×64×32×32 | float32 | -5.32097 / 2.00292 | 0.0285265 / 0.422442 |
| `backbones.0.0.body.layer1.0.relu#0.input/0` | 8×64×32×32 | float32 | 0 / 2.00292 | 0.167859 / 0.148836 |
| `backbones.0.0.body.layer1.0.relu#0.output` | 8×64×32×32 | float32 | 0 / 2.00292 | 0.167859 / 0.148836 |
| `backbones.0.0.body.layer1.0.conv2#0.input/0` | 8×64×32×32 | float32 | 0 / 2.00292 | 0.167859 / 0.148836 |
| `backbones.0.0.body.layer1.0.conv2#0.output` | 8×64×32×32 | float32 | -3.60861 / 2.42024 | -0.0626429 / 0.514709 |
| `backbones.0.0.body.layer1.0.bn2#0.input/0` | 8×64×32×32 | float32 | -3.60861 / 2.42024 | -0.0626429 / 0.514709 |
| `backbones.0.0.body.layer1.0.bn2#0.output` | 8×64×32×32 | float32 | -3.75586 / 3.5737 | 0.0160728 / 0.438217 |
| `backbones.0.0.body.layer1.0.relu#1.input/0` | 8×64×32×32 | float32 | 0 / 3.96423 | 0.389072 / 0.366358 |
| `backbones.0.0.body.layer1.0.relu#1.output` | 8×64×32×32 | float32 | 0 / 3.96423 | 0.389072 / 0.366358 |
| `backbones.0.0.body.layer1.0#0.input/0` | 8×64×32×32 | float32 | 0 / 3.56905 | 0.32065 / 0.330754 |
| `backbones.0.0.body.layer1.0#0.output` | 8×64×32×32 | float32 | 0 / 3.96423 | 0.389072 / 0.366358 |
| `backbones.0.0.body.layer1.1.conv1#0.input/0` | 8×64×32×32 | float32 | 0 / 3.96423 | 0.389072 / 0.366358 |
| `backbones.0.0.body.layer1.1.conv1#0.output` | 8×64×32×32 | float32 | -8.3745 / 5.60483 | -0.485494 / 0.939789 |
| `backbones.0.0.body.layer1.1.bn1#0.input/0` | 8×64×32×32 | float32 | -8.3745 / 5.60483 | -0.485494 / 0.939789 |
| `backbones.0.0.body.layer1.1.bn1#0.output` | 8×64×32×32 | float32 | -3.053 / 2.46248 | -0.0168859 / 0.354193 |
| `backbones.0.0.body.layer1.1.relu#0.input/0` | 8×64×32×32 | float32 | 0 / 2.46248 | 0.123141 / 0.152031 |
| `backbones.0.0.body.layer1.1.relu#0.output` | 8×64×32×32 | float32 | 0 / 2.46248 | 0.123141 / 0.152031 |
| `backbones.0.0.body.layer1.1.conv2#0.input/0` | 8×64×32×32 | float32 | 0 / 2.46248 | 0.123141 / 0.152031 |
| `backbones.0.0.body.layer1.1.conv2#0.output` | 8×64×32×32 | float32 | -2.32731 / 2.13719 | -0.0136614 / 0.348611 |
| `backbones.0.0.body.layer1.1.bn2#0.input/0` | 8×64×32×32 | float32 | -2.32731 / 2.13719 | -0.0136614 / 0.348611 |
| `backbones.0.0.body.layer1.1.bn2#0.output` | 8×64×32×32 | float32 | -3.88571 / 3.33025 | 0.0117165 / 0.416172 |
| `backbones.0.0.body.layer1.1.relu#1.input/0` | 8×64×32×32 | float32 | 0 / 5.12764 | 0.47367 / 0.467529 |
| `backbones.0.0.body.layer1.1.relu#1.output` | 8×64×32×32 | float32 | 0 / 5.12764 | 0.47367 / 0.467529 |
| `backbones.0.0.body.layer1.1#0.input/0` | 8×64×32×32 | float32 | 0 / 3.96423 | 0.389072 / 0.366358 |
| `backbones.0.0.body.layer1.1#0.output` | 8×64×32×32 | float32 | 0 / 5.12764 | 0.47367 / 0.467529 |
| `backbones.0.0.body.layer1#0.input/0` | 8×64×32×32 | float32 | 0 / 3.56905 | 0.32065 / 0.330754 |
| `backbones.0.0.body.layer1#0.output` | 8×64×32×32 | float32 | 0 / 5.12764 | 0.47367 / 0.467529 |
| `backbones.0.0.body.layer2.0.conv1#0.input/0` | 8×64×32×32 | float32 | 0 / 5.12764 | 0.47367 / 0.467529 |
| `backbones.0.0.body.layer2.0.conv1#0.output` | 8×128×16×16 | float32 | -6.40825 / 4.93982 | -0.277141 / 0.818617 |
| `backbones.0.0.body.layer2.0.bn1#0.input/0` | 8×128×16×16 | float32 | -6.40825 / 4.93982 | -0.277141 / 0.818617 |
| `backbones.0.0.body.layer2.0.bn1#0.output` | 8×128×16×16 | float32 | -2.43088 / 2.09056 | -0.0619868 / 0.291521 |
| `backbones.0.0.body.layer2.0.relu#0.input/0` | 8×128×16×16 | float32 | 0 / 2.09056 | 0.0709608 / 0.156847 |
| `backbones.0.0.body.layer2.0.relu#0.output` | 8×128×16×16 | float32 | 0 / 2.09056 | 0.0709608 / 0.156847 |
| `backbones.0.0.body.layer2.0.conv2#0.input/0` | 8×128×16×16 | float32 | 0 / 2.09056 | 0.0709608 / 0.156847 |
| `backbones.0.0.body.layer2.0.conv2#0.output` | 8×128×16×16 | float32 | -2.90164 / 2.15895 | -0.198154 / 0.330096 |
| `backbones.0.0.body.layer2.0.bn2#0.input/0` | 8×128×16×16 | float32 | -2.90164 / 2.15895 | -0.198154 / 0.330096 |
| `backbones.0.0.body.layer2.0.bn2#0.output` | 8×128×16×16 | float32 | -2.90386 / 2.72438 | 0.00507188 / 0.350791 |
| `backbones.0.0.body.layer2.0.downsample.0#0.input/0` | 8×64×32×32 | float32 | 0 / 5.12764 | 0.47367 / 0.467529 |
| `backbones.0.0.body.layer2.0.downsample.0#0.output` | 8×128×16×16 | float32 | -2.57326 / 3.02803 | -0.11102 / 0.42967 |
| `backbones.0.0.body.layer2.0.downsample.1#0.input/0` | 8×128×16×16 | float32 | -2.57326 / 3.02803 | -0.11102 / 0.42967 |
| `backbones.0.0.body.layer2.0.downsample.1#0.output` | 8×128×16×16 | float32 | -2.91934 / 2.11399 | -0.0366559 / 0.237319 |
| `backbones.0.0.body.layer2.0.downsample#0.input/0` | 8×64×32×32 | float32 | 0 / 5.12764 | 0.47367 / 0.467529 |
| `backbones.0.0.body.layer2.0.downsample#0.output` | 8×128×16×16 | float32 | -2.91934 / 2.11399 | -0.0366559 / 0.237319 |
| `backbones.0.0.body.layer2.0.relu#1.input/0` | 8×128×16×16 | float32 | 0 / 3.2579 | 0.147868 / 0.240103 |
| `backbones.0.0.body.layer2.0.relu#1.output` | 8×128×16×16 | float32 | 0 / 3.2579 | 0.147868 / 0.240103 |
| `backbones.0.0.body.layer2.0#0.input/0` | 8×64×32×32 | float32 | 0 / 5.12764 | 0.47367 / 0.467529 |
| `backbones.0.0.body.layer2.0#0.output` | 8×128×16×16 | float32 | 0 / 3.2579 | 0.147868 / 0.240103 |
| `backbones.0.0.body.layer2.1.conv1#0.input/0` | 8×128×16×16 | float32 | 0 / 3.2579 | 0.147868 / 0.240103 |
| `backbones.0.0.body.layer2.1.conv1#0.output` | 8×128×16×16 | float32 | -4.23409 / 2.62071 | -0.221857 / 0.529876 |
| `backbones.0.0.body.layer2.1.bn1#0.input/0` | 8×128×16×16 | float32 | -4.23409 / 2.62071 | -0.221857 / 0.529876 |
| `backbones.0.0.body.layer2.1.bn1#0.output` | 8×128×16×16 | float32 | -2.54229 / 2.11585 | -0.15697 / 0.307131 |
| `backbones.0.0.body.layer2.1.relu#0.input/0` | 8×128×16×16 | float32 | 0 / 2.11585 | 0.044308 / 0.118324 |
| `backbones.0.0.body.layer2.1.relu#0.output` | 8×128×16×16 | float32 | 0 / 2.11585 | 0.044308 / 0.118324 |
| `backbones.0.0.body.layer2.1.conv2#0.input/0` | 8×128×16×16 | float32 | 0 / 2.11585 | 0.044308 / 0.118324 |
| `backbones.0.0.body.layer2.1.conv2#0.output` | 8×128×16×16 | float32 | -1.79193 / 1.54682 | -0.0599372 / 0.206838 |
| `backbones.0.0.body.layer2.1.bn2#0.input/0` | 8×128×16×16 | float32 | -1.79193 / 1.54682 | -0.0599372 / 0.206838 |
| `backbones.0.0.body.layer2.1.bn2#0.output` | 8×128×16×16 | float32 | -4.60172 / 2.83794 | -0.148433 / 0.337051 |
| `backbones.0.0.body.layer2.1.relu#1.input/0` | 8×128×16×16 | float32 | 0 / 4.42333 | 0.155958 / 0.276828 |
| `backbones.0.0.body.layer2.1.relu#1.output` | 8×128×16×16 | float32 | 0 / 4.42333 | 0.155958 / 0.276828 |
| `backbones.0.0.body.layer2.1#0.input/0` | 8×128×16×16 | float32 | 0 / 3.2579 | 0.147868 / 0.240103 |
| `backbones.0.0.body.layer2.1#0.output` | 8×128×16×16 | float32 | 0 / 4.42333 | 0.155958 / 0.276828 |
| `backbones.0.0.body.layer2#0.input/0` | 8×64×32×32 | float32 | 0 / 5.12764 | 0.47367 / 0.467529 |
| `backbones.0.0.body.layer2#0.output` | 8×128×16×16 | float32 | 0 / 4.42333 | 0.155958 / 0.276828 |
| `backbones.0.0.body.layer3.0.conv1#0.input/0` | 8×128×16×16 | float32 | 0 / 4.42333 | 0.155958 / 0.276828 |
| `backbones.0.0.body.layer3.0.conv1#0.output` | 8×256×8×8 | float32 | -4.0354 / 3.05218 | -0.374695 / 0.588811 |
| `backbones.0.0.body.layer3.0.bn1#0.input/0` | 8×256×8×8 | float32 | -4.0354 / 3.05218 | -0.374695 / 0.588811 |
| `backbones.0.0.body.layer3.0.bn1#0.output` | 8×256×8×8 | float32 | -2.31259 / 2.24799 | -0.149156 / 0.330215 |
| `backbones.0.0.body.layer3.0.relu#0.input/0` | 8×256×8×8 | float32 | 0 / 2.24799 | 0.0660833 / 0.153321 |
| `backbones.0.0.body.layer3.0.relu#0.output` | 8×256×8×8 | float32 | 0 / 2.24799 | 0.0660833 / 0.153321 |
| `backbones.0.0.body.layer3.0.conv2#0.input/0` | 8×256×8×8 | float32 | 0 / 2.24799 | 0.0660833 / 0.153321 |
| `backbones.0.0.body.layer3.0.conv2#0.output` | 8×256×8×8 | float32 | -2.23456 / 1.79843 | -0.0931774 / 0.320487 |
| `backbones.0.0.body.layer3.0.bn2#0.input/0` | 8×256×8×8 | float32 | -2.23456 / 1.79843 | -0.0931774 / 0.320487 |
| `backbones.0.0.body.layer3.0.bn2#0.output` | 8×256×8×8 | float32 | -2.3741 / 2.80039 | 0.00639956 / 0.313579 |
| `backbones.0.0.body.layer3.0.downsample.0#0.input/0` | 8×128×16×16 | float32 | 0 / 4.42333 | 0.155958 / 0.276828 |
| `backbones.0.0.body.layer3.0.downsample.0#0.output` | 8×256×8×8 | float32 | -1.52418 / 1.17186 | -0.055656 / 0.152404 |
| `backbones.0.0.body.layer3.0.downsample.1#0.input/0` | 8×256×8×8 | float32 | -1.52418 / 1.17186 | -0.055656 / 0.152404 |
| `backbones.0.0.body.layer3.0.downsample.1#0.output` | 8×256×8×8 | float32 | -1.58768 / 1.2516 | -0.0371687 / 0.135123 |
| `backbones.0.0.body.layer3.0.downsample#0.input/0` | 8×128×16×16 | float32 | 0 / 4.42333 | 0.155958 / 0.276828 |
| `backbones.0.0.body.layer3.0.downsample#0.output` | 8×256×8×8 | float32 | -1.58768 / 1.2516 | -0.0371687 / 0.135123 |
| `backbones.0.0.body.layer3.0.relu#1.input/0` | 8×256×8×8 | float32 | 0 / 3.54963 | 0.122223 / 0.201343 |
| `backbones.0.0.body.layer3.0.relu#1.output` | 8×256×8×8 | float32 | 0 / 3.54963 | 0.122223 / 0.201343 |
| `backbones.0.0.body.layer3.0#0.input/0` | 8×128×16×16 | float32 | 0 / 4.42333 | 0.155958 / 0.276828 |
| `backbones.0.0.body.layer3.0#0.output` | 8×256×8×8 | float32 | 0 / 3.54963 | 0.122223 / 0.201343 |
| `backbones.0.0.body.layer3.1.conv1#0.input/0` | 8×256×8×8 | float32 | 0 / 3.54963 | 0.122223 / 0.201343 |
| `backbones.0.0.body.layer3.1.conv1#0.output` | 8×256×8×8 | float32 | -3.02774 / 2.85538 | -0.362213 / 0.52071 |
| `backbones.0.0.body.layer3.1.bn1#0.input/0` | 8×256×8×8 | float32 | -3.02774 / 2.85538 | -0.362213 / 0.52071 |
| `backbones.0.0.body.layer3.1.bn1#0.output` | 8×256×8×8 | float32 | -2.13592 / 1.57177 | -0.213768 / 0.316203 |
| `backbones.0.0.body.layer3.1.relu#0.input/0` | 8×256×8×8 | float32 | 0 / 1.57177 | 0.0366062 / 0.095548 |
| `backbones.0.0.body.layer3.1.relu#0.output` | 8×256×8×8 | float32 | 0 / 1.57177 | 0.0366062 / 0.095548 |
| `backbones.0.0.body.layer3.1.conv2#0.input/0` | 8×256×8×8 | float32 | 0 / 1.57177 | 0.0366062 / 0.095548 |
| `backbones.0.0.body.layer3.1.conv2#0.output` | 8×256×8×8 | float32 | -1.19597 / 0.936792 | -0.0896561 / 0.168266 |
| `backbones.0.0.body.layer3.1.bn2#0.input/0` | 8×256×8×8 | float32 | -1.19597 / 0.936792 | -0.0896561 / 0.168266 |
| `backbones.0.0.body.layer3.1.bn2#0.output` | 8×256×8×8 | float32 | -2.98067 / 1.68029 | -0.176214 / 0.299572 |
| `backbones.0.0.body.layer3.1.relu#1.input/0` | 8×256×8×8 | float32 | 0 / 3.3215 | 0.110932 / 0.203047 |
| `backbones.0.0.body.layer3.1.relu#1.output` | 8×256×8×8 | float32 | 0 / 3.3215 | 0.110932 / 0.203047 |
| `backbones.0.0.body.layer3.1#0.input/0` | 8×256×8×8 | float32 | 0 / 3.54963 | 0.122223 / 0.201343 |
| `backbones.0.0.body.layer3.1#0.output` | 8×256×8×8 | float32 | 0 / 3.3215 | 0.110932 / 0.203047 |
| `backbones.0.0.body.layer3#0.input/0` | 8×128×16×16 | float32 | 0 / 4.42333 | 0.155958 / 0.276828 |
| `backbones.0.0.body.layer3#0.output` | 8×256×8×8 | float32 | 0 / 3.3215 | 0.110932 / 0.203047 |
| `backbones.0.0.body.layer4.0.conv1#0.input/0` | 8×256×8×8 | float32 | 0 / 3.3215 | 0.110932 / 0.203047 |
| `backbones.0.0.body.layer4.0.conv1#0.output` | 8×512×4×4 | float32 | -2.51336 / 1.98419 | -0.35595 / 0.405706 |
| `backbones.0.0.body.layer4.0.bn1#0.input/0` | 8×512×4×4 | float32 | -2.51336 / 1.98419 | -0.35595 / 0.405706 |
| `backbones.0.0.body.layer4.0.bn1#0.output` | 8×512×4×4 | float32 | -1.67365 / 1.39312 | -0.183978 / 0.242437 |
| `backbones.0.0.body.layer4.0.relu#0.input/0` | 8×512×4×4 | float32 | 0 / 1.39312 | 0.0290501 / 0.0884196 |
| `backbones.0.0.body.layer4.0.relu#0.output` | 8×512×4×4 | float32 | 0 / 1.39312 | 0.0290501 / 0.0884196 |
| `backbones.0.0.body.layer4.0.conv2#0.input/0` | 8×512×4×4 | float32 | 0 / 1.39312 | 0.0290501 / 0.0884196 |
| `backbones.0.0.body.layer4.0.conv2#0.output` | 8×512×4×4 | float32 | -0.960048 / 1.02236 | -0.123109 / 0.149866 |
| `backbones.0.0.body.layer4.0.bn2#0.input/0` | 8×512×4×4 | float32 | -0.960048 / 1.02236 | -0.123109 / 0.149866 |
| `backbones.0.0.body.layer4.0.bn2#0.output` | 8×512×4×4 | float32 | -2.91465 / 2.10438 | -0.136192 / 0.409494 |
| `backbones.0.0.body.layer4.0.downsample.0#0.input/0` | 8×256×8×8 | float32 | 0 / 3.3215 | 0.110932 / 0.203047 |
| `backbones.0.0.body.layer4.0.downsample.0#0.output` | 8×512×4×4 | float32 | -1.00351 / 1.48002 | -0.04773 / 0.169265 |
| `backbones.0.0.body.layer4.0.downsample.1#0.input/0` | 8×512×4×4 | float32 | -1.00351 / 1.48002 | -0.04773 / 0.169265 |
| `backbones.0.0.body.layer4.0.downsample.1#0.output` | 8×512×4×4 | float32 | -2.14232 / 2.13061 | -0.203018 / 0.264282 |
| `backbones.0.0.body.layer4.0.downsample#0.input/0` | 8×256×8×8 | float32 | 0 / 3.3215 | 0.110932 / 0.203047 |
| `backbones.0.0.body.layer4.0.downsample#0.output` | 8×512×4×4 | float32 | -2.14232 / 2.13061 | -0.203018 / 0.264282 |
| `backbones.0.0.body.layer4.0.relu#1.input/0` | 8×512×4×4 | float32 | 0 / 3.05941 | 0.0714462 / 0.200833 |
| `backbones.0.0.body.layer4.0.relu#1.output` | 8×512×4×4 | float32 | 0 / 3.05941 | 0.0714462 / 0.200833 |
| `backbones.0.0.body.layer4.0#0.input/0` | 8×256×8×8 | float32 | 0 / 3.3215 | 0.110932 / 0.203047 |
| `backbones.0.0.body.layer4.0#0.output` | 8×512×4×4 | float32 | 0 / 3.05941 | 0.0714462 / 0.200833 |
| `backbones.0.0.body.layer4.1.conv1#0.input/0` | 8×512×4×4 | float32 | 0 / 3.05941 | 0.0714462 / 0.200833 |
| `backbones.0.0.body.layer4.1.conv1#0.output` | 8×512×4×4 | float32 | -2.8254 / 2.60076 | -0.471632 / 0.376444 |
| `backbones.0.0.body.layer4.1.bn1#0.input/0` | 8×512×4×4 | float32 | -2.8254 / 2.60076 | -0.471632 / 0.376444 |
| `backbones.0.0.body.layer4.1.bn1#0.output` | 8×512×4×4 | float32 | -1.97656 / 1.16522 | -0.144288 / 0.286105 |
| `backbones.0.0.body.layer4.1.relu#0.input/0` | 8×512×4×4 | float32 | 0 / 1.16522 | 0.0463589 / 0.0982718 |
| `backbones.0.0.body.layer4.1.relu#0.output` | 8×512×4×4 | float32 | 0 / 1.16522 | 0.0463589 / 0.0982718 |
| `backbones.0.0.body.layer4.1.conv2#0.input/0` | 8×512×4×4 | float32 | 0 / 1.16522 | 0.0463589 / 0.0982718 |
| `backbones.0.0.body.layer4.1.conv2#0.output` | 8×512×4×4 | float32 | -0.609447 / 0.558367 | -0.0876924 / 0.114822 |
| `backbones.0.0.body.layer4.1.bn2#0.input/0` | 8×512×4×4 | float32 | -0.609447 / 0.558367 | -0.0876924 / 0.114822 |
| `backbones.0.0.body.layer4.1.bn2#0.output` | 8×512×4×4 | float32 | -10.7581 / 9.54985 | -0.65584 / 1.83058 |
| `backbones.0.0.body.layer4.1.relu#1.input/0` | 8×512×4×4 | float32 | 0 / 9.86076 | 0.472054 / 0.979586 |
| `backbones.0.0.body.layer4.1.relu#1.output` | 8×512×4×4 | float32 | 0 / 9.86076 | 0.472054 / 0.979586 |
| `backbones.0.0.body.layer4.1#0.input/0` | 8×512×4×4 | float32 | 0 / 3.05941 | 0.0714462 / 0.200833 |
| `backbones.0.0.body.layer4.1#0.output` | 8×512×4×4 | float32 | 0 / 9.86076 | 0.472054 / 0.979586 |
| `backbones.0.0.body.layer4#0.input/0` | 8×256×8×8 | float32 | 0 / 3.3215 | 0.110932 / 0.203047 |
| `backbones.0.0.body.layer4#0.output` | 8×512×4×4 | float32 | 0 / 9.86076 | 0.472054 / 0.979586 |
| `backbones.0.0.body#0.input/0` | 8×3×128×128 | float32 | -2.01516 / 2.64 | 1.82041 / 0.964961 |
| `backbones.0.0.body#0.output/0` | 8×512×4×4 | float32 | 0 / 9.86076 | 0.472054 / 0.979586 |
| `backbones.0.0#0.input/0` | 8×3×128×128 | float32 | -2.01516 / 2.64 | 1.82041 / 0.964961 |
| `backbones.0.0#0.output/0` | 8×512×4×4 | float32 | 0 / 9.86076 | 0.472054 / 0.979586 |
| `backbones.0.1#0.input/0` | 8×512×4×4 | float32 | 0 / 9.86076 | 0.472054 / 0.979586 |
| `backbones.0.1#0.output` | 1×256×4×4 | float32 | -1 / 1 | 0.486458 / 0.513184 |
| `backbones.0#0.input/0` | 8×3×128×128 | float32 | -2.01516 / 2.64 | 1.82041 / 0.964961 |
| `backbones.0#0.output/0/0` | 8×512×4×4 | float32 | 0 / 9.86076 | 0.472054 / 0.979586 |
| `backbones.0#0.output/1/0` | 1×256×4×4 | float32 | -1 / 1 | 0.486458 / 0.513184 |
| `input_proj#0.input/0` | 8×512×4×4 | float32 | 0 / 9.86076 | 0.472054 / 0.979586 |
| `input_proj#0.output` | 8×256×4×4 | float32 | -4.35335 / 4.83964 | -0.0552754 / 0.746761 |
| `backbones.0.0.body.conv1#1.input/0` | 8×3×128×128 | float32 | -2.01516 / 2.64 | 1.69819 / 1.2036 |
| `backbones.0.0.body.conv1#1.output` | 8×64×64×64 | float32 | -30.0042 / 30.6761 | -0.0138191 / 2.40873 |
| `backbones.0.0.body.bn1#1.input/0` | 8×64×64×64 | float32 | -30.0042 / 30.6761 | -0.0138191 / 2.40873 |
| `backbones.0.0.body.bn1#1.output` | 8×64×64×64 | float32 | -3.41311 / 3.95222 | 0.16192 / 0.52429 |
| `backbones.0.0.body.relu#1.input/0` | 8×64×64×64 | float32 | 0 / 3.95222 | 0.278016 / 0.296218 |
| `backbones.0.0.body.relu#1.output` | 8×64×64×64 | float32 | 0 / 3.95222 | 0.278016 / 0.296218 |
| `backbones.0.0.body.maxpool#1.input/0` | 8×64×64×64 | float32 | 0 / 3.95222 | 0.278016 / 0.296218 |
| `backbones.0.0.body.maxpool#1.output` | 8×64×32×32 | float32 | 0 / 3.95222 | 0.323582 / 0.357411 |
| `backbones.0.0.body.layer1.0.conv1#1.input/0` | 8×64×32×32 | float32 | 0 / 3.95222 | 0.323582 / 0.357411 |
| `backbones.0.0.body.layer1.0.conv1#1.output` | 8×64×32×32 | float32 | -14.9717 / 6.07234 | -0.78555 / 1.13492 |
| `backbones.0.0.body.layer1.0.bn1#1.input/0` | 8×64×32×32 | float32 | -14.9717 / 6.07234 | -0.78555 / 1.13492 |
| `backbones.0.0.body.layer1.0.bn1#1.output` | 8×64×32×32 | float32 | -6.4978 / 2.24672 | 0.0292617 / 0.461291 |
| `backbones.0.0.body.layer1.0.relu#2.input/0` | 8×64×32×32 | float32 | 0 / 2.24672 | 0.175882 / 0.158101 |
| `backbones.0.0.body.layer1.0.relu#2.output` | 8×64×32×32 | float32 | 0 / 2.24672 | 0.175882 / 0.158101 |
| `backbones.0.0.body.layer1.0.conv2#1.input/0` | 8×64×32×32 | float32 | 0 / 2.24672 | 0.175882 / 0.158101 |
| `backbones.0.0.body.layer1.0.conv2#1.output` | 8×64×32×32 | float32 | -4.27586 / 2.48313 | -0.0669829 / 0.538434 |
| `backbones.0.0.body.layer1.0.bn2#1.input/0` | 8×64×32×32 | float32 | -4.27586 / 2.48313 | -0.0669829 / 0.538434 |
| `backbones.0.0.body.layer1.0.bn2#1.output` | 8×64×32×32 | float32 | -4.48638 / 3.8999 | 0.0120891 / 0.468917 |
| `backbones.0.0.body.layer1.0.relu#3.input/0` | 8×64×32×32 | float32 | 0 / 4.75599 | 0.393524 / 0.379302 |
| `backbones.0.0.body.layer1.0.relu#3.output` | 8×64×32×32 | float32 | 0 / 4.75599 | 0.393524 / 0.379302 |
| `backbones.0.0.body.layer1.0#1.input/0` | 8×64×32×32 | float32 | 0 / 3.95222 | 0.323582 / 0.357411 |
| `backbones.0.0.body.layer1.0#1.output` | 8×64×32×32 | float32 | 0 / 4.75599 | 0.393524 / 0.379302 |
| `backbones.0.0.body.layer1.1.conv1#1.input/0` | 8×64×32×32 | float32 | 0 / 4.75599 | 0.393524 / 0.379302 |
| `backbones.0.0.body.layer1.1.conv1#1.output` | 8×64×32×32 | float32 | -10.1293 / 6.17159 | -0.486463 / 0.960149 |
| `backbones.0.0.body.layer1.1.bn1#1.input/0` | 8×64×32×32 | float32 | -10.1293 / 6.17159 | -0.486463 / 0.960149 |
| `backbones.0.0.body.layer1.1.bn1#1.output` | 8×64×32×32 | float32 | -3.29785 / 2.81412 | -0.0172535 / 0.376156 |
| `backbones.0.0.body.layer1.1.relu#2.input/0` | 8×64×32×32 | float32 | 0 / 2.81412 | 0.128362 / 0.160367 |
| `backbones.0.0.body.layer1.1.relu#2.output` | 8×64×32×32 | float32 | 0 / 2.81412 | 0.128362 / 0.160367 |
| `backbones.0.0.body.layer1.1.conv2#1.input/0` | 8×64×32×32 | float32 | 0 / 2.81412 | 0.128362 / 0.160367 |
| `backbones.0.0.body.layer1.1.conv2#1.output` | 8×64×32×32 | float32 | -2.59749 / 2.30471 | -0.0172786 / 0.36591 |
| `backbones.0.0.body.layer1.1.bn2#1.input/0` | 8×64×32×32 | float32 | -2.59749 / 2.30471 | -0.0172786 / 0.36591 |
| `backbones.0.0.body.layer1.1.bn2#1.output` | 8×64×32×32 | float32 | -5.06839 / 3.93421 | 0.00310667 / 0.443359 |
| `backbones.0.0.body.layer1.1.relu#3.input/0` | 8×64×32×32 | float32 | 0 / 6.35717 | 0.476405 / 0.475846 |
| `backbones.0.0.body.layer1.1.relu#3.output` | 8×64×32×32 | float32 | 0 / 6.35717 | 0.476405 / 0.475846 |
| `backbones.0.0.body.layer1.1#1.input/0` | 8×64×32×32 | float32 | 0 / 4.75599 | 0.393524 / 0.379302 |
| `backbones.0.0.body.layer1.1#1.output` | 8×64×32×32 | float32 | 0 / 6.35717 | 0.476405 / 0.475846 |
| `backbones.0.0.body.layer1#1.input/0` | 8×64×32×32 | float32 | 0 / 3.95222 | 0.323582 / 0.357411 |
| `backbones.0.0.body.layer1#1.output` | 8×64×32×32 | float32 | 0 / 6.35717 | 0.476405 / 0.475846 |
| `backbones.0.0.body.layer2.0.conv1#1.input/0` | 8×64×32×32 | float32 | 0 / 6.35717 | 0.476405 / 0.475846 |
| `backbones.0.0.body.layer2.0.conv1#1.output` | 8×128×16×16 | float32 | -7.1918 / 6.00533 | -0.290531 / 0.811803 |
| `backbones.0.0.body.layer2.0.bn1#1.input/0` | 8×128×16×16 | float32 | -7.1918 / 6.00533 | -0.290531 / 0.811803 |
| `backbones.0.0.body.layer2.0.bn1#1.output` | 8×128×16×16 | float32 | -2.8555 / 2.39229 | -0.0668663 / 0.290649 |
| `backbones.0.0.body.layer2.0.relu#2.input/0` | 8×128×16×16 | float32 | 0 / 2.39229 | 0.0677817 / 0.1511 |
| `backbones.0.0.body.layer2.0.relu#2.output` | 8×128×16×16 | float32 | 0 / 2.39229 | 0.0677817 / 0.1511 |
| `backbones.0.0.body.layer2.0.conv2#1.input/0` | 8×128×16×16 | float32 | 0 / 2.39229 | 0.0677817 / 0.1511 |
| `backbones.0.0.body.layer2.0.conv2#1.output` | 8×128×16×16 | float32 | -3.20284 / 2.14908 | -0.195531 / 0.317479 |
| `backbones.0.0.body.layer2.0.bn2#1.input/0` | 8×128×16×16 | float32 | -3.20284 / 2.14908 | -0.195531 / 0.317479 |
| `backbones.0.0.body.layer2.0.bn2#1.output` | 8×128×16×16 | float32 | -3.38725 / 3.03734 | 0.00916196 / 0.345545 |
| `backbones.0.0.body.layer2.0.downsample.0#1.input/0` | 8×64×32×32 | float32 | 0 / 6.35717 | 0.476405 / 0.475846 |
| `backbones.0.0.body.layer2.0.downsample.0#1.output` | 8×128×16×16 | float32 | -3.32343 / 3.15282 | -0.117437 / 0.440024 |
| `backbones.0.0.body.layer2.0.downsample.1#1.input/0` | 8×128×16×16 | float32 | -3.32343 / 3.15282 | -0.117437 / 0.440024 |
| `backbones.0.0.body.layer2.0.downsample.1#1.output` | 8×128×16×16 | float32 | -2.57481 / 2.12908 | -0.042388 / 0.243819 |
| `backbones.0.0.body.layer2.0.downsample#1.input/0` | 8×64×32×32 | float32 | 0 / 6.35717 | 0.476405 / 0.475846 |
| `backbones.0.0.body.layer2.0.downsample#1.output` | 8×128×16×16 | float32 | -2.57481 / 2.12908 | -0.042388 / 0.243819 |
| `backbones.0.0.body.layer2.0.relu#3.input/0` | 8×128×16×16 | float32 | 0 / 3.08423 | 0.145765 / 0.240183 |
| `backbones.0.0.body.layer2.0.relu#3.output` | 8×128×16×16 | float32 | 0 / 3.08423 | 0.145765 / 0.240183 |
| `backbones.0.0.body.layer2.0#1.input/0` | 8×64×32×32 | float32 | 0 / 6.35717 | 0.476405 / 0.475846 |
| `backbones.0.0.body.layer2.0#1.output` | 8×128×16×16 | float32 | 0 / 3.08423 | 0.145765 / 0.240183 |
| `backbones.0.0.body.layer2.1.conv1#1.input/0` | 8×128×16×16 | float32 | 0 / 3.08423 | 0.145765 / 0.240183 |
| `backbones.0.0.body.layer2.1.conv1#1.output` | 8×128×16×16 | float32 | -4.37385 / 3.1416 | -0.215209 / 0.528798 |
| `backbones.0.0.body.layer2.1.bn1#1.input/0` | 8×128×16×16 | float32 | -4.37385 / 3.1416 | -0.215209 / 0.528798 |
| `backbones.0.0.body.layer2.1.bn1#1.output` | 8×128×16×16 | float32 | -2.62049 / 2.67505 | -0.153207 / 0.310854 |
| `backbones.0.0.body.layer2.1.relu#2.input/0` | 8×128×16×16 | float32 | 0 / 2.67505 | 0.0471767 / 0.123542 |
| `backbones.0.0.body.layer2.1.relu#2.output` | 8×128×16×16 | float32 | 0 / 2.67505 | 0.0471767 / 0.123542 |
| `backbones.0.0.body.layer2.1.conv2#1.input/0` | 8×128×16×16 | float32 | 0 / 2.67505 | 0.0471767 / 0.123542 |
| `backbones.0.0.body.layer2.1.conv2#1.output` | 8×128×16×16 | float32 | -1.57493 / 1.54291 | -0.0730275 / 0.224745 |
| `backbones.0.0.body.layer2.1.bn2#1.input/0` | 8×128×16×16 | float32 | -1.57493 / 1.54291 | -0.0730275 / 0.224745 |
| `backbones.0.0.body.layer2.1.bn2#1.output` | 8×128×16×16 | float32 | -3.53156 / 2.68922 | -0.168845 / 0.359149 |
| `backbones.0.0.body.layer2.1.relu#3.input/0` | 8×128×16×16 | float32 | 0 / 3.9753 | 0.151363 / 0.275113 |
| `backbones.0.0.body.layer2.1.relu#3.output` | 8×128×16×16 | float32 | 0 / 3.9753 | 0.151363 / 0.275113 |
| `backbones.0.0.body.layer2.1#1.input/0` | 8×128×16×16 | float32 | 0 / 3.08423 | 0.145765 / 0.240183 |
| `backbones.0.0.body.layer2.1#1.output` | 8×128×16×16 | float32 | 0 / 3.9753 | 0.151363 / 0.275113 |
| `backbones.0.0.body.layer2#1.input/0` | 8×64×32×32 | float32 | 0 / 6.35717 | 0.476405 / 0.475846 |
| `backbones.0.0.body.layer2#1.output` | 8×128×16×16 | float32 | 0 / 3.9753 | 0.151363 / 0.275113 |
| `backbones.0.0.body.layer3.0.conv1#1.input/0` | 8×128×16×16 | float32 | 0 / 3.9753 | 0.151363 / 0.275113 |
| `backbones.0.0.body.layer3.0.conv1#1.output` | 8×256×8×8 | float32 | -3.99289 / 3.6854 | -0.351041 / 0.599806 |
| `backbones.0.0.body.layer3.0.bn1#1.input/0` | 8×256×8×8 | float32 | -3.99289 / 3.6854 | -0.351041 / 0.599806 |
| `backbones.0.0.body.layer3.0.bn1#1.output` | 8×256×8×8 | float32 | -2.50945 / 2.93719 | -0.133984 / 0.33947 |
| `backbones.0.0.body.layer3.0.relu#2.input/0` | 8×256×8×8 | float32 | 0 / 2.93719 | 0.0744136 / 0.163519 |
| `backbones.0.0.body.layer3.0.relu#2.output` | 8×256×8×8 | float32 | 0 / 2.93719 | 0.0744136 / 0.163519 |
| `backbones.0.0.body.layer3.0.conv2#1.input/0` | 8×256×8×8 | float32 | 0 / 2.93719 | 0.0744136 / 0.163519 |
| `backbones.0.0.body.layer3.0.conv2#1.output` | 8×256×8×8 | float32 | -1.77618 / 2.00947 | -0.093785 / 0.336528 |
| `backbones.0.0.body.layer3.0.bn2#1.input/0` | 8×256×8×8 | float32 | -1.77618 / 2.00947 | -0.093785 / 0.336528 |
| `backbones.0.0.body.layer3.0.bn2#1.output` | 8×256×8×8 | float32 | -2.29121 / 4.45516 | 0.00753538 / 0.337847 |
| `backbones.0.0.body.layer3.0.downsample.0#1.input/0` | 8×128×16×16 | float32 | 0 / 3.9753 | 0.151363 / 0.275113 |
| `backbones.0.0.body.layer3.0.downsample.0#1.output` | 8×256×8×8 | float32 | -1.15394 / 1.22003 | -0.0575731 / 0.147113 |
| `backbones.0.0.body.layer3.0.downsample.1#1.input/0` | 8×256×8×8 | float32 | -1.15394 / 1.22003 | -0.0575731 / 0.147113 |
| `backbones.0.0.body.layer3.0.downsample.1#1.output` | 8×256×8×8 | float32 | -1.39618 / 1.43418 | -0.0393504 / 0.134741 |
| `backbones.0.0.body.layer3.0.downsample#1.input/0` | 8×128×16×16 | float32 | 0 / 3.9753 | 0.151363 / 0.275113 |
| `backbones.0.0.body.layer3.0.downsample#1.output` | 8×256×8×8 | float32 | -1.39618 / 1.43418 | -0.0393504 / 0.134741 |
| `backbones.0.0.body.layer3.0.relu#3.input/0` | 8×256×8×8 | float32 | 0 / 4.07622 | 0.128635 / 0.216252 |
| `backbones.0.0.body.layer3.0.relu#3.output` | 8×256×8×8 | float32 | 0 / 4.07622 | 0.128635 / 0.216252 |
| `backbones.0.0.body.layer3.0#1.input/0` | 8×128×16×16 | float32 | 0 / 3.9753 | 0.151363 / 0.275113 |
| `backbones.0.0.body.layer3.0#1.output` | 8×256×8×8 | float32 | 0 / 4.07622 | 0.128635 / 0.216252 |
| `backbones.0.0.body.layer3.1.conv1#1.input/0` | 8×256×8×8 | float32 | 0 / 4.07622 | 0.128635 / 0.216252 |
| `backbones.0.0.body.layer3.1.conv1#1.output` | 8×256×8×8 | float32 | -2.45913 / 3.381 | -0.331002 / 0.528993 |
| `backbones.0.0.body.layer3.1.bn1#1.input/0` | 8×256×8×8 | float32 | -2.45913 / 3.381 | -0.331002 / 0.528993 |
| `backbones.0.0.body.layer3.1.bn1#1.output` | 8×256×8×8 | float32 | -2.01408 / 2.04718 | -0.189365 / 0.328787 |
| `backbones.0.0.body.layer3.1.relu#2.input/0` | 8×256×8×8 | float32 | 0 / 2.04718 | 0.0500125 / 0.126194 |
| `backbones.0.0.body.layer3.1.relu#2.output` | 8×256×8×8 | float32 | 0 / 2.04718 | 0.0500125 / 0.126194 |
| `backbones.0.0.body.layer3.1.conv2#1.input/0` | 8×256×8×8 | float32 | 0 / 2.04718 | 0.0500125 / 0.126194 |
| `backbones.0.0.body.layer3.1.conv2#1.output` | 8×256×8×8 | float32 | -1.35586 / 1.31004 | -0.126967 / 0.219955 |
| `backbones.0.0.body.layer3.1.bn2#1.input/0` | 8×256×8×8 | float32 | -1.35586 / 1.31004 | -0.126967 / 0.219955 |
| `backbones.0.0.body.layer3.1.bn2#1.output` | 8×256×8×8 | float32 | -3.80266 / 2.12427 | -0.242406 / 0.389627 |
| `backbones.0.0.body.layer3.1.relu#3.input/0` | 8×256×8×8 | float32 | 0 / 3.54356 | 0.113938 / 0.221803 |
| `backbones.0.0.body.layer3.1.relu#3.output` | 8×256×8×8 | float32 | 0 / 3.54356 | 0.113938 / 0.221803 |
| `backbones.0.0.body.layer3.1#1.input/0` | 8×256×8×8 | float32 | 0 / 4.07622 | 0.128635 / 0.216252 |
| `backbones.0.0.body.layer3.1#1.output` | 8×256×8×8 | float32 | 0 / 3.54356 | 0.113938 / 0.221803 |
| `backbones.0.0.body.layer3#1.input/0` | 8×128×16×16 | float32 | 0 / 3.9753 | 0.151363 / 0.275113 |
| `backbones.0.0.body.layer3#1.output` | 8×256×8×8 | float32 | 0 / 3.54356 | 0.113938 / 0.221803 |
| `backbones.0.0.body.layer4.0.conv1#1.input/0` | 8×256×8×8 | float32 | 0 / 3.54356 | 0.113938 / 0.221803 |
| `backbones.0.0.body.layer4.0.conv1#1.output` | 8×512×4×4 | float32 | -2.9598 / 2.19291 | -0.319778 / 0.407094 |
| `backbones.0.0.body.layer4.0.bn1#1.input/0` | 8×512×4×4 | float32 | -2.9598 / 2.19291 | -0.319778 / 0.407094 |
| `backbones.0.0.body.layer4.0.bn1#1.output` | 8×512×4×4 | float32 | -1.59733 / 1.27495 | -0.157269 / 0.25102 |
| `backbones.0.0.body.layer4.0.relu#2.input/0` | 8×512×4×4 | float32 | 0 / 1.27495 | 0.0368219 / 0.1009 |
| `backbones.0.0.body.layer4.0.relu#2.output` | 8×512×4×4 | float32 | 0 / 1.27495 | 0.0368219 / 0.1009 |
| `backbones.0.0.body.layer4.0.conv2#1.input/0` | 8×512×4×4 | float32 | 0 / 1.27495 | 0.0368219 / 0.1009 |
| `backbones.0.0.body.layer4.0.conv2#1.output` | 8×512×4×4 | float32 | -0.990794 / 1.05535 | -0.128847 / 0.167931 |
| `backbones.0.0.body.layer4.0.bn2#1.input/0` | 8×512×4×4 | float32 | -0.990794 / 1.05535 | -0.128847 / 0.167931 |
| `backbones.0.0.body.layer4.0.bn2#1.output` | 8×512×4×4 | float32 | -2.62999 / 2.69521 | -0.15183 / 0.462228 |
| `backbones.0.0.body.layer4.0.downsample.0#1.input/0` | 8×256×8×8 | float32 | 0 / 3.54356 | 0.113938 / 0.221803 |
| `backbones.0.0.body.layer4.0.downsample.0#1.output` | 8×512×4×4 | float32 | -1.20547 / 1.35249 | -0.0547823 / 0.218465 |
| `backbones.0.0.body.layer4.0.downsample.1#1.input/0` | 8×512×4×4 | float32 | -1.20547 / 1.35249 | -0.0547823 / 0.218465 |
| `backbones.0.0.body.layer4.0.downsample.1#1.output` | 8×512×4×4 | float32 | -2.28621 / 2.39402 | -0.213871 / 0.34826 |
| `backbones.0.0.body.layer4.0.downsample#1.input/0` | 8×256×8×8 | float32 | 0 / 3.54356 | 0.113938 / 0.221803 |
| `backbones.0.0.body.layer4.0.downsample#1.output` | 8×512×4×4 | float32 | -2.28621 / 2.39402 | -0.213871 / 0.34826 |
| `backbones.0.0.body.layer4.0.relu#3.input/0` | 8×512×4×4 | float32 | 0 / 4.16488 | 0.0611988 / 0.17838 |
| `backbones.0.0.body.layer4.0.relu#3.output` | 8×512×4×4 | float32 | 0 / 4.16488 | 0.0611988 / 0.17838 |
| `backbones.0.0.body.layer4.0#1.input/0` | 8×256×8×8 | float32 | 0 / 3.54356 | 0.113938 / 0.221803 |
| `backbones.0.0.body.layer4.0#1.output` | 8×512×4×4 | float32 | 0 / 4.16488 | 0.0611988 / 0.17838 |
| `backbones.0.0.body.layer4.1.conv1#1.input/0` | 8×512×4×4 | float32 | 0 / 4.16488 | 0.0611988 / 0.17838 |
| `backbones.0.0.body.layer4.1.conv1#1.output` | 8×512×4×4 | float32 | -2.70218 / 1.99354 | -0.484098 / 0.331792 |
| `backbones.0.0.body.layer4.1.bn1#1.input/0` | 8×512×4×4 | float32 | -2.70218 / 1.99354 | -0.484098 / 0.331792 |
| `backbones.0.0.body.layer4.1.bn1#1.output` | 8×512×4×4 | float32 | -1.83474 / 1.07713 | -0.154406 / 0.260914 |
| `backbones.0.0.body.layer4.1.relu#2.input/0` | 8×512×4×4 | float32 | 0 / 1.07713 | 0.0386213 / 0.0864876 |
| `backbones.0.0.body.layer4.1.relu#2.output` | 8×512×4×4 | float32 | 0 / 1.07713 | 0.0386213 / 0.0864876 |
| `backbones.0.0.body.layer4.1.conv2#1.input/0` | 8×512×4×4 | float32 | 0 / 1.07713 | 0.0386213 / 0.0864876 |
| `backbones.0.0.body.layer4.1.conv2#1.output` | 8×512×4×4 | float32 | -0.547975 / 0.46313 | -0.0972747 / 0.0955507 |
| `backbones.0.0.body.layer4.1.bn2#1.input/0` | 8×512×4×4 | float32 | -0.547975 / 0.46313 | -0.0972747 / 0.0955507 |
| `backbones.0.0.body.layer4.1.bn2#1.output` | 8×512×4×4 | float32 | -7.70296 / 8.70637 | -0.814305 / 1.53222 |
| `backbones.0.0.body.layer4.1.relu#3.input/0` | 8×512×4×4 | float32 | 0 / 9.19453 | 0.309464 / 0.763038 |
| `backbones.0.0.body.layer4.1.relu#3.output` | 8×512×4×4 | float32 | 0 / 9.19453 | 0.309464 / 0.763038 |
| `backbones.0.0.body.layer4.1#1.input/0` | 8×512×4×4 | float32 | 0 / 4.16488 | 0.0611988 / 0.17838 |
| `backbones.0.0.body.layer4.1#1.output` | 8×512×4×4 | float32 | 0 / 9.19453 | 0.309464 / 0.763038 |
| `backbones.0.0.body.layer4#1.input/0` | 8×256×8×8 | float32 | 0 / 3.54356 | 0.113938 / 0.221803 |
| `backbones.0.0.body.layer4#1.output` | 8×512×4×4 | float32 | 0 / 9.19453 | 0.309464 / 0.763038 |
| `backbones.0.0.body#1.input/0` | 8×3×128×128 | float32 | -2.01516 / 2.64 | 1.69819 / 1.2036 |
| `backbones.0.0.body#1.output/0` | 8×512×4×4 | float32 | 0 / 9.19453 | 0.309464 / 0.763038 |
| `backbones.0.0#1.input/0` | 8×3×128×128 | float32 | -2.01516 / 2.64 | 1.69819 / 1.2036 |
| `backbones.0.0#1.output/0` | 8×512×4×4 | float32 | 0 / 9.19453 | 0.309464 / 0.763038 |
| `backbones.0.1#1.input/0` | 8×512×4×4 | float32 | 0 / 9.19453 | 0.309464 / 0.763038 |
| `backbones.0.1#1.output` | 1×256×4×4 | float32 | -1 / 1 | 0.486458 / 0.513184 |
| `backbones.0#1.input/0` | 8×3×128×128 | float32 | -2.01516 / 2.64 | 1.69819 / 1.2036 |
| `backbones.0#1.output/0/0` | 8×512×4×4 | float32 | 0 / 9.19453 | 0.309464 / 0.763038 |
| `backbones.0#1.output/1/0` | 1×256×4×4 | float32 | -1 / 1 | 0.486458 / 0.513184 |
| `input_proj#1.input/0` | 8×512×4×4 | float32 | 0 / 9.19453 | 0.309464 / 0.763038 |
| `input_proj#1.output` | 8×256×4×4 | float32 | -3.68496 / 5.22975 | -0.0537298 / 0.562111 |
| `input_proj_robot_state#0.input/0` | 8×9 | float32 | -2.28367 / 1.68056 | 0.0934244 / 1.12004 |
| `input_proj_robot_state#0.output` | 8×256 | float32 | -2.15566 / 2.47709 | -0.00122815 / 0.695709 |
| `transformer.encoder.layers.0.self_attn#0.input/0` | 34×8×256 | float32 | -4.22343 / 5.97914 | 0.409111 / 0.891292 |
| `transformer.encoder.layers.0.self_attn#0.input/1` | 34×8×256 | float32 | -4.22343 / 5.97914 | 0.409111 / 0.891292 |
| `transformer.encoder.layers.0.self_attn#0.kwargs/value` | 34×8×256 | float32 | -4.35335 / 5.22975 | -0.0508647 / 0.659765 |
| `transformer.encoder.layers.0.self_attn#0.output/0` | 34×8×256 | float32 | -4.5312 / 3.22297 | 0.00636686 / 0.377178 |
| `transformer.encoder.layers.0.self_attn#0.output/1` | 8×34×34 | float32 | 0.000522588 / 0.567306 | 0.0293433 / 0.0463412 |
| `transformer.encoder.layers.0.self_attn#0.Q` | 8×8×34×32 | float32 | -4.6691 / 4.72718 | -0.00579361 / 0.909238 |
| `transformer.encoder.layers.0.self_attn#0.K` | 8×8×34×32 | float32 | -4.73046 / 5.17562 | -0.0440897 / 0.800813 |
| `transformer.encoder.layers.0.self_attn#0.V` | 8×8×34×32 | float32 | -4.60989 / 3.87856 | -0.012821 / 0.486826 |
| `transformer.encoder.layers.0.self_attn#0.finite_masked_logits` | 73984 | float32 | -11.9362 / 12.5 | -0.788555 / 1.26885 |
| `transformer.encoder.layers.0.self_attn#0.softmax_before_dropout` | 8×8×34×34 | float32 | 5.81835e-10 / 0.997849 | 0.0294118 / 0.0642517 |
| `transformer.encoder.layers.0.self_attn#0.head_context_before_dropout` | 8×8×34×32 | float32 | -4.49891 / 3.64144 | -0.0165509 / 0.336703 |
| `transformer.encoder.layers.0.self_attn#0.entropy` | 8×8×34 | float32 | 0.0220671 / 3.5139 | 2.7667 / 0.765844 |
| `transformer.encoder.layers.0.dropout1#0.input/0` | 34×8×256 | float32 | -4.5312 / 3.22297 | 0.00636686 / 0.377178 |
| `transformer.encoder.layers.0.dropout1#0.output` | 34×8×256 | float32 | -5.03467 / 3.58108 | 0.00620773 / 0.399289 |
| `transformer.encoder.layers.0.norm1#0.input/0` | 34×8×256 | float32 | -7.05851 / 5.65749 | -0.044657 / 0.771235 |
| `transformer.encoder.layers.0.norm1#0.output` | 34×8×256 | float32 | -4.26972 / 3.89793 | 0.000169195 / 1.00067 |
| `transformer.encoder.layers.0.linear1#0.input/0` | 34×8×256 | float32 | -4.26972 / 3.89793 | 0.000169195 / 1.00067 |
| `transformer.encoder.layers.0.linear1#0.output` | 34×8×1024 | float32 | -2.89605 / 2.76713 | -0.115052 / 0.653505 |
| `transformer.encoder.layers.0.dropout#0.input/0` | 34×8×1024 | float32 | 0 / 2.76713 | 0.207976 / 0.345995 |
| `transformer.encoder.layers.0.dropout#0.output` | 34×8×1024 | float32 | 0 / 3.07459 | 0.207893 / 0.371301 |
| `transformer.encoder.layers.0.linear2#0.input/0` | 34×8×1024 | float32 | 0 / 3.07459 | 0.207893 / 0.371301 |
| `transformer.encoder.layers.0.linear2#0.output` | 34×8×256 | float32 | -2.46936 / 2.64917 | 0.00766089 / 0.591697 |
| `transformer.encoder.layers.0.dropout2#0.input/0` | 34×8×256 | float32 | -2.46936 / 2.64917 | 0.00766089 / 0.591697 |
| `transformer.encoder.layers.0.dropout2#0.output` | 34×8×256 | float32 | -2.74374 / 2.94352 | 0.0068963 / 0.623899 |
| `transformer.encoder.layers.0.norm2#0.input/0` | 34×8×256 | float32 | -5.46011 / 5.32059 | 0.00706549 / 1.24394 |
| `transformer.encoder.layers.0.norm2#0.output` | 34×8×256 | float32 | -4.16483 / 4.31858 | 0.000235738 / 1.00204 |
| `transformer.encoder.layers.0#0.input/0` | 34×8×256 | float32 | -4.35335 / 5.22975 | -0.0508647 / 0.659765 |
| `transformer.encoder.layers.0#0.kwargs/pos` | 34×8×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.encoder.layers.0#0.output` | 34×8×256 | float32 | -4.16483 / 4.31858 | 0.000235738 / 1.00204 |
| `transformer.encoder.layers.1.self_attn#0.input/0` | 34×8×256 | float32 | -4.71945 / 5.25257 | 0.460212 / 1.16435 |
| `transformer.encoder.layers.1.self_attn#0.input/1` | 34×8×256 | float32 | -4.71945 / 5.25257 | 0.460212 / 1.16435 |
| `transformer.encoder.layers.1.self_attn#0.kwargs/value` | 34×8×256 | float32 | -4.16483 / 4.31858 | 0.000235738 / 1.00204 |
| `transformer.encoder.layers.1.self_attn#0.output/0` | 34×8×256 | float32 | -2.82159 / 2.15498 | -0.0534994 / 0.67902 |
| `transformer.encoder.layers.1.self_attn#0.output/1` | 8×34×34 | float32 | 0.00130662 / 0.491093 | 0.029472 / 0.0330554 |
| `transformer.encoder.layers.1.self_attn#0.Q` | 8×8×34×32 | float32 | -5.03114 / 4.75904 | 0.0204467 / 1.20545 |
| `transformer.encoder.layers.1.self_attn#0.K` | 8×8×34×32 | float32 | -3.72202 / 3.99447 | -0.0108299 / 0.97524 |
| `transformer.encoder.layers.1.self_attn#0.V` | 8×8×34×32 | float32 | -3.06182 / 2.97075 | 0.0476582 / 0.754375 |
| `transformer.encoder.layers.1.self_attn#0.finite_masked_logits` | 73984 | float32 | -8.85009 / 8.57524 | 0.00299511 / 2.17618 |
| `transformer.encoder.layers.1.self_attn#0.softmax_before_dropout` | 8×8×34×34 | float32 | 4.99204e-07 / 0.999762 | 0.0294118 / 0.0700292 |
| `transformer.encoder.layers.1.self_attn#0.head_context_before_dropout` | 8×8×34×32 | float32 | -2.07204 / 1.98596 | 0.0424992 / 0.597519 |
| `transformer.encoder.layers.1.self_attn#0.entropy` | 8×8×34 | float32 | 0.00295797 / 3.48189 | 2.54424 / 0.958282 |
| `transformer.encoder.layers.1.dropout1#0.input/0` | 34×8×256 | float32 | -2.82159 / 2.15498 | -0.0534994 / 0.67902 |
| `transformer.encoder.layers.1.dropout1#0.output` | 34×8×256 | float32 | -3.1351 / 2.39442 | -0.0540645 / 0.716044 |
| `transformer.encoder.layers.1.norm1#0.input/0` | 34×8×256 | float32 | -4.86355 / 4.72377 | -0.0538288 / 1.27704 |
| `transformer.encoder.layers.1.norm1#0.output` | 34×8×256 | float32 | -3.80694 / 3.75912 | -1.36157e-05 / 1.00065 |
| `transformer.encoder.layers.1.linear1#0.input/0` | 34×8×256 | float32 | -3.80694 / 3.75912 | -1.36157e-05 / 1.00065 |
| `transformer.encoder.layers.1.linear1#0.output` | 34×8×1024 | float32 | -3.20248 / 2.99174 | -0.0720549 / 0.675687 |
| `transformer.encoder.layers.1.dropout#0.input/0` | 34×8×1024 | float32 | 0 / 2.99174 | 0.23603 / 0.380048 |
| `transformer.encoder.layers.1.dropout#0.output` | 34×8×1024 | float32 | 0 / 3.32415 | 0.236161 / 0.408327 |
| `transformer.encoder.layers.1.linear2#0.input/0` | 34×8×1024 | float32 | 0 / 3.32415 | 0.236161 / 0.408327 |
| `transformer.encoder.layers.1.linear2#0.output` | 34×8×256 | float32 | -2.60174 / 3.06468 | 0.0228689 / 0.670088 |
| `transformer.encoder.layers.1.dropout2#0.input/0` | 34×8×256 | float32 | -2.60174 / 3.06468 | 0.0228689 / 0.670088 |
| `transformer.encoder.layers.1.dropout2#0.output` | 34×8×256 | float32 | -2.77067 / 3.4052 | 0.0220276 / 0.705403 |
| `transformer.encoder.layers.1.norm2#0.input/0` | 34×8×256 | float32 | -5.39829 / 5.38386 | 0.022014 / 1.33635 |
| `transformer.encoder.layers.1.norm2#0.output` | 34×8×256 | float32 | -4.30776 / 4.21274 | 0.000551901 / 1.00135 |
| `transformer.encoder.layers.1#0.input/0` | 34×8×256 | float32 | -4.16483 / 4.31858 | 0.000235738 / 1.00204 |
| `transformer.encoder.layers.1#0.kwargs/pos` | 34×8×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.encoder.layers.1#0.output` | 34×8×256 | float32 | -4.30776 / 4.21274 | 0.000551901 / 1.00135 |
| `transformer.encoder.layers.2.self_attn#0.input/0` | 34×8×256 | float32 | -5.0581 / 5.688 | 0.460528 / 1.16356 |
| `transformer.encoder.layers.2.self_attn#0.input/1` | 34×8×256 | float32 | -5.0581 / 5.688 | 0.460528 / 1.16356 |
| `transformer.encoder.layers.2.self_attn#0.kwargs/value` | 34×8×256 | float32 | -4.30776 / 4.21274 | 0.000551901 / 1.00135 |
| `transformer.encoder.layers.2.self_attn#0.output/0` | 34×8×256 | float32 | -3.15071 / 2.76211 | -0.00978062 / 0.803445 |
| `transformer.encoder.layers.2.self_attn#0.output/1` | 8×34×34 | float32 | 0.000826624 / 0.443262 | 0.0295148 / 0.060513 |
| `transformer.encoder.layers.2.self_attn#0.Q` | 8×8×34×32 | float32 | -4.5625 / 4.72092 | -0.0320485 / 1.2341 |
| `transformer.encoder.layers.2.self_attn#0.K` | 8×8×34×32 | float32 | -4.17589 / 4.01766 | 0.0392071 / 1.04143 |
| `transformer.encoder.layers.2.self_attn#0.V` | 8×8×34×32 | float32 | -2.96922 / 3.04846 | 0.0242311 / 0.751174 |
| `transformer.encoder.layers.2.self_attn#0.finite_masked_logits` | 73984 | float32 | -9.90471 / 15.1296 | -1.05366 / 2.95613 |
| `transformer.encoder.layers.2.self_attn#0.softmax_before_dropout` | 8×8×34×34 | float32 | 3.79483e-11 / 0.999994 | 0.0294118 / 0.101588 |
| `transformer.encoder.layers.2.self_attn#0.head_context_before_dropout` | 8×8×34×32 | float32 | -2.96914 / 2.69796 | 0.0421693 / 0.6961 |
| `transformer.encoder.layers.2.self_attn#0.entropy` | 8×8×34 | float32 | 9.71254e-05 / 3.48642 | 1.99617 / 1.3689 |
| `transformer.encoder.layers.2.dropout1#0.input/0` | 34×8×256 | float32 | -3.15071 / 2.76211 | -0.00978062 / 0.803445 |
| `transformer.encoder.layers.2.dropout1#0.output` | 34×8×256 | float32 | -3.50079 / 3.06901 | -0.0108737 / 0.847417 |
| `transformer.encoder.layers.2.norm1#0.input/0` | 34×8×256 | float32 | -5.68074 / 6.41045 | -0.0103218 / 1.4047 |
| `transformer.encoder.layers.2.norm1#0.output` | 34×8×256 | float32 | -3.87805 / 4.36749 | 0.000404012 / 1.00055 |
| `transformer.encoder.layers.2.linear1#0.input/0` | 34×8×256 | float32 | -3.87805 / 4.36749 | 0.000404012 / 1.00055 |
| `transformer.encoder.layers.2.linear1#0.output` | 34×8×1024 | float32 | -2.98127 / 2.94423 | -0.0658861 / 0.678775 |
| `transformer.encoder.layers.2.dropout#0.input/0` | 34×8×1024 | float32 | 0 / 2.94423 | 0.238463 / 0.386152 |
| `transformer.encoder.layers.2.dropout#0.output` | 34×8×1024 | float32 | 0 / 3.27137 | 0.238859 / 0.415167 |
| `transformer.encoder.layers.2.linear2#0.input/0` | 34×8×1024 | float32 | 0 / 3.27137 | 0.238859 / 0.415167 |
| `transformer.encoder.layers.2.linear2#0.output` | 34×8×256 | float32 | -2.87713 / 3.03934 | -0.000933142 / 0.712517 |
| `transformer.encoder.layers.2.dropout2#0.input/0` | 34×8×256 | float32 | -2.87713 / 3.03934 | -0.000933142 / 0.712517 |
| `transformer.encoder.layers.2.dropout2#0.output` | 34×8×256 | float32 | -3.19681 / 3.37704 | -0.00194558 / 0.750187 |
| `transformer.encoder.layers.2.norm2#0.input/0` | 34×8×256 | float32 | -5.96103 / 5.67507 | -0.00154157 / 1.39037 |
| `transformer.encoder.layers.2.norm2#0.output` | 34×8×256 | float32 | -4.36744 / 4.19265 | 3.453e-05 / 1.00087 |
| `transformer.encoder.layers.2#0.input/0` | 34×8×256 | float32 | -4.30776 / 4.21274 | 0.000551901 / 1.00135 |
| `transformer.encoder.layers.2#0.kwargs/pos` | 34×8×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.encoder.layers.2#0.output` | 34×8×256 | float32 | -4.36744 / 4.19265 | 3.453e-05 / 1.00087 |
| `transformer.encoder.layers.3.self_attn#0.input/0` | 34×8×256 | float32 | -4.55986 / 5.54387 | 0.460011 / 1.15829 |
| `transformer.encoder.layers.3.self_attn#0.input/1` | 34×8×256 | float32 | -4.55986 / 5.54387 | 0.460011 / 1.15829 |
| `transformer.encoder.layers.3.self_attn#0.kwargs/value` | 34×8×256 | float32 | -4.36744 / 4.19265 | 3.453e-05 / 1.00087 |
| `transformer.encoder.layers.3.self_attn#0.output/0` | 34×8×256 | float32 | -2.73899 / 2.48598 | 0.000478964 / 0.648651 |
| `transformer.encoder.layers.3.self_attn#0.output/1` | 8×34×34 | float32 | 0.000939096 / 0.480867 | 0.029411 / 0.0275273 |
| `transformer.encoder.layers.3.self_attn#0.Q` | 8×8×34×32 | float32 | -4.05055 / 4.47176 | 0.00530862 / 1.0713 |
| `transformer.encoder.layers.3.self_attn#0.K` | 8×8×34×32 | float32 | -4.14194 / 3.96495 | 0.0985511 / 1.07444 |
| `transformer.encoder.layers.3.self_attn#0.V` | 8×8×34×32 | float32 | -3.28831 / 3.10246 | 0.0305953 / 0.729862 |
| `transformer.encoder.layers.3.self_attn#0.finite_masked_logits` | 73984 | float32 | -15.9635 / 10.6196 | 0.49323 / 2.69367 |
| `transformer.encoder.layers.3.self_attn#0.softmax_before_dropout` | 8×8×34×34 | float32 | 7.54722e-11 / 0.999994 | 0.0294118 / 0.0648312 |
| `transformer.encoder.layers.3.self_attn#0.head_context_before_dropout` | 8×8×34×32 | float32 | -2.76468 / 2.48102 | 0.0488611 / 0.614352 |
| `transformer.encoder.layers.3.self_attn#0.entropy` | 8×8×34 | float32 | 8.57791e-05 / 3.49409 | 2.87236 / 1.09871 |
| `transformer.encoder.layers.3.dropout1#0.input/0` | 34×8×256 | float32 | -2.73899 / 2.48598 | 0.000478964 / 0.648651 |
| `transformer.encoder.layers.3.dropout1#0.output` | 34×8×256 | float32 | -3.04332 / 2.7622 | 0.00114648 / 0.684074 |
| `transformer.encoder.layers.3.norm1#0.input/0` | 34×8×256 | float32 | -5.07614 / 5.31851 | 0.00118101 / 1.33222 |
| `transformer.encoder.layers.3.norm1#0.output` | 34×8×256 | float32 | -3.88661 / 4.01026 | -9.97338e-05 / 1.00069 |
| `transformer.encoder.layers.3.linear1#0.input/0` | 34×8×256 | float32 | -3.88661 / 4.01026 | -9.97338e-05 / 1.00069 |
| `transformer.encoder.layers.3.linear1#0.output` | 34×8×1024 | float32 | -2.72497 / 3.40689 | -0.0568433 / 0.720059 |
| `transformer.encoder.layers.3.dropout#0.input/0` | 34×8×1024 | float32 | 0 / 3.40689 | 0.258786 / 0.421964 |
| `transformer.encoder.layers.3.dropout#0.output` | 34×8×1024 | float32 | 0 / 3.78543 | 0.259004 / 0.453207 |
| `transformer.encoder.layers.3.linear2#0.input/0` | 34×8×1024 | float32 | 0 / 3.78543 | 0.259004 / 0.453207 |
| `transformer.encoder.layers.3.linear2#0.output` | 34×8×256 | float32 | -3.01284 / 3.19088 | 0.0051788 / 0.830073 |
| `transformer.encoder.layers.3.dropout2#0.input/0` | 34×8×256 | float32 | -3.01284 / 3.19088 | 0.0051788 / 0.830073 |
| `transformer.encoder.layers.3.dropout2#0.output` | 34×8×256 | float32 | -3.3476 / 3.54542 | 0.00629961 / 0.874786 |
| `transformer.encoder.layers.3.norm2#0.input/0` | 34×8×256 | float32 | -5.38632 / 6.01354 | 0.00619988 / 1.50706 |
| `transformer.encoder.layers.3.norm2#0.output` | 34×8×256 | float32 | -3.62481 / 3.99693 | -0.0002215 / 1.00451 |
| `transformer.encoder.layers.3#0.input/0` | 34×8×256 | float32 | -4.36744 / 4.19265 | 3.453e-05 / 1.00087 |
| `transformer.encoder.layers.3#0.kwargs/pos` | 34×8×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.encoder.layers.3#0.output` | 34×8×256 | float32 | -3.62481 / 3.99693 | -0.0002215 / 1.00451 |
| `transformer.encoder#0.input/0` | 34×8×256 | float32 | -4.35335 / 5.22975 | -0.0508647 / 0.659765 |
| `transformer.encoder#0.kwargs/pos` | 34×8×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.encoder#0.output` | 34×8×256 | float32 | -3.62481 / 3.99693 | -0.0002215 / 1.00451 |
| `transformer.decoder.layers.0.self_attn#0.input/0` | 20×8×256 | float32 | -3.2951 / 3.4811 | 0.00363679 / 1.00246 |
| `transformer.decoder.layers.0.self_attn#0.input/1` | 20×8×256 | float32 | -3.2951 / 3.4811 | 0.00363679 / 1.00246 |
| `transformer.decoder.layers.0.self_attn#0.kwargs/value` | 20×8×256 | float32 | 0 / 0 | 0 / 0 |
| `transformer.decoder.layers.0.self_attn#0.output/0` | 20×8×256 | float32 | -0.0334379 / 0.0305996 | -0.000163403 / 0.00694229 |
| `transformer.decoder.layers.0.self_attn#0.output/1` | 8×20×20 | float32 | 0.0112076 / 0.221003 | 0.0498553 / 0.0264953 |
| `transformer.decoder.layers.0.self_attn#0.Q` | 8×8×20×32 | float32 | -2.71959 / 2.58389 | -6.30279e-05 / 0.740944 |
| `transformer.decoder.layers.0.self_attn#0.K` | 8×8×20×32 | float32 | -2.5855 / 2.50048 | -0.00558665 / 0.733397 |
| `transformer.decoder.layers.0.self_attn#0.V` | 8×8×20×32 | float32 | -0.00697566 / 0.00703156 | -6.13069e-05 / 0.00191815 |
| `transformer.decoder.layers.0.self_attn#0.finite_masked_logits` | 25600 | float32 | -2.46222 / 5.60495 | -0.00607277 / 0.72966 |
| `transformer.decoder.layers.0.self_attn#0.softmax_before_dropout` | 8×8×20×20 | float32 | 0.000570414 / 0.946308 | 0.05 / 0.0681051 |
| `transformer.decoder.layers.0.self_attn#0.head_context_before_dropout` | 8×8×20×32 | float32 | -0.00697566 / 0.00703156 | -6.13069e-05 / 0.00191815 |
| `transformer.decoder.layers.0.self_attn#0.entropy` | 8×8×20 | float32 | 0.358769 / 2.94141 | 2.55838 / 0.48199 |
| `transformer.decoder.layers.0.dropout1#0.input/0` | 20×8×256 | float32 | -0.0334379 / 0.0305996 | -0.000163403 / 0.00694229 |
| `transformer.decoder.layers.0.dropout1#0.output` | 20×8×256 | float32 | -0.0371532 / 0.0339996 | -0.000119629 / 0.00729274 |
| `transformer.decoder.layers.0.norm1#0.input/0` | 20×8×256 | float32 | -0.0371532 / 0.0339996 | -0.000119629 / 0.00729274 |
| `transformer.decoder.layers.0.norm1#0.output` | 20×8×256 | float32 | -4.84831 / 4.39971 | -0.000266991 / 0.918588 |
| `transformer.decoder.layers.0.multihead_attn#0.kwargs/query` | 20×8×256 | float32 | -6.78955 / 6.66387 | 0.0033698 / 1.36465 |
| `transformer.decoder.layers.0.multihead_attn#0.kwargs/key` | 34×8×256 | float32 | -4.61874 / 5.09899 | 0.459755 / 1.16148 |
| `transformer.decoder.layers.0.multihead_attn#0.kwargs/value` | 34×8×256 | float32 | -3.62481 / 3.99693 | -0.0002215 / 1.00451 |
| `transformer.decoder.layers.0.multihead_attn#0.output/0` | 20×8×256 | float32 | -6.91812 / 5.67955 | -0.0103228 / 1.35478 |
| `transformer.decoder.layers.0.multihead_attn#0.output/1` | 8×20×34 | float32 | 2.9477e-05 / 0.558754 | 0.0293323 / 0.0525856 |
| `transformer.decoder.layers.0.multihead_attn#0.Q` | 8×8×20×32 | float32 | -4.88726 / 4.83475 | -0.0175936 / 1.12082 |
| `transformer.decoder.layers.0.multihead_attn#0.K` | 8×8×34×32 | float32 | -4.29035 / 4.58226 | -0.0873813 / 1.15215 |
| `transformer.decoder.layers.0.multihead_attn#0.V` | 8×8×34×32 | float32 | -3.88946 / 3.46105 | -0.0589935 / 1.07594 |
| `transformer.decoder.layers.0.multihead_attn#0.finite_masked_logits` | 43520 | float32 | -14.8265 / 11.2469 | -0.0239171 / 3.05617 |
| `transformer.decoder.layers.0.multihead_attn#0.softmax_before_dropout` | 8×8×20×34 | float32 | 4.10768e-11 / 0.999742 | 0.0294118 / 0.0912319 |
| `transformer.decoder.layers.0.multihead_attn#0.head_context_before_dropout` | 8×8×20×32 | float32 | -3.40339 / 2.98905 | -0.00941548 / 0.951064 |
| `transformer.decoder.layers.0.multihead_attn#0.entropy` | 8×8×20 | float32 | 0.00321011 / 3.4979 | 2.24104 / 1.33609 |
| `transformer.decoder.layers.0.dropout2#0.input/0` | 20×8×256 | float32 | -6.91812 / 5.67955 | -0.0103228 / 1.35478 |
| `transformer.decoder.layers.0.dropout2#0.output` | 20×8×256 | float32 | -7.6868 / 6.18938 | -0.0100943 / 1.42799 |
| `transformer.decoder.layers.0.norm2#0.input/0` | 20×8×256 | float32 | -11.6859 / 9.188 | -0.0103613 / 1.90853 |
| `transformer.decoder.layers.0.norm2#0.output` | 20×8×256 | float32 | -5.28851 / 4.35961 | 0.000113859 / 1.00939 |
| `transformer.decoder.layers.0.linear1#0.input/0` | 20×8×256 | float32 | -5.28851 / 4.35961 | 0.000113859 / 1.00939 |
| `transformer.decoder.layers.0.linear1#0.output` | 20×8×1024 | float32 | -3.45786 / 2.68935 | -0.390624 / 0.726524 |
| `transformer.decoder.layers.0.dropout#0.input/0` | 20×8×1024 | float32 | 0 / 2.68935 | 0.119377 / 0.257516 |
| `transformer.decoder.layers.0.dropout#0.output` | 20×8×1024 | float32 | 0 / 2.98817 | 0.119623 / 0.27482 |
| `transformer.decoder.layers.0.linear2#0.input/0` | 20×8×1024 | float32 | 0 / 2.98817 | 0.119623 / 0.27482 |
| `transformer.decoder.layers.0.linear2#0.output` | 20×8×256 | float32 | -5.30974 / 8.61515 | -0.00832819 / 0.647704 |
| `transformer.decoder.layers.0.dropout3#0.input/0` | 20×8×256 | float32 | -5.30974 / 8.61515 | -0.00832819 / 0.647704 |
| `transformer.decoder.layers.0.dropout3#0.output` | 20×8×256 | float32 | -5.89971 / 9.57239 | -0.0092276 / 0.681479 |
| `transformer.decoder.layers.0.norm3#0.input/0` | 20×8×256 | float32 | -9.53969 / 12.8996 | -0.00911374 / 1.505 |
| `transformer.decoder.layers.0.norm3#0.output` | 20×8×256 | float32 | -5.89596 / 6.46657 | -0.000594985 / 1.0156 |
| `transformer.decoder.layers.0#0.input/0` | 20×8×256 | float32 | 0 / 0 | 0 / 0 |
| `transformer.decoder.layers.0#0.input/1` | 34×8×256 | float32 | -3.62481 / 3.99693 | -0.0002215 / 1.00451 |
| `transformer.decoder.layers.0#0.kwargs/pos` | 34×8×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.decoder.layers.0#0.kwargs/query_pos` | 20×8×256 | float32 | -3.2951 / 3.4811 | 0.00363679 / 1.00246 |
| `transformer.decoder.layers.0#0.output` | 20×8×256 | float32 | -5.89596 / 6.46657 | -0.000594985 / 1.0156 |
| `transformer.decoder.norm#0.input/0` | 20×8×256 | float32 | -5.89596 / 6.46657 | -0.000594985 / 1.0156 |
| `transformer.decoder.norm#0.output` | 20×8×256 | float32 | -5.69342 / 6.30635 | 0.00026708 / 0.986273 |
| `transformer.decoder.layers.1.self_attn#0.input/0` | 20×8×256 | float32 | -7.15205 / 7.52625 | 0.0030418 / 1.42931 |
| `transformer.decoder.layers.1.self_attn#0.input/1` | 20×8×256 | float32 | -7.15205 / 7.52625 | 0.0030418 / 1.42931 |
| `transformer.decoder.layers.1.self_attn#0.kwargs/value` | 20×8×256 | float32 | -5.89596 / 6.46657 | -0.000594985 / 1.0156 |
| `transformer.decoder.layers.1.self_attn#0.output/0` | 20×8×256 | float32 | -2.24125 / 2.20836 | -0.000495932 / 0.703631 |
| `transformer.decoder.layers.1.self_attn#0.output/1` | 8×20×20 | float32 | 0.0125955 / 0.139426 | 0.0501267 / 0.0168679 |
| `transformer.decoder.layers.1.self_attn#0.Q` | 8×8×20×32 | float32 | -3.7654 / 4.05449 | -0.00499756 / 1.02457 |
| `transformer.decoder.layers.1.self_attn#0.K` | 8×8×20×32 | float32 | -4.00773 / 3.96511 | 0.0132926 / 1.0453 |
| `transformer.decoder.layers.1.self_attn#0.V` | 8×8×20×32 | float32 | -2.67603 / 2.51606 | -0.0860141 / 0.723826 |
| `transformer.decoder.layers.1.self_attn#0.finite_masked_logits` | 25600 | float32 | -3.89405 / 3.97317 | -0.0920147 / 1.0485 |
| `transformer.decoder.layers.1.self_attn#0.softmax_before_dropout` | 8×8×20×20 | float32 | 0.00153378 / 0.465179 | 0.05 / 0.0424922 |
| `transformer.decoder.layers.1.self_attn#0.head_context_before_dropout` | 8×8×20×32 | float32 | -2.03897 / 2.2534 | -0.0901708 / 0.668108 |
| `transformer.decoder.layers.1.self_attn#0.entropy` | 8×8×20 | float32 | 2.06503 / 2.92494 | 2.70853 / 0.133236 |
| `transformer.decoder.layers.1.dropout1#0.input/0` | 20×8×256 | float32 | -2.24125 / 2.20836 | -0.000495932 / 0.703631 |
| `transformer.decoder.layers.1.dropout1#0.output` | 20×8×256 | float32 | -2.49027 / 2.45373 | -0.000409418 / 0.743777 |
| `transformer.decoder.layers.1.norm1#0.input/0` | 20×8×256 | float32 | -6.51539 / 7.01069 | -0.0010044 / 1.25679 |
| `transformer.decoder.layers.1.norm1#0.output` | 20×8×256 | float32 | -5.17449 / 5.42184 | -1.23833e-09 / 0.999997 |
| `transformer.decoder.layers.1.multihead_attn#0.kwargs/query` | 20×8×256 | float32 | -5.93499 / 6.48152 | 0.00363679 / 1.42027 |
| `transformer.decoder.layers.1.multihead_attn#0.kwargs/key` | 34×8×256 | float32 | -4.61874 / 5.09899 | 0.459755 / 1.16148 |
| `transformer.decoder.layers.1.multihead_attn#0.kwargs/value` | 34×8×256 | float32 | -3.62481 / 3.99693 | -0.0002215 / 1.00451 |
| `transformer.decoder.layers.1.multihead_attn#0.output/0` | 20×8×256 | float32 | -2.21197 / 2.58431 | 0.0287013 / 0.607231 |
| `transformer.decoder.layers.1.multihead_attn#0.output/1` | 8×20×34 | float32 | 0.00973457 / 0.103524 | 0.0294151 / 0.00710278 |
| `transformer.decoder.layers.1.multihead_attn#0.Q` | 8×8×20×32 | float32 | -4.79144 / 3.75412 | 0.00405585 / 0.990045 |
| `transformer.decoder.layers.1.multihead_attn#0.K` | 8×8×34×32 | float32 | -3.63937 / 3.98359 | 0.0233198 / 0.894972 |
| `transformer.decoder.layers.1.multihead_attn#0.V` | 8×8×34×32 | float32 | -2.9574 / 2.6032 | 0.042931 / 0.709125 |
| `transformer.decoder.layers.1.multihead_attn#0.finite_masked_logits` | 43520 | float32 | -3.35414 / 3.37317 | -0.0594644 / 0.853449 |
| `transformer.decoder.layers.1.multihead_attn#0.softmax_before_dropout` | 8×8×20×34 | float32 | 0.000749174 / 0.455445 | 0.0294118 / 0.0165813 |
| `transformer.decoder.layers.1.multihead_attn#0.head_context_before_dropout` | 8×8×20×32 | float32 | -2.31934 / 2.00275 | 0.0395728 / 0.60018 |
| `transformer.decoder.layers.1.multihead_attn#0.entropy` | 8×8×20 | float32 | 2.37802 / 3.51157 | 3.41749 / 0.119397 |
| `transformer.decoder.layers.1.dropout2#0.input/0` | 20×8×256 | float32 | -2.21197 / 2.58431 | 0.0287013 / 0.607231 |
| `transformer.decoder.layers.1.dropout2#0.output` | 20×8×256 | float32 | -2.45775 / 2.87146 | 0.0298311 / 0.639504 |
| `transformer.decoder.layers.1.norm2#0.input/0` | 20×8×256 | float32 | -4.85577 / 5.293 | 0.0298311 / 1.16637 |
| `transformer.decoder.layers.1.norm2#0.output` | 20×8×256 | float32 | -4.10271 / 4.26544 | -4.4947e-11 / 0.999996 |
| `transformer.decoder.layers.1.linear1#0.input/0` | 20×8×256 | float32 | -4.10271 / 4.26544 | -4.4947e-11 / 0.999996 |
| `transformer.decoder.layers.1.linear1#0.output` | 20×8×1024 | float32 | -2.55822 / 2.57178 | -0.0208058 / 0.633195 |
| `transformer.decoder.layers.1.dropout#0.input/0` | 20×8×1024 | float32 | 0 / 2.57178 | 0.243547 / 0.360318 |
| `transformer.decoder.layers.1.dropout#0.output` | 20×8×1024 | float32 | 0 / 2.85754 | 0.244028 / 0.388502 |
| `transformer.decoder.layers.1.linear2#0.input/0` | 20×8×1024 | float32 | 0 / 2.85754 | 0.244028 / 0.388502 |
| `transformer.decoder.layers.1.linear2#0.output` | 20×8×256 | float32 | -2.52285 / 2.17473 | -0.032451 / 0.591662 |
| `transformer.decoder.layers.1.dropout3#0.input/0` | 20×8×256 | float32 | -2.52285 / 2.17473 | -0.032451 / 0.591662 |
| `transformer.decoder.layers.1.dropout3#0.output` | 20×8×256 | float32 | -2.80317 / 2.41636 | -0.0327409 / 0.624206 |
| `transformer.decoder.layers.1.norm3#0.input/0` | 20×8×256 | float32 | -5.35942 / 4.71504 | -0.0327409 / 1.1835 |
| `transformer.decoder.layers.1.norm3#0.output` | 20×8×256 | float32 | -4.57975 / 4.05737 | -8.49453e-11 / 0.999996 |
| `transformer.decoder.layers.1#0.input/0` | 20×8×256 | float32 | -5.89596 / 6.46657 | -0.000594985 / 1.0156 |
| `transformer.decoder.layers.1#0.input/1` | 34×8×256 | float32 | -3.62481 / 3.99693 | -0.0002215 / 1.00451 |
| `transformer.decoder.layers.1#0.kwargs/pos` | 34×8×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.decoder.layers.1#0.kwargs/query_pos` | 20×8×256 | float32 | -3.2951 / 3.4811 | 0.00363679 / 1.00246 |
| `transformer.decoder.layers.1#0.output` | 20×8×256 | float32 | -4.57975 / 4.05737 | -8.49453e-11 / 0.999996 |
| `transformer.decoder.norm#1.input/0` | 20×8×256 | float32 | -4.57975 / 4.05737 | -8.49453e-11 / 0.999996 |
| `transformer.decoder.norm#1.output` | 20×8×256 | float32 | -4.51723 / 4.01063 | 0.000148538 / 0.986195 |
| `transformer.decoder.layers.2.self_attn#0.input/0` | 20×8×256 | float32 | -7.31945 / 5.47642 | 0.00363679 / 1.41702 |
| `transformer.decoder.layers.2.self_attn#0.input/1` | 20×8×256 | float32 | -7.31945 / 5.47642 | 0.00363679 / 1.41702 |
| `transformer.decoder.layers.2.self_attn#0.kwargs/value` | 20×8×256 | float32 | -4.57975 / 4.05737 | -8.49453e-11 / 0.999996 |
| `transformer.decoder.layers.2.self_attn#0.output/0` | 20×8×256 | float32 | -2.22422 / 2.36325 | 0.00572123 / 0.668596 |
| `transformer.decoder.layers.2.self_attn#0.output/1` | 8×20×20 | float32 | 0.0107278 / 0.142613 | 0.0498909 / 0.0164615 |
| `transformer.decoder.layers.2.self_attn#0.Q` | 8×8×20×32 | float32 | -3.77831 / 3.76062 | 0.0028623 / 0.977584 |
| `transformer.decoder.layers.2.self_attn#0.K` | 8×8×20×32 | float32 | -3.82267 / 3.78934 | 0.0131994 / 0.985364 |
| `transformer.decoder.layers.2.self_attn#0.V` | 8×8×20×32 | float32 | -2.3565 / 2.49175 | 0.0107 / 0.751353 |
| `transformer.decoder.layers.2.self_attn#0.finite_masked_logits` | 25600 | float32 | -4.01751 / 4.21408 | 0.0222602 / 1.03172 |
| `transformer.decoder.layers.2.self_attn#0.softmax_before_dropout` | 8×8×20×20 | float32 | 0.00162396 / 0.569506 | 0.05 / 0.0416998 |
| `transformer.decoder.layers.2.self_attn#0.head_context_before_dropout` | 8×8×20×32 | float32 | -1.80853 / 2.07269 | 0.00968722 / 0.69289 |
| `transformer.decoder.layers.2.self_attn#0.entropy` | 8×8×20 | float32 | 1.84543 / 2.95254 | 2.71782 / 0.13055 |
| `transformer.decoder.layers.2.dropout1#0.input/0` | 20×8×256 | float32 | -2.22422 / 2.36325 | 0.00572123 / 0.668596 |
| `transformer.decoder.layers.2.dropout1#0.output` | 20×8×256 | float32 | -2.47136 / 2.62583 | 0.00576055 / 0.705218 |
| `transformer.decoder.layers.2.norm1#0.input/0` | 20×8×256 | float32 | -4.79295 / 5.54765 | 0.00576055 / 1.1975 |
| `transformer.decoder.layers.2.norm1#0.output` | 20×8×256 | float32 | -4.09883 / 4.47041 | -1.241e-09 / 0.999996 |
| `transformer.decoder.layers.2.multihead_attn#0.kwargs/query` | 20×8×256 | float32 | -6.99275 / 5.53009 | 0.00363679 / 1.41634 |
| `transformer.decoder.layers.2.multihead_attn#0.kwargs/key` | 34×8×256 | float32 | -4.61874 / 5.09899 | 0.459755 / 1.16148 |
| `transformer.decoder.layers.2.multihead_attn#0.kwargs/value` | 34×8×256 | float32 | -3.62481 / 3.99693 | -0.0002215 / 1.00451 |
| `transformer.decoder.layers.2.multihead_attn#0.output/0` | 20×8×256 | float32 | -1.88837 / 2.13033 | 0.00956271 / 0.598147 |
| `transformer.decoder.layers.2.multihead_attn#0.output/1` | 8×20×34 | float32 | 0.0066597 / 0.124057 | 0.0293348 / 0.00712901 |
| `transformer.decoder.layers.2.multihead_attn#0.Q` | 8×8×20×32 | float32 | -4.31849 / 3.52279 | 0.0298305 / 0.998205 |
| `transformer.decoder.layers.2.multihead_attn#0.K` | 8×8×34×32 | float32 | -3.88735 / 3.67388 | 0.00464099 / 0.914604 |
| `transformer.decoder.layers.2.multihead_attn#0.V` | 8×8×34×32 | float32 | -2.77783 / 2.67587 | 0.00626657 / 0.717317 |
| `transformer.decoder.layers.2.multihead_attn#0.finite_masked_logits` | 43520 | float32 | -3.29511 / 3.57679 | 0.182881 / 0.943347 |
| `transformer.decoder.layers.2.multihead_attn#0.softmax_before_dropout` | 8×8×20×34 | float32 | 0.000465418 / 0.386035 | 0.0294118 / 0.0153453 |
| `transformer.decoder.layers.2.multihead_attn#0.head_context_before_dropout` | 8×8×20×32 | float32 | -2.2039 / 2.00057 | 0.00700459 / 0.602577 |
| `transformer.decoder.layers.2.multihead_attn#0.entropy` | 8×8×20 | float32 | 2.55586 / 3.51006 | 3.42594 / 0.084027 |
| `transformer.decoder.layers.2.dropout2#0.input/0` | 20×8×256 | float32 | -1.88837 / 2.13033 | 0.00956271 / 0.598147 |
| `transformer.decoder.layers.2.dropout2#0.output` | 20×8×256 | float32 | -2.09819 / 2.36703 | 0.00782019 / 0.630977 |
| `transformer.decoder.layers.2.norm2#0.input/0` | 20×8×256 | float32 | -4.94141 / 5.06694 | 0.00782019 / 1.18451 |
| `transformer.decoder.layers.2.norm2#0.output` | 20×8×256 | float32 | -4.31172 / 4.10319 | -6.9254e-10 / 0.999996 |
| `transformer.decoder.layers.2.linear1#0.input/0` | 20×8×256 | float32 | -4.31172 / 4.10319 | -6.9254e-10 / 0.999996 |
| `transformer.decoder.layers.2.linear1#0.output` | 20×8×1024 | float32 | -2.65789 / 2.74888 | -0.00207616 / 0.622268 |
| `transformer.decoder.layers.2.dropout#0.input/0` | 20×8×1024 | float32 | 0 / 2.74888 | 0.247237 / 0.363083 |
| `transformer.decoder.layers.2.dropout#0.output` | 20×8×1024 | float32 | 0 / 3.05431 | 0.247309 / 0.391264 |
| `transformer.decoder.layers.2.linear2#0.input/0` | 20×8×1024 | float32 | 0 / 3.05431 | 0.247309 / 0.391264 |
| `transformer.decoder.layers.2.linear2#0.output` | 20×8×256 | float32 | -2.29081 / 2.53316 | 0.00687097 / 0.589987 |
| `transformer.decoder.layers.2.dropout3#0.input/0` | 20×8×256 | float32 | -2.29081 / 2.53316 | 0.00687097 / 0.589987 |
| `transformer.decoder.layers.2.dropout3#0.output` | 20×8×256 | float32 | -2.54534 / 2.81462 | 0.0065579 / 0.622077 |
| `transformer.decoder.layers.2.norm3#0.input/0` | 20×8×256 | float32 | -5.04072 / 4.84022 | 0.0065579 / 1.16228 |
| `transformer.decoder.layers.2.norm3#0.output` | 20×8×256 | float32 | -4.27672 / 4.00438 | -6.1385e-10 / 0.999996 |
| `transformer.decoder.layers.2#0.input/0` | 20×8×256 | float32 | -4.57975 / 4.05737 | -8.49453e-11 / 0.999996 |
| `transformer.decoder.layers.2#0.input/1` | 34×8×256 | float32 | -3.62481 / 3.99693 | -0.0002215 / 1.00451 |
| `transformer.decoder.layers.2#0.kwargs/pos` | 34×8×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.decoder.layers.2#0.kwargs/query_pos` | 20×8×256 | float32 | -3.2951 / 3.4811 | 0.00363679 / 1.00246 |
| `transformer.decoder.layers.2#0.output` | 20×8×256 | float32 | -4.27672 / 4.00438 | -6.1385e-10 / 0.999996 |
| `transformer.decoder.norm#2.input/0` | 20×8×256 | float32 | -4.27672 / 4.00438 | -6.1385e-10 / 0.999996 |
| `transformer.decoder.norm#2.output` | 20×8×256 | float32 | -4.21595 / 3.969 | 0.000101877 / 0.985964 |
| `transformer.decoder.layers.3.self_attn#0.input/0` | 20×8×256 | float32 | -6.24879 / 5.70506 | 0.00363679 / 1.41115 |
| `transformer.decoder.layers.3.self_attn#0.input/1` | 20×8×256 | float32 | -6.24879 / 5.70506 | 0.00363679 / 1.41115 |
| `transformer.decoder.layers.3.self_attn#0.kwargs/value` | 20×8×256 | float32 | -4.27672 / 4.00438 | -6.1385e-10 / 0.999996 |
| `transformer.decoder.layers.3.self_attn#0.output/0` | 20×8×256 | float32 | -1.94089 / 2.88109 | -0.027529 / 0.656218 |
| `transformer.decoder.layers.3.self_attn#0.output/1` | 8×20×20 | float32 | 0.0104729 / 0.134819 | 0.0500794 / 0.0172621 |
| `transformer.decoder.layers.3.self_attn#0.Q` | 8×8×20×32 | float32 | -4.19367 / 3.74887 | -0.083396 / 0.996874 |
| `transformer.decoder.layers.3.self_attn#0.K` | 8×8×20×32 | float32 | -3.96869 / 4.33237 | 0.0102866 / 0.995064 |
| `transformer.decoder.layers.3.self_attn#0.V` | 8×8×20×32 | float32 | -2.46563 / 2.70841 | 0.0401563 / 0.713983 |
| `transformer.decoder.layers.3.self_attn#0.finite_masked_logits` | 25600 | float32 | -4.57532 / 4.35821 | -0.112117 / 1.02036 |
| `transformer.decoder.layers.3.self_attn#0.softmax_before_dropout` | 8×8×20×20 | float32 | 0.00106997 / 0.591975 | 0.05 / 0.0426572 |
| `transformer.decoder.layers.3.self_attn#0.head_context_before_dropout` | 8×8×20×32 | float32 | -1.92863 / 2.18531 | 0.0393276 / 0.648398 |
| `transformer.decoder.layers.3.self_attn#0.entropy` | 8×8×20 | float32 | 1.72332 / 2.95148 | 2.7133 / 0.138992 |
| `transformer.decoder.layers.3.dropout1#0.input/0` | 20×8×256 | float32 | -1.94089 / 2.88109 | -0.027529 / 0.656218 |
| `transformer.decoder.layers.3.dropout1#0.output` | 20×8×256 | float32 | -2.15654 / 3.20121 | -0.028812 / 0.691782 |
| `transformer.decoder.layers.3.norm1#0.input/0` | 20×8×256 | float32 | -5.36751 / 5.242 | -0.028812 / 1.2326 |
| `transformer.decoder.layers.3.norm1#0.output` | 20×8×256 | float32 | -4.45713 / 4.3939 | 1.10531e-09 / 0.999997 |
| `transformer.decoder.layers.3.multihead_attn#0.kwargs/query` | 20×8×256 | float32 | -6.21605 / 5.69942 | 0.00363679 / 1.4072 |
| `transformer.decoder.layers.3.multihead_attn#0.kwargs/key` | 34×8×256 | float32 | -4.61874 / 5.09899 | 0.459755 / 1.16148 |
| `transformer.decoder.layers.3.multihead_attn#0.kwargs/value` | 34×8×256 | float32 | -3.62481 / 3.99693 | -0.0002215 / 1.00451 |
| `transformer.decoder.layers.3.multihead_attn#0.output/0` | 20×8×256 | float32 | -1.86569 / 2.1366 | 0.0223678 / 0.562134 |
| `transformer.decoder.layers.3.multihead_attn#0.output/1` | 8×20×34 | float32 | 0.0117305 / 0.1614 | 0.0293353 / 0.0105324 |
| `transformer.decoder.layers.3.multihead_attn#0.Q` | 8×8×20×32 | float32 | -3.82607 / 4.32262 | 0.00777765 / 0.983397 |
| `transformer.decoder.layers.3.multihead_attn#0.K` | 8×8×34×32 | float32 | -4.05024 / 3.5313 | -0.0290963 / 0.916338 |
| `transformer.decoder.layers.3.multihead_attn#0.V` | 8×8×34×32 | float32 | -2.48676 / 2.45785 | 0.010053 / 0.695985 |
| `transformer.decoder.layers.3.multihead_attn#0.finite_masked_logits` | 43520 | float32 | -3.66462 / 3.60905 | -0.0516319 / 0.954655 |
| `transformer.decoder.layers.3.multihead_attn#0.softmax_before_dropout` | 8×8×20×34 | float32 | 0.000528948 / 0.738683 | 0.0294118 / 0.0230371 |
| `transformer.decoder.layers.3.multihead_attn#0.head_context_before_dropout` | 8×8×20×32 | float32 | -1.81945 / 1.87929 | 0.010367 / 0.578803 |
| `transformer.decoder.layers.3.multihead_attn#0.entropy` | 8×8×20 | float32 | 1.42098 / 3.51226 | 3.37424 / 0.235639 |
| `transformer.decoder.layers.3.dropout2#0.input/0` | 20×8×256 | float32 | -1.86569 / 2.1366 | 0.0223678 / 0.562134 |
| `transformer.decoder.layers.3.dropout2#0.output` | 20×8×256 | float32 | -2.07299 / 2.374 | 0.0221308 / 0.592912 |
| `transformer.decoder.layers.3.norm2#0.input/0` | 20×8×256 | float32 | -4.50842 / 4.3939 | 0.0221308 / 1.12989 |
| `transformer.decoder.layers.3.norm2#0.output` | 20×8×256 | float32 | -3.65406 / 3.97969 | 1.07791e-09 / 0.999996 |
| `transformer.decoder.layers.3.linear1#0.input/0` | 20×8×256 | float32 | -3.65406 / 3.97969 | 1.07791e-09 / 0.999996 |
| `transformer.decoder.layers.3.linear1#0.output` | 20×8×1024 | float32 | -2.57655 / 2.64065 | -0.0162239 / 0.623904 |
| `transformer.decoder.layers.3.dropout#0.input/0` | 20×8×1024 | float32 | 0 / 2.64065 | 0.241286 / 0.362484 |
| `transformer.decoder.layers.3.dropout#0.output` | 20×8×1024 | float32 | 0 / 2.93405 | 0.241199 / 0.390356 |
| `transformer.decoder.layers.3.linear2#0.input/0` | 20×8×1024 | float32 | 0 / 2.93405 | 0.241199 / 0.390356 |
| `transformer.decoder.layers.3.linear2#0.output` | 20×8×256 | float32 | -2.11602 / 2.20654 | -0.0447593 / 0.59151 |
| `transformer.decoder.layers.3.dropout3#0.input/0` | 20×8×256 | float32 | -2.11602 / 2.20654 | -0.0447593 / 0.59151 |
| `transformer.decoder.layers.3.dropout3#0.output` | 20×8×256 | float32 | -2.35113 / 2.45171 | -0.0440053 / 0.623421 |
| `transformer.decoder.layers.3.norm3#0.input/0` | 20×8×256 | float32 | -4.31784 / 4.2314 | -0.0440053 / 1.13272 |
| `transformer.decoder.layers.3.norm3#0.output` | 20×8×256 | float32 | -3.70585 / 3.76741 | 6.768e-10 / 0.999996 |
| `transformer.decoder.layers.3#0.input/0` | 20×8×256 | float32 | -4.27672 / 4.00438 | -6.1385e-10 / 0.999996 |
| `transformer.decoder.layers.3#0.input/1` | 34×8×256 | float32 | -3.62481 / 3.99693 | -0.0002215 / 1.00451 |
| `transformer.decoder.layers.3#0.kwargs/pos` | 34×8×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.decoder.layers.3#0.kwargs/query_pos` | 20×8×256 | float32 | -3.2951 / 3.4811 | 0.00363679 / 1.00246 |
| `transformer.decoder.layers.3#0.output` | 20×8×256 | float32 | -3.70585 / 3.76741 | 6.768e-10 / 0.999996 |
| `transformer.decoder.norm#3.input/0` | 20×8×256 | float32 | -3.70585 / 3.76741 | 6.768e-10 / 0.999996 |
| `transformer.decoder.norm#3.output` | 20×8×256 | float32 | -3.65918 / 3.73413 | -0.000176666 / 0.985869 |
| `transformer.decoder.norm#4.input/0` | 20×8×256 | float32 | -3.70585 / 3.76741 | 6.768e-10 / 0.999996 |
| `transformer.decoder.norm#4.output` | 20×8×256 | float32 | -3.65918 / 3.73413 | -0.000176666 / 0.985869 |
| `transformer.decoder#0.input/0` | 20×8×256 | float32 | 0 / 0 | 0 / 0 |
| `transformer.decoder#0.input/1` | 34×8×256 | float32 | -3.62481 / 3.99693 | -0.0002215 / 1.00451 |
| `transformer.decoder#0.kwargs/pos` | 34×8×256 | float32 | -3.15172 / 3.20139 | 0.459976 / 0.566041 |
| `transformer.decoder#0.kwargs/query_pos` | 20×8×256 | float32 | -3.2951 / 3.4811 | 0.00363679 / 1.00246 |
| `transformer.decoder#0.output` | 4×20×8×256 | float32 | -5.69342 / 6.30635 | 8.52072e-05 / 0.986076 |
| `transformer#0.input/0` | 8×256×4×8 | float32 | -4.35335 / 5.22975 | -0.0545026 / 0.660917 |
| `transformer#0.input/2` | 20×256 | float32 | -3.2951 / 3.4811 | 0.00363679 / 1.00246 |
| `transformer#0.input/3` | 1×256×4×8 | float32 | -1 / 1 | 0.486458 / 0.513184 |
| `transformer#0.input/4` | 8×256 | float32 | -2.23639 / 2.08279 | 0.0159106 / 0.574903 |
| `transformer#0.input/5` | 8×256 | float32 | -2.15566 / 2.47709 | -0.00122815 / 0.695709 |
| `transformer#0.input/6` | 2×256 | float32 | -3.15172 / 3.20139 | 0.0362582 / 1.02095 |
| `transformer#0.output` | 4×8×20×256 | float32 | -5.69342 / 6.30635 | 8.52072e-05 / 0.986076 |
| `action_head#0.input/0` | 8×20×256 | float32 | -5.69342 / 6.30635 | 0.00026708 / 0.986273 |
| `action_head#0.output` | 8×20×7 | float32 | -1.20636 / 2.38063 | -0.0664015 / 0.787605 |
| `is_pad_head#0.input/0` | 8×20×256 | float32 | -5.69342 / 6.30635 | 0.00026708 / 0.986273 |
| `is_pad_head#0.output` | 8×20×1 | float32 | -1.22767 / -0.0856468 | -0.788545 / 0.187982 |
| `MODEL#0.input/0` | 8×9 | float32 | -2.28367 / 1.68056 | 0.0934244 / 1.12004 |
| `MODEL#0.input/1` | 8×2×3×128×128 | float32 | -2.01516 / 2.64 | 1.7593 / 1.09254 |
| `MODEL#0.input/3` | 8×20×7 | float32 | -2.76812 / 2.3353 | -0.156451 / 0.688999 |
| `MODEL#0.input/4` | 8×20 | bool | 0 / 1 | 0.11875 / 0.323494 |
| `MODEL#0.output/0` | 8×20×7 | float32 | -1.20636 / 2.38063 | -0.0664015 / 0.787605 |
| `MODEL#0.output/1` | 8×20×1 | float32 | -1.22767 / -0.0856468 | -0.788545 / 0.187982 |
| `MODEL#0.output/2/0` | 8×32 | float32 | -0.0542526 / 0.0412637 | -0.00172354 / 0.0185459 |
| `MODEL#0.output/2/1` | 8×32 | float32 | -0.0539499 / 0.0650123 | -0.00133862 / 0.0209684 |

## 5. 其余时刻与索引边界

完整JSONL另有L2、前8个元素及非有限值计数。推理context包括0号t=0/30/44，11/75号各t=0/30/44/50/70/88。主文列出0/11/75的阶段差异；其余逐层统计按context查询，不把15份完整调用表重复打印。

Functional算子（flatten/concat、残差加法、ReLU、reshape、softmax、重参数化、损失）按主文公式关联相邻module输入/输出；attention投影/softmax由额外detached重算记录。未逐元素保存全部大激活、每次dropout mask与物理子步历史，不能把本索引解释为历史实验的完整内存快照。
