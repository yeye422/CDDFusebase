# SCFR-J P1 冻结特征成图头验证

P0 的标量增益只能放大已有空间响应。本实验使用同一 SCFR-J checkpoint 和同一冻结特征比较两种完整卷积读出更新。

| 实验 | 可训练卷积核 | 权重数 |
| --- | --- | ---: |
| Head-All | 光学、中央上下文、SAR | 864 |
| Head-Side | 光学、SAR | 576 |

冻结 Encoder、LWPD、融合器、原 Decoder 主干及 CFR。两组共享每个 microbatch 的冻结特征，均使用原 V2-H 强度、梯度和互补关系监督。沿用 SCFR-J 的学习率，中央核为 `2e-5`、两路源核为 `1e-4`，使用新建 AdamW，权重衰减 `1e-4`、裁剪上限 1.0。原训练池按种子 43 固定抽取 800 对，增强种子沿用 42。每组 batch size 2、累积 4 次、训练 100 次更新，BF16 前向和 FP32 损失。训练完成后逐张量检查冻结状态，并保存各组的成图头增量所需权重、父 checkpoint 哈希和子集清单。

## Windows CMD

在 `D:\#imageInfusion\CDDFuse` 逐条运行。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" run_e2_scfr_j_p1.py --mode train --device cuda
```

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" run_e2_scfr_j_p1.py --mode evaluate --device cuda
```

训练输出为 `models/e2_scfr_j_p1_v1/seed42`，评测输出为 `test_result/e2_scfr_j_p1_v1/val200_20261204`。可用 `--output-dir` 指定唯一结果目录，评测时用 `--from-run` 指定对应的训练输出。正式结果自动登记。

## 判断依据

- 固定 val200 复用 SCFR-J 的逐景基线，输出 14 项正式指标、分源指标、逐景变化和配对 95% 区间。MS-SSIM 另按原 E2-E16 有效覆盖计算。
- `readout_diagnostics.csv` 记录三路 Logit RMS、实际成图扰动和 V2-H 各项损失变化。训练元数据给出新卷积核相对初始核的最小二乘缩放量，以及扣除该缩放后剩余的卷积核变化比例，用于检验是否改变了读取方向。
- 若 Head-All 或 Head-Side 改善结构且保持 SCFR-J 的降伪影和分源保真，再结合配对区间判断读出潜力。`acceptance.json` 同时给出此前更大规模候选的阶段目标作为参考。若损失下降且结构与保真折中仍无实质收益，本轮冻结特征读出诊断即可结束。
