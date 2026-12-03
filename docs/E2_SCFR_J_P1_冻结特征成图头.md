# SCFR-J P1 冻结特征成图头验证

P0 的标量增益只能放大已有空间响应。本实验使用同一 SCFR-J checkpoint 和同一冻结特征比较两种完整卷积读出更新。

| 实验 | 可训练卷积核 | 权重数 |
| --- | --- | ---: |
| Head-All | 光学、中央上下文、SAR | 864 |
| Head-Side | 光学、SAR | 576 |

冻结 Encoder、LWPD、融合器、原 Decoder 主干及 CFR。两组共享每个 microbatch 的冻结特征，均使用原 V2-H 强度、梯度和互补关系监督。沿用 SCFR-J 的学习率，中央核为 `2e-5`、两路源核为 `1e-4`，使用新建 AdamW，权重衰减 `1e-4`、裁剪上限 1.0。按 SCFR-J 原训练顺序取前 800 对，先复核全序列哈希，增强种子沿用 42。每组 batch size 2、累积 4 次、训练 100 次更新，BF16 前向和 FP32 损失。训练完成后逐张量检查冻结状态，并保存各组的成图头增量所需权重、父 checkpoint 哈希和子集清单。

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

- 直接在固定 val200 复用 SCFR-J 的逐景基线，输出 14 项正式指标、分源指标、逐景变化和配对 95% 区间。验收的 MS-SSIM 固定在原 E2-E16 和 SCFR-J 均有效的场景，候选须保持该覆盖。
- `readout_diagnostics.csv` 记录三路 Logit RMS、实际成图扰动和 V2-H 各项损失变化。训练元数据给出新卷积核相对初始核的最小二乘缩放量，以及扣除该缩放后剩余的卷积核变化比例，用于检验是否改变了读取方向。
- `acceptance.json` 检查 MI ≥ 4.52、FMI ≥ 0.730、VIF ≥ 0.410、Qabf ≥ 0.820、Nabf ≤ 0.020 和 SCD ≥ 1.50。CC、SSIM、MS-SSIM、PSNR 的目标分别为 0.57209、0.53522、0.59113、13.93092 dB。至少两项达到绝对目标且其增益的 95% 配对区间下界大于零，其中至少一项是 CC 或 MS-SSIM。光学 MI 与 VIF 均要求配对均值保持在 SCFR-J 水平或以上，并一并报告配对区间。
- `decision.json` 给出路线。Head-Side 通过时继续分源共享读出；仅 Head-All 通过时转向整体联合成图；两组均未通过时结束当前 SCFR 残差式重建。验证总损失显著下降而质量指标显著恶化会单独标记，供解释本轮结果。
