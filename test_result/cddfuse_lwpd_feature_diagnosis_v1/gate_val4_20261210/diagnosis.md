# LWPD-E2 特征分解诊断

QXS-SAROPT 固定 val64 中的 4 景，配对使用两组第 16 轮权重。数值为逐景均值 ± 总体标准差，括号内为有效景数。

| 位置 | 指标 | CDDFuse | LWPD-E2 | 配对差值（E2 − CDDFuse） |
| --- | --- | ---: | ---: | ---: |
| optical | optical_sar_rms_ratio | 1.1716 ± 0.0737 (4) | 1.0072 ± 0.148 (4) | -0.1644 ± 0.201 (4) |
| optical | cosine | 0.5016 ± 0.0733 (4) | 0.27532 ± 0.0467 (4) | -0.22627 ± 0.0724 (4) |
| sar | optical_sar_rms_ratio | 1.1716 ± 0.0737 (4) | 1.0072 ± 0.148 (4) | -0.1644 ± 0.201 (4) |
| sar | cosine | 0.5016 ± 0.0733 (4) | 0.27532 ± 0.0467 (4) | -0.22627 ± 0.0724 (4) |
| optical/LH | energy_retention | — | 0.58537 ± 0.0828 (4) | — |
| optical/HL | energy_retention | — | 0.57153 ± 0.0919 (4) | — |
| optical/HH | energy_retention | — | 0.59123 ± 0.0982 (4) | — |
| optical/HF_total | energy_retention | — | 0.58037 ± 0.0881 (4) | — |
| sar/LH | energy_retention | — | 0.85062 ± 0.0218 (4) | — |
| sar/HL | energy_retention | — | 0.86078 ± 0.0269 (4) | — |
| sar/HH | energy_retention | — | 0.88588 ± 0.0333 (4) | — |
| sar/HF_total | energy_retention | — | 0.85869 ± 0.0253 (4) | — |
| optical/Base | rms | 0.56311 ± 0.0249 (4) | 0.29591 ± 0.0272 (4) | -0.2672 ± 0.0157 (4) |
| optical/Base | pearson | 0.24778 ± 0.19 (4) | 0.26489 ± 0.0406 (4) | 0.017106 ± 0.154 (4) |
| optical/Base | detail_base_rms_ratio | 0.1628 ± 0.00811 (4) | 0.093762 ± 0.0708 (4) | -0.069036 ± 0.0698 (4) |
| optical/Base | additive_relative_error | 0.9202 ± 0.271 (4) | 0.040243 ± 0.0121 (4) | -0.87996 ± 0.261 (4) |
| optical/Base | haar_inverse_relative_error | — | 6.1145e-08 ± 6.69e-10 (4) | — |
| optical/Detail | rms | 0.091614 ± 0.00528 (4) | 0.026148 ± 0.0175 (4) | -0.065465 ± 0.021 (4) |
| optical/Detail | pearson | 0.65588 ± 0.0596 (4) | 0.015452 ± 0.0132 (4) | -0.64043 ± 0.0694 (4) |
| optical/Detail | detail_base_rms_ratio | 0.1628 ± 0.00811 (4) | 0.093762 ± 0.0708 (4) | -0.069036 ± 0.0698 (4) |
| optical/Detail | additive_relative_error | 0.9202 ± 0.271 (4) | 0.040243 ± 0.0121 (4) | -0.87996 ± 0.261 (4) |
| optical/Detail | haar_inverse_relative_error | — | 6.1145e-08 ± 6.69e-10 (4) | — |
| sar/Base | rms | 0.54997 ± 0.0616 (4) | 0.30639 ± 0.0629 (4) | -0.24357 ± 0.00178 (4) |
| sar/Base | pearson | 0.24778 ± 0.19 (4) | 0.26489 ± 0.0406 (4) | 0.017106 ± 0.154 (4) |
| sar/Base | detail_base_rms_ratio | 0.18696 ± 0.0189 (4) | 0.21354 ± 0.0645 (4) | 0.026577 ± 0.0829 (4) |
| sar/Base | additive_relative_error | 1.2905 ± 0.103 (4) | 0.035977 ± 0.0159 (4) | -1.2545 ± 0.0878 (4) |
| sar/Base | haar_inverse_relative_error | — | 6.1149e-08 ± 6.8e-10 (4) | — |
| sar/Detail | rms | 0.10169 ± 0.00307 (4) | 0.069118 ± 0.0324 (4) | -0.032577 ± 0.0318 (4) |
| sar/Detail | pearson | 0.65588 ± 0.0596 (4) | 0.015452 ± 0.0132 (4) | -0.64043 ± 0.0694 (4) |
| sar/Detail | detail_base_rms_ratio | 0.18696 ± 0.0189 (4) | 0.21354 ± 0.0645 (4) | 0.026577 ± 0.0829 (4) |
| sar/Detail | additive_relative_error | 1.2905 ± 0.103 (4) | 0.035977 ± 0.0159 (4) | -1.2545 ± 0.0878 (4) |
| sar/Detail | haar_inverse_relative_error | — | 6.1149e-08 ± 6.8e-10 (4) | — |
| BaseFuse_input | source_sum_l2_ratio | 0.79448 ± 0.0566 (4) | 0.80215 ± 0.0136 (4) | 0.0076709 ± 0.0441 (4) |
| BaseFuse_input | effective_channel_fraction | 0.51801 ± 0.112 (4) | 0.43939 ± 0.0221 (4) | -0.07862 ± 0.123 (4) |
| BaseFuse_output | output_input_rms_ratio | 0.99596 ± 0.027 (4) | 1.1131 ± 0.0583 (4) | 0.11713 ± 0.0344 (4) |
| BaseFuse_output | effective_channel_fraction | 0.52422 ± 0.104 (4) | 0.4378 ± 0.0354 (4) | -0.086417 ± 0.102 (4) |
| BaseFuse_output | spatial_rms_pearson | 0.96231 ± 0.0297 (4) | 0.90807 ± 0.0984 (4) | -0.054241 ± 0.116 (4) |
| DetailFuse_input | source_sum_l2_ratio | 0.91212 ± 0.0166 (4) | 0.80827 ± 0.0879 (4) | -0.10384 ± 0.103 (4) |
| DetailFuse_input | effective_channel_fraction | 0.5382 ± 0.0323 (4) | 0.85881 ± 0.0421 (4) | 0.32061 ± 0.052 (4) |
| DetailFuse_output | output_input_rms_ratio | 0.65812 ± 0.0203 (4) | 1.2381 ± 0.359 (4) | 0.57997 ± 0.379 (4) |
| DetailFuse_output | effective_channel_fraction | 0.37635 ± 0.084 (4) | 0.73527 ± 0.0688 (4) | 0.35891 ± 0.0407 (4) |
| DetailFuse_output | spatial_rms_pearson | 0.8848 ± 0.101 (4) | 0.89739 ± 0.0439 (4) | 0.012593 ± 0.0596 (4) |
| Decoder_concat | effective_channel_fraction | 0.2715 ± 0.0543 (4) | 0.23103 ± 0.0193 (4) | -0.040468 ± 0.0535 (4) |
| Decoder_reduce_channel | effective_channel_fraction | 0.48266 ± 0.0397 (4) | 0.47955 ± 0.0723 (4) | -0.0031086 ± 0.0586 (4) |
| optical | mae | — | 0.00024803 ± 0.000184 (4) | — |
| optical | rms | — | 0.00048276 ± 0.00025 (4) | — |
| sar | mae | — | 0.0001531 ± 9.39e-05 (4) | — |
| sar | rms | — | 0.00020958 ± 0.000114 (4) | — |

先对照编码特征的光学/SAR RMS 比，再比较各方向高频能量保留率。保留率按景计算，HF_total 先汇总该景三个方向的能量。Base/Detail 的相关性和叠加偏差描述特征组织。原版 CDDFuse 的两支输出没有加性重构约束。

DetailFuse 输入的 source_sum_l2_ratio 越小，两个来源叠加时的抵消越明显。输出/输入 RMS 比、有效通道比例及空间 RMS 图的 Pearson 系数描述融合前后的响应变化。这些统计无法单独确定语义信息损失。

若运行了指定景，门控干预按 G′ = G + 0.1(1 − G) 分别放宽两种模态的高频门控。差分图对两种干预使用共同尺度，逐景 CSV 保留浮点输出的绝对变化。

## 冻结 LWPD-E2 的单模态门控干预

整图指标使用仓库统一评测协议。两种强边缘分数分别对各自源图的正梯度取最高约一成，评估同一位置上融合图的梯度幅值与方向传递质量。边缘统计只纳入 SAR 的 3×3 邻域均非零的位置，两种源图的边缘掩码允许重叠。每个指标使用三种输出都有有限值的共同场景。

| 指标 | 未干预均值 | 光学门控 Δ | SAR 门控 Δ | 共同景数 |
| --- | ---: | ---: | ---: | ---: |
| PSNR | 13.4145 | -0.000844224 | -0.00153638 | 4 |
| Qabf | 0.805808 | +7.03092e-05 | -4.97905e-05 | 4 |
| Nabf | 0.0204919 | +0.000381566 | +0.000206121 | 4 |
| SSIM | 0.529052 | +2.77119e-05 | -8.19103e-05 | 4 |
| FMI | 0.586695 | +0.000129524 | +0.000509364 | 4 |
| optical_strong_edge_quality | 0.439289 | +0.000671529 | -0.000138406 | 4 |
| sar_strong_edge_quality | 0.766105 | -0.000751578 | +0.000106512 | 4 |

Δ 为干预后减去同一景的未干预结果。相同门控步长可产生不同的特征扰动，逐景 gate_intervention.csv 同时记录实际注入的 Detail RMS。Nabf 的变化反映伪影指标变化，具体结构或斑点需对照源图与差分图。
