# LWPD-E2 特征分解诊断

QXS-SAROPT 固定 val64 中的 64 景，配对使用两组第 16 轮权重。数值为逐景均值 ± 总体标准差，括号内为有效景数。

| 位置 | 指标 | CDDFuse | LWPD-E2 | 配对差值（E2 − CDDFuse） |
| --- | --- | ---: | ---: | ---: |
| optical | optical_sar_rms_ratio | 1.3467 ± 0.166 (64) | 1.1143 ± 0.128 (64) | -0.23241 ± 0.173 (64) |
| optical | cosine | 0.45886 ± 0.111 (64) | 0.20881 ± 0.139 (64) | -0.25005 ± 0.0631 (64) |
| sar | optical_sar_rms_ratio | 1.3467 ± 0.166 (64) | 1.1143 ± 0.128 (64) | -0.23241 ± 0.173 (64) |
| sar | cosine | 0.45886 ± 0.111 (64) | 0.20881 ± 0.139 (64) | -0.25005 ± 0.0631 (64) |
| optical/LH | energy_retention | — | 0.5511 ± 0.0512 (64) | — |
| optical/HL | energy_retention | — | 0.5495 ± 0.0502 (64) | — |
| optical/HH | energy_retention | — | 0.56053 ± 0.0669 (64) | — |
| optical/HF_total | energy_retention | — | 0.55164 ± 0.0509 (64) | — |
| sar/LH | energy_retention | — | 0.85578 ± 0.0128 (64) | — |
| sar/HL | energy_retention | — | 0.86552 ± 0.016 (64) | — |
| sar/HH | energy_retention | — | 0.89218 ± 0.0193 (64) | — |
| sar/HF_total | energy_retention | — | 0.86387 ± 0.015 (64) | — |
| optical/Base | rms | 0.56326 ± 0.0399 (64) | 0.29989 ± 0.0383 (64) | -0.26338 ± 0.0228 (64) |
| optical/Base | pearson | 0.17071 ± 0.199 (64) | 0.20463 ± 0.149 (64) | 0.033923 ± 0.0731 (64) |
| optical/Base | detail_base_rms_ratio | 0.16641 ± 0.00588 (64) | 0.09056 ± 0.0665 (64) | -0.075853 ± 0.0629 (64) |
| optical/Base | additive_relative_error | 0.9057 ± 0.287 (64) | 0.047173 ± 0.0222 (64) | -0.85853 ± 0.267 (64) |
| optical/Base | haar_inverse_relative_error | — | 6.0812e-08 ± 8.94e-10 (64) | — |
| optical/Detail | rms | 0.093551 ± 0.00469 (64) | 0.024853 ± 0.0153 (64) | -0.068699 ± 0.0192 (64) |
| optical/Detail | pearson | 0.61411 ± 0.0857 (64) | 0.0028857 ± 0.00829 (64) | -0.61122 ± 0.085 (64) |
| optical/Detail | detail_base_rms_ratio | 0.16641 ± 0.00588 (64) | 0.09056 ± 0.0665 (64) | -0.075853 ± 0.0629 (64) |
| optical/Detail | additive_relative_error | 0.9057 ± 0.287 (64) | 0.047173 ± 0.0222 (64) | -0.85853 ± 0.267 (64) |
| optical/Detail | haar_inverse_relative_error | — | 6.0812e-08 ± 8.94e-10 (64) | — |
| sar/Base | rms | 0.58272 ± 0.0529 (64) | 0.27169 ± 0.0435 (64) | -0.31102 ± 0.0392 (64) |
| sar/Base | pearson | 0.17071 ± 0.199 (64) | 0.20463 ± 0.149 (64) | 0.033923 ± 0.0731 (64) |
| sar/Base | detail_base_rms_ratio | 0.17423 ± 0.0157 (64) | 0.27175 ± 0.0401 (64) | 0.097523 ± 0.0548 (64) |
| sar/Base | additive_relative_error | 1.7083 ± 0.225 (64) | 0.038426 ± 0.00795 (64) | -1.6699 ± 0.222 (64) |
| sar/Base | haar_inverse_relative_error | — | 6.0244e-08 ± 4.8e-10 (64) | — |
| sar/Detail | rms | 0.10071 ± 0.00178 (64) | 0.074685 ± 0.019 (64) | -0.026022 ± 0.0186 (64) |
| sar/Detail | pearson | 0.61411 ± 0.0857 (64) | 0.0028857 ± 0.00829 (64) | -0.61122 ± 0.085 (64) |
| sar/Detail | detail_base_rms_ratio | 0.17423 ± 0.0157 (64) | 0.27175 ± 0.0401 (64) | 0.097523 ± 0.0548 (64) |
| sar/Detail | additive_relative_error | 1.7083 ± 0.225 (64) | 0.038426 ± 0.00795 (64) | -1.6699 ± 0.222 (64) |
| sar/Detail | haar_inverse_relative_error | — | 6.0244e-08 ± 4.8e-10 (64) | — |
| BaseFuse_input | source_sum_l2_ratio | 0.76871 ± 0.0631 (64) | 0.78127 ± 0.0466 (64) | 0.012562 ± 0.0222 (64) |
| BaseFuse_input | effective_channel_fraction | 0.58721 ± 0.0629 (64) | 0.44941 ± 0.0242 (64) | -0.1378 ± 0.0715 (64) |
| BaseFuse_output | output_input_rms_ratio | 0.99693 ± 0.0166 (64) | 1.124 ± 0.0577 (64) | 0.12704 ± 0.0598 (64) |
| BaseFuse_output | effective_channel_fraction | 0.56534 ± 0.0538 (64) | 0.46327 ± 0.0298 (64) | -0.10206 ± 0.0588 (64) |
| BaseFuse_output | spatial_rms_pearson | 0.96204 ± 0.0175 (64) | 0.95522 ± 0.0408 (64) | -0.0068191 ± 0.0432 (64) |
| DetailFuse_input | source_sum_l2_ratio | 0.89981 ± 0.0242 (64) | 0.81492 ± 0.0756 (64) | -0.084896 ± 0.0974 (64) |
| DetailFuse_input | effective_channel_fraction | 0.56262 ± 0.0391 (64) | 0.84576 ± 0.0335 (64) | 0.28314 ± 0.0298 (64) |
| DetailFuse_output | output_input_rms_ratio | 0.67146 ± 0.0137 (64) | 1.1159 ± 0.159 (64) | 0.4444 ± 0.171 (64) |
| DetailFuse_output | effective_channel_fraction | 0.37222 ± 0.0528 (64) | 0.75084 ± 0.0387 (64) | 0.37862 ± 0.0292 (64) |
| DetailFuse_output | spatial_rms_pearson | 0.90384 ± 0.0504 (64) | 0.90591 ± 0.0253 (64) | 0.0020675 ± 0.0552 (64) |
| Decoder_concat | effective_channel_fraction | 0.29286 ± 0.028 (64) | 0.24656 ± 0.0162 (64) | -0.046296 ± 0.0311 (64) |
| Decoder_reduce_channel | effective_channel_fraction | 0.46288 ± 0.0317 (64) | 0.50963 ± 0.0351 (64) | 0.046753 ± 0.0315 (64) |

先对照编码特征的光学/SAR RMS 比，再比较各方向高频能量保留率。保留率按景计算，HF_total 先汇总该景三个方向的能量。Base/Detail 的相关性和叠加偏差描述特征组织。原版 CDDFuse 的两支输出没有加性重构约束。

DetailFuse 输入的 source_sum_l2_ratio 越小，两个来源叠加时的抵消越明显。输出/输入 RMS 比、有效通道比例及空间 RMS 图的 Pearson 系数描述融合前后的响应变化。这些统计无法单独确定语义信息损失。

若运行了指定景，门控干预按 G′ = G + 0.1(1 − G) 分别放宽两种模态的高频门控。差分图对两种干预使用共同尺度，逐景 CSV 保留浮点输出的绝对变化。
