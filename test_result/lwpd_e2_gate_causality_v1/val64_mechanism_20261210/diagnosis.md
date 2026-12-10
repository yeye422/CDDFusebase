# LWPD-E2 光学高频门控因果诊断

固定 val64 中的 64 景。实验阶段为 `mechanism`。
所有干预使用同一个冻结检查点。Self-only 和 Cross-only 分别将另一路光学 logit 置零，沿用门控下限，SAR 门控与两个 Base 分支保持原值。Cross 分支同时读入光学与 SAR 上下文，消融反映该分支的净作用。

强边缘以源图正梯度的 P90 定义，要求 SAR 的 3×3 邻域非零。Haar 单元只纳入完整有效支撑，只要覆盖一个强边缘像素即归入强边缘组。分解的方向一致性度量同通道的原始与门控后 LH/HL/HH 向量。

## input_bands

| 分组 | 指标 | 均值 | 中位数 | P10 | P90 | 景数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| optical | hf_fraction | 0.019637 | 0.0041412 | 0.0027094 | 0.059474 | 64 |
| optical | haar_inverse_error | 6.0812e-08 | 6.0631e-08 | 6.0222e-08 | 6.2028e-08 | 64 |
| optical | base_raw_ll_spatial_pearson | 0.9993 | 0.99949 | 0.99842 | 0.99995 | 64 |
| sar | hf_fraction | 0.082251 | 0.091801 | 0.050686 | 0.098607 | 64 |
| sar | haar_inverse_error | 6.0244e-08 | 6.0076e-08 | 5.9778e-08 | 6.0884e-08 | 64 |
| sar | base_raw_ll_spatial_pearson | 0.99987 | 0.99989 | 0.99978 | 0.99993 | 64 |

## decomposition

| 分组 | 指标 | 均值 | 中位数 | P10 | P90 | 景数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E0/optical | detail_rms | 0.024853 | 0.014496 | 0.01298 | 0.049188 | 64 |
| E0/optical | hf_retention | 0.55164 | 0.53578 | 0.49262 | 0.63089 | 64 |
| E0/optical | strong_hf_retention | 0.51363 | 0.49021 | 0.45887 | 0.61634 | 64 |
| E0/optical | other_valid_hf_retention | 0.51742 | 0.47582 | 0.44646 | 0.63807 | 64 |
| E0/sar | detail_rms | 0.074685 | 0.080963 | 0.047897 | 0.094674 | 64 |
| E0/sar | hf_retention | 0.86387 | 0.86941 | 0.84164 | 0.87926 | 64 |
| E0/sar | strong_hf_retention | 0.87521 | 0.881 | 0.85253 | 0.88768 | 64 |
| E0/sar | other_valid_hf_retention | 0.85748 | 0.86415 | 0.83264 | 0.87622 | 64 |
| self_only/optical | detail_rms | 0.029131 | 0.017871 | 0.01552 | 0.057315 | 64 |
| self_only/optical | hf_retention | 0.77841 | 0.7784 | 0.77666 | 0.78027 | 64 |
| self_only/optical | strong_hf_retention | 0.77683 | 0.77667 | 0.77534 | 0.77814 | 64 |
| self_only/optical | other_valid_hf_retention | 0.77693 | 0.77656 | 0.7744 | 0.78013 | 64 |
| self_only/sar | detail_rms | 0.074685 | 0.080963 | 0.047897 | 0.094674 | 64 |
| self_only/sar | hf_retention | 0.86387 | 0.86941 | 0.84164 | 0.87926 | 64 |
| self_only/sar | strong_hf_retention | 0.87521 | 0.881 | 0.85253 | 0.88768 | 64 |
| self_only/sar | other_valid_hf_retention | 0.85748 | 0.86415 | 0.83264 | 0.87622 | 64 |
| cross_only/optical | detail_rms | 0.01527 | 0.0098072 | 0.0085758 | 0.028513 | 64 |
| cross_only/optical | hf_retention | 0.22356 | 0.23198 | 0.19561 | 0.23982 | 64 |
| cross_only/optical | strong_hf_retention | 0.23068 | 0.24197 | 0.18472 | 0.26392 | 64 |
| cross_only/optical | other_valid_hf_retention | 0.22691 | 0.23387 | 0.20164 | 0.24272 | 64 |
| cross_only/sar | detail_rms | 0.074685 | 0.080963 | 0.047897 | 0.094674 | 64 |
| cross_only/sar | hf_retention | 0.86387 | 0.86941 | 0.84164 | 0.87926 | 64 |
| cross_only/sar | strong_hf_retention | 0.87521 | 0.881 | 0.85253 | 0.88768 | 64 |
| cross_only/sar | other_valid_hf_retention | 0.85748 | 0.86415 | 0.83264 | 0.87622 | 64 |

## fusion_deltas

| 分组 | 指标 | 均值 | 中位数 | P10 | P90 | 景数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| self_only | PSNR | -0.0041657 | 0.0014329 | -0.024638 | 0.0050421 | 64 |
| self_only | SSIM | 0.00052541 | 0.00049555 | -0.00054656 | 0.0012705 | 64 |
| self_only | Qabf | -0.0022815 | -0.0011412 | -0.0059426 | -0.00043567 | 64 |
| self_only | Nabf | 0.0071637 | 0.0017694 | 0.00033954 | 0.019734 | 64 |
| self_only | FMI | -0.0019403 | -0.0021471 | -0.012344 | 0.011758 | 64 |
| self_only | optical_strong_edge_quality | 0.0054993 | 0.00057314 | 1.1933e-05 | 0.018878 | 64 |
| self_only | sar_strong_edge_quality | -0.0083473 | -0.00020171 | -0.027097 | -4.354e-05 | 64 |
| cross_only | PSNR | 0.0098374 | 0.0013405 | -0.0013143 | 0.033236 | 64 |
| cross_only | SSIM | -0.00089445 | -2.6149e-05 | -0.0028316 | 5.5024e-05 | 64 |
| cross_only | Qabf | -0.0033125 | -1.9931e-05 | -0.012582 | 0.00033394 | 64 |
| cross_only | Nabf | -0.0066037 | -0.00054088 | -0.023734 | -3.5373e-05 | 64 |
| cross_only | FMI | -0.00086508 | 0.00039645 | -0.017688 | 0.012768 | 64 |
| cross_only | optical_strong_edge_quality | -0.0076864 | -0.00025679 | -0.023037 | 9.1129e-05 | 64 |
| cross_only | sar_strong_edge_quality | 0.0034518 | 4.5158e-05 | 1.274e-06 | 0.011408 | 64 |

终图采用 paper 口径在模型灰度输出上评分。配对差值以 E0 为基准，每个指标在本阶段各组均有有限值的场景上比较。边缘能量和特征方向是结构代理，需与输出边缘质量一起判断。
