# DPCA 分源指标诊断

对原 DPCA 的九组和固定 `val200`（`offset=200`）拆解光学与 SAR 各自的 MI、VIF、SSIM、MS-SSIM、CC、SCD。原 DPCA 仅保存逐景总分，因此本诊断复用 CF1-E04、DCFD-V1-E04 和原 FP32 成图代码重建同一灰度图。每景共享一次冻结前端、教师和学生各解码一次。评价沿用 `clamp_then_uint8` 和 `reference_v2_candidate_with_paper_fmi`。

逐景将两源 MI、SCD 相加，将两源 VIF、SSIM、MS-SSIM、CC 取均值，并与原 DPCA 归档对照。检查同时覆盖数值和非有限值位置。新增 MI 敏感性诊断用 `[0,256)` 上的 32、64、128 个等宽分箱计算两路和总 MI。正式 MI 继续使用 256 个分箱，单位为 bit，整图计算，无 SAR 有效区掩码。FMI 评价口径保持原样。

## Windows CMD

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
"D:\anaconda\envs\lightglue_env\python.exe" -u run_dpca_sourcewise.py smoke --device cuda
"D:\anaconda\envs\lightglue_env\python.exe" -u run_dpca_sourcewise.py val200 --device cuda
```

`smoke` 核对一景的九组结果。`val200` 在 `test_result/e2_dpca_sourcewise_v1/val200/offset200` 保存完整输出，再登记独立比较组并刷新索引。相同来源下重复命令可复用已保存结果补刷索引。

| 文件 | 内容 |
| --- | --- |
| 各组 `sourcewise_metrics.csv` | 逐景 12 项分源指标、正式总 MI，以及三个粗分箱下的分源和总 MI |
| `paired_sourcewise.csv` | 各候选相对 CF1 的逐场景配对差、95% bootstrap 区间、共同有效景数和基线为正时的相对变化 |
| `coverage.json` | 每项指标的九组共同有限景数、原 MS-SSIM 共同有效场景，以及各组光学侧、SAR 侧或双侧无效的场景 |
| `archive_parity.json`、`run_metadata.json` | 逐景聚合检查的最大有限误差、DPCA 归档分数及模型权重和清单的 SHA-256 |

分源比较逐指标使用九组共同有限场景。归因原总 MS-SSIM 变化时，读取 `official_ms_ssim_common` 两行，使用同一批原总指标有效景，两侧变化的均值可还原原总指标变化。分析 MI 时对照 `MI_O`、`MI_S` 的 bit 差值与各分箱总 MI 的回撤。若粗分箱回撤变小，说明该 MI 结果受灰度分箱粒度影响，具体解释仍需结合分源 VIF 与 DPCA 原有 FMI。

先用这批结果确定信息回撤偏向哪一源，再判断 RJRF 应作用于 Base、Detail 或联合重建。
