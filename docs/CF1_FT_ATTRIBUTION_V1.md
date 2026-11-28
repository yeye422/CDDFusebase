# CF1 微调成图与训练目标诊断

RJRF-B 方向在 V2 第 2 轮结束。V1 的替换式初始化经过 500 次有效暖身更新后，SAR MI 和 VIF 仍分别回撤 21.09% 和 15.87%。V2 的初始成图严格继承 CF1，两个训练组使用相同的有效更新数。第 2 轮 V2 相对 CF1-FT 的 SCD、FMI 和 NAB/F 分别变化 −0.04679、−1.55% 和 +0.00569，综合筛选未通过。后续仅执行以下两项归因。训练目标限制仍是待检验假设。

## 1. CF1-FT 的四组成图替换

使用 CF1-E04 和 CF1-FT-E02，在 QXS-SAROPT `val200`（`offset=200`）共享一次冻结 Encoder/LWPD 编码。各模型用自己的 Base Fusion、Decoder 和原位成图头恢复裁剪前图像域分量。冻结的 Detail Fusion 通过各自的 Base 接收条件。

| 组别 | 图像域 Base | 图像域 Detail |
| --- | --- | --- |
| A | CF1-E04 | CF1-E04 |
| B | CF1-FT-E02 | CF1-E04 |
| C | CF1-E04 | CF1-FT-E02 |
| D | CF1-FT-E02 | CF1-FT-E02 |

采用 `reference_v2_candidate_with_paper_fmi` 和 `clamp_then_uint8`。复用已归档的 A、D 逐景总指标和分源指标，核查权重、评价源代码、清单与顺序，并复算首景核对。B、C 使用同一评价器。`path_effects.csv` 保留各条路径上的指标差值和四角交互项 `D−B−C+A`，逐指标采用四组共同有限场景及 95% 配对 bootstrap 区间。`coverage.json` 另外锁定 A 组的有效场景，`screening.json` 按原综合门槛判定单路径与联合替换。

判断 SAR MI 回撤或增长时结合 `A→B`、`A→C` 与两条互补对照 `C→D`、`B→D`。判断 NAB/F 时同时查看交互项、各组裁剪比例、原位光学和 SAR 增益变化，以及由增益变化乘以源残差得到的两路 Detail 变化 RMS。归因限于这对 checkpoint 的成图分量替换。

## 2. 原融合损失与光学结构梯度

在同一验证清单的第 201–216 景使用完整图像，分别对 CF1-E04 和 CF1-FT-E02 计算梯度。参数范围与 CF1-FT 一致，包括 Base Fusion、Decoder 和 CF1 成图头。原融合损失沿用裁剪前成图、原 SAR 掩码与原 Sobel 权重。光学探针在裁剪后的连续成图上计算原尺度、2 倍和 4 倍平均池化三个尺度的 `1−SSIM`，三个尺度等权。它用于诊断，正式评价仍保持原口径。

`gradients.csv` 保存全组和各模块的梯度范数、内积与余弦。`virtual_steps.csv` 保存两种幅度的原融合损失下降方向（CF1-FT 各组学习率的 0.25 倍、1 倍），以及与 1 倍融合步等参数范数的光学探针对照步。所有虚拟步从同一原权重出发，使用原始梯度，预条件和优化器历史均不参与计算。记录原损失、光学探针、一阶预测、量化后的光学 SSIM / MS-SSIM 和图像变化 RMS。复算结束后核对原模型参数和缓冲区完全一致。

结合各景余弦符号、方向的一阶预测和实际变化进行判读。如果原融合损失稳定下降、光学探针稳定恶化，而等范数光学对照方向可改善成图，则支持当前参数附近存在目标冲突。若冲突弱或变化小，再结合图像变化 RMS 和模块梯度检查传递。单步、单场景结果用于工程核对。

## Windows CMD

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
set "CF1_PYTHON=D:\anaconda\envs\lightglue_env\python.exe"
"%CF1_PYTHON%" -u run_cf1_ft_attribution.py paths --device cuda
"%CF1_PYTHON%" -u run_cf1_ft_attribution.py gradient --device cuda
```

任一命令可追加 `--smoke` 做单景检查。正式输出分别位于 `test_result/e2_cf1_ft_attribution_v1/val200/offset200/paths` 和 `test_result/e2_cf1_ft_attribution_v1/val16/offset200/gradient`。保存结果后登记独立比较组并刷新实验索引。相同协议重跑可复用结果补做登记。
