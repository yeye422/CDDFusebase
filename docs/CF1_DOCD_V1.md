# CF1 双目标协同下降（DOCD）首轮筛选

本实验验证已观察到的局部梯度冲突能否通过改变更新方向干预。候选从 CF1-E04 初始化，模型结构和可训练参数范围与 CF1-FT 相同。Encoder、LWPD、Detail Fusion 参数冻结。Detail Fusion 对 Base 输入保持可微。对照复用已有 CF1-FT 的同轮权重和评价归档。

## 更新规则

- `L_F` 使用 CF1 原融合损失、裁剪前成图、原 SAR 有效掩码和原 Sobel 权重。
- `L_O` 复用归因实验的光学探针，在裁剪后的连续成图上计算原尺度、2 倍及 4 倍平均池化的 `1−SSIM`，三者等权。
- 每次更新先分别累积两个目标的四个 micro-batch 梯度，去除 AMP 缩放后，在全部可训练参数上构造一个归一化角平分方向，再将其范数缩放至原融合梯度范数。
- 若融合梯度范数不超过 `1e-12`，提交零方向。若光学梯度范数不超过 `1e-12`，或两单位梯度之和的范数不超过 `1e-3`，提交原融合梯度。日志单独标记对应模式。任一目标梯度发生 FP16 溢出时使用标准 scaler 跳步，两套梯度均重新累积。

模型沿用 CF1-FT 的 AdamW、学习率、权重衰减、梯度裁剪、训练精度、样本次序、增强和每轮种子。日志用 `θ_updates_before − θ_updates_after` 度量 AdamW 的实际下降方向，分别与两个累积目标梯度计算内积。内积为正表示该目标在实际方向上具有一阶下降趋势。零提议仍可能因 AdamW 动量或权重衰减产生实际更新。

`updates_001.csv` 等文件保存每次尝试的两个目标值、梯度范数和余弦、合成方向的两个内积、实际 AdamW 方向的两个内积及跳步状态。`history.csv` 汇总合成方向和实际方向分别满足共同下降条件的次数。实际方向的内积描述局部变化，正式收益由 val200 判定。

## 匹配更新预算与评价

当前 CF1-FT 第 1、2 轮分别有 998 和 1000 次有效更新。DOCD 按同轮实际预算停止更新，完成相同样本序列。若提前达到上限，剩余批次仅完成读取和增强，记录为尾部样本。若在当轮 1,000 次尝试内达不到预算，保留失败日志并停止。已完成轮次的 checkpoint 包含模型、优化器、scaler、随机状态、更新日志和同轮对照权重的 SHA-256。

评价使用 `val200`（`offset=200`）、`reference_v2_candidate_with_paper_fmi` 和 `clamp_then_uint8`。静态参照为 CF1-E04，另报告相对同轮 CF1-FT 的配对增量。总指标和分源指标按共同有限样本比较，原 CF1 的 121 景 MS-SSIM 有效集合用于达标判定。`screening.json` 的 `passed` 对应原综合门槛，包括至少两项结构指标达标且含一项 SSIM 类指标、所有保真限制、NAB/F 持平或改善，以及 MS-SSIM 有效覆盖保持。相对 CF1-FT 的增量门槛单独报告为 `matched_cf1_ft_increment_passed`。评价和训练结果写入新目录并登记。

首轮只运行 1 轮。根据第 1 轮综合结果和同轮增量证据决定是否延长到第 2 轮。若两个目标的局部下降趋势得到改善但综合指标仍无收益，则结束这次筛选。

## Windows CMD

先执行单景工程检查，可确认两个梯度、合成范数、AdamW 实际方向及冻结状态。该检查的测试更新只保留在内存中，FP16 检查使用较低的初始 loss scale。正式训练沿用 CF1-FT 的初始 scaler 配置。

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
set "CF1_PYTHON=D:\anaconda\envs\lightglue_env\python.exe"
"%CF1_PYTHON%" -u run_cf1_docd.py smoke --device cuda
"%CF1_PYTHON%" -u run_cf1_docd.py train --device cuda --epochs 1
"%CF1_PYTHON%" -u run_cf1_docd.py validate --device cuda --epoch 1
```

若需要第 2 轮，沿第 1 轮 checkpoint 继续执行以下命令。

```cmd
"%CF1_PYTHON%" -u run_cf1_docd.py train --device cuda --epochs 2
"%CF1_PYTHON%" -u run_cf1_docd.py validate --device cuda --epoch 2
```

训练记录位于 `models/e2_cf1_docd_v1/seed42`，val200 结果位于 `test_result/e2_cf1_docd_v1/val200/offset200`。
