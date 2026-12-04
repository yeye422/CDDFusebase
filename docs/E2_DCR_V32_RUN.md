# DCR-Lite 首轮归档与复现手册

本页记录提交 51be1c2 对应的简化原型。历史注册中的 E2-J 与 DCR-J 是当时的实验标签，结果、路径和哈希继续沿用。后续匹配训练使用[完整 DCR-V3.2 手册](E2_DCR_V32_FULL_RUN.md)。

E2-J 沿用原 LWPD-E2 架构，重新初始化基础融合、细节融合与解码器。历史标签 DCR-J 对应 DCR-Lite，使用简化的 MFO、BSC、CDF 与 PCR 渐进重建。两组从同一份已有 LWPD-E2 checkpoint 加载 Encoder/LWPD，使用相同训练样本、增广、批量与优化器配置。图像域监督均从模型输出的 Gaussian–Laplacian 分解计算，DCR-J 额外使用内部尺度一致性。四类参考只用于标定梯度量级，训练监督来自光学与 SAR 源图。

## 冻结配置

| 项目 | 设置 |
| --- | --- |
| 金字塔与掩码 | 两次 5 点高斯降采样，掩码归一化，降采样支持率大于 0.5，双线性上采样 |
| MFO 特征通道 | 全分辨率 16，半分辨率 32，四分之一分辨率 64 |
| 窗口 | 每尺度 9×9、步长 1，活动比例用 3×3 平滑。窗口中心有效且覆盖率大于 0.5 时纳入统计 |
| 活动阈值 | 基础结构与两级细节均为 0.05 |
| 基础结构 | 局部均值与标准差的双源区间，加活动门控的反相协调相关性。联合项使用方向合成及可达边际 |
| 细节 | 逐像素带符号包络，局部 RMS 区间为 0.75 × max(a_O, a_S) 至 hypot(a_O, a_S)，方向边际 0.85 |
| 反相 | β = clip(−ρ_OS / 0.30, 0, 1)，光学有效活动占比经平滑后达到 0.25 时选择光学极性 |
| 范围与无效区 | 有效区使用 [0,1] 范围惩罚。有有效区的图像对无效区预测施加黑值惩罚。整图无有效像素时总损失为可反传的零 |
| 尺度一致性 | DCR 内部的三个 L1 偏差等权平均，λ_K = 0.1，另记录归一化 E_B、E_1、E_0 |
| 训练 | 256×256，微批量 2，累积 4，有效批量 8，AdamW 权重衰减 1e−4。P1 固定 3 轮，P2 解冻后重启优化器并续训 12 轮 |

掩码扰动测试同时核对有效区损失和梯度。无效区黑值惩罚直接作用于无效区预测，因此单独处理。下界聚集定义为相对能量落在 [0.725, 0.775] 的有活动窗口比例。当光学细节为 (1,0)、SAR 细节为 (−1,2) 时，包络和能量下界同时满足的解最多达到 0.596 的光学方向余弦，低于 0.85 的方向边际。三个细节项按软损失优化。

## Windows CMD

单元测试使用合成张量，smoke 使用一个训练场景检查标定、评分和两组的冻结及联合反向路径。

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
set "PY=D:\anaconda\envs\lightglue_env\python.exe"
"%PY%" -m unittest discover -s tests -p test_e2_dcr_v32.py
"%PY%" run_e2_dcr_v32.py smoke --device cuda
```

P0-B 的四类参考使用相同的 32 个训练 patch。梯度范数在 FP32 输出空间计算。对分子或分母接近零的样本跳过范数比，每类取中位数，四类等权平均后乘目标比例 0.5。校准文件保存公共 λ_D、λ_R、分项激活率、梯度范数、随机种子及样本清单。训练入口校验校准文件与实现、父 checkpoint 和数据切分的一致性。

```cmd
"%PY%" run_e2_dcr_v32.py calibrate --device cuda
"%PY%" run_e2_dcr_v32.py p1 --device cuda
"%PY%" run_e2_dcr_v32.py validate --epoch 3 --device cuda
"%PY%" run_e2_dcr_v32.py p2 --device cuda
for %E in (6 9 12 15) do "%PY%" run_e2_dcr_v32.py validate --epoch %E --device cuda
```

P1 为全局第 1 至 3 轮，P2 为全局第 4 至 15 轮。每轮写入独立 checkpoint、样本顺序、更新日志与抽样梯度诊断。重复执行同一训练阶段可从已有且通过校验的 epoch 继续。每轮验证读取同一份固定 val200，输出逐景原值、共同有限场景数、分源保真、配对差异与置信区间。已有验证结果可以用同一参数加 --register-only 补登记。

P3 用配对报告检查 CC、MS-SSIM、SSIM、PSNR 的变化及 MI、FMI、VIF、Nabf 的代价。结合 DCR 的 E_B、E_1、E_0、反相锚定分布和相对能量 P10/P50/P90 解读变化。低能量聚集与 MI 下降只提供现象证据，归因需要独立控制试验。若需要延长到 16 轮联合训练，续训至全局第 19 轮。

```cmd
"%PY%" run_e2_dcr_v32.py extend --device cuda
"%PY%" run_e2_dcr_v32.py validate --epoch 19 --device cuda
```

达到预期收益后，P4 在完整 val1000 上进行两组匹配验证和分量移除。示例选用默认训练预算终点第 15 轮，可按已完成验证选择 checkpoint。外部对比使用经过核对的同一数据切分、指标协议和输出策略。

```cmd
"%PY%" run_e2_dcr_v32.py validate --epoch 15 --full --ablation --device cuda
```

DCR 分量移除使用完整模型预测的 B、R1、R0，成图时仅保留 B、移除 R1 或移除 R0。评价协议为 reference_v2_candidate_with_paper_fmi。注册条目包含 checkpoint 和 split manifest 的路径与 SHA-256。校准文件位于 models/e2_dcr_v32/calibration.json，训练结果位于 models/e2_dcr_v32/seed42，评价结果位于 test_result/e2_dcr_v32。
