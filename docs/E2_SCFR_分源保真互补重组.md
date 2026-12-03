# SCFR 分源保真互补特征重组

SCFR 保留原 LWPD-E2 的 Encoder、LWPD、Base Fusion 和 Detail Fusion。光学与 SAR 分别复用 Decoder 的 128→64 降维层，经共享 64→16 投影得到统一通道表达。FP32 条件投影采用 5×5 邻域、逐样本逐通道的双源 RMS、$10^{-4}$ 方差正则。每路把原位表达与条件残差拼接后编码到 32 通道。原 Decoder 的四个 Transformer Block 和 64→32 卷积提供第三路联合上下文。

96 通道三路拼接经过 96→48→96 的残差重组。原 Decoder 的成图权重用作中央 32 通道的卷积核，新增的两个源通道使用单独存储的卷积核。推理前向拼接三段权重，只执行一次 96→1 成图卷积。中央权重继续用原 Decoder 学习率，新增层使用 $10^{-4}$。实测 SCFR 推理参数 1,018,152，比 E2 增加 16,320；J 组另有 132 个恢复头参数，保存在单独的 `recovery.pth`。

| 模型 | 输出监督 | 分源监督 |
| --- | --- | --- |
| E2-E16 | 历史训练结果 | 复用固定 val200 |
| V2-H | 历史 V2-H 输出监督 | 复用固定 val200 |
| SCFR-A | 原最大强度、10 倍原最大梯度、原 V2-H 饱和关系损失 | 仅成图损失 |
| SCFR-J | 与 A 相同 | 重组后光学、SAR 分别恢复固定条件残差 |

J 组的两个尺度沿用 MCRL 掩膜一致性金字塔，2 倍下采样用 32×32 块，4 倍下采样用全局区域。正交残差参考使用源图和有效掩膜计算，另一源方差不超过 $10^{-4}$ 时使用本源中心化响应。每个模态各有两个独立的 1×1 恢复头。区域误差以残差方差稳定加权，至少 16 个有效点的区域参与平均。

## 标定、训练与验证

在 `D:\#imageInfusion\CDDFuse` 的 Windows CMD 中逐条执行。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" run_e2_scfr_pilot.py --mode calibrate --device cuda
```

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" run_e2_scfr_pilot.py --mode train --arms SCFR-A,SCFR-J --epochs 1 --device cuda
```

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" run_e2_scfr_pilot.py --mode evaluate --split val200 --device cuda
```

标定复用 V2-H 锁定的 32 个训练样本、增强张量哈希和四个累积 Batch。在 FP32 下先平衡两个新增成图 Logit 的初始 RMS，再共同缩小新增成图核和重组残差尾层，逐景验证相对 E2-E16 的成图 RMS 不超过 0.005。恢复权重在 BF16 前向、FP32 损失下，用指定共享参数的累积梯度范数比中位数乘以 0.25 得出。两组读取同一份初始模型，J 单独加载恢复头。训练使用 E2-E16 起点、种子 42、8000 对训练样本、batch size 2、累积 4 次、1000 次 AdamW 更新，以及与 V2-H 相同的训练顺序、裁剪和旧层学习率。

## 结果文件与验收

- `models/e2_scfr_v1/seed42/calibration/run_metadata.json` 保存每景初始响应、源 Logit、辅助权重和四组梯度范数与余弦。两个模型的 `updates.csv` 保存损失、两源编码器梯度和三路 Logit RMS，J 额外保存输出与辅助梯度的余弦。
- `test_result/e2_scfr_v1/val200` 保存四方法 14 项指标及共同有效样本数、逐景配对指标、分源指标和 CUDA 推理测量。`matched_pairs.json` 分别提供 A 对 V2-H、J 对 V2-H、J 对 A 的配对结果。
- 每个候选目录保存从成图头单独移除 O 或 S、通道均值替代及半幅循环位移替代的分源 MI、VIF、CC、MS-SSIM、成图 RMS 和三路 Logit RMS。均值和循环位移保持分支的基本尺度或边际分布。移除对照测量重组后子空间的直接成图影响。J 的恢复误差另与零特征输入配对比较。
- `acceptance.json` 以 V2-H 为基准检查 MI ≥ 4.52、FMI ≥ 0.709、VIF ≥ 0.400、Qabf ≥ 0.810、Nabf ≤ 0.02421、SCD ≥ 1.45。CC、MS-SSIM、SSIM、PSNR 四项至少两项分别达到 +0.015、+0.0075、+0.0025、+0.15 dB 的增益门槛，且该项配对 95% 区间下界大于零。四项均检查半门槛非劣界限，MS-SSIM 使用固定原 E2-E16 有效覆盖。至少一项光学 MI 或 VIF 的配对区间下界大于零。源使用另外要求对应移除后至少一项本源指标出现有区间支持的下降，J 同时报告两路恢复头相对零特征的改进证据。

正式训练和验证完成后自动登记。如果结果已落盘而需要重试注册，可在同一阶段增加 `--register-only`。冒烟检查仅用于核对实现链路，不产生正式训练或验证结论。
