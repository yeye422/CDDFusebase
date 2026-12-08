# E2 Max 监督下的分组 SAR 梯度范数约束

P3-B 的加权梯度项中，Shared Fusion 和 Decoder 的 SAR/光学范数比分别为 16.75 和 10.93。两组均值余弦接近零。本实验单独检验原始 Max 归属下的 SAR 幅值限制。

## 梯度规则

沿用原始像素级 Max 损失。将同一梯度误差归给 Sobel 幅值更大的源。两源幅值相同则各计一半，无效 SAR 像素归光学。对 Shared Fusion 和 Decoder 的每个更新窗口分别累计两源梯度。在相同组内计算

\[
\tilde g_S=\min\left(1,\frac{\tau_k\lVert g_O\rVert}{\lVert g_S\rVert+10^{-12}}\right) g_S .
\]

只将 \(\tilde g_S-g_S\) 加到对应参数组的总梯度，保留光学贡献、强度项、重建项和其他参数组。全模型梯度裁剪和 AdamW 随后执行。单边限幅维持 SAR 梯度方向。

## 校准和对照

- 复用 Optical Base LWPD-E2 的第 16 轮 checkpoint。提前从训练清单中等间隔取 32 景，排除本轮 1024 个短训样本。以冻结 FP32 Max 梯度逐景计算 SAR/O，两个参数组分别取有限正比值的中位数，作为唯一配置的上限。
- 训练沿用同预算 Max 的 1024 个样本、顺序、随机种子 42、历史学习率和 128 次 AdamW 更新。训练完成后校验实际增强输入的哈希。val200 复用冻结 E2 和同预算 Max 的逐景记录。
- `gradient_trace.csv` 记录更新前两源范数与余弦、限幅系数、SAR/O 前后比值、全模型及参数组裁剪前后范数，以及各组选定参数真实的 AdamW 步长范数。两组触发限幅的更新占比和全局裁剪占比随训练登记。

## Windows CMD

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
"D:\anaconda\envs\lightglue_env\python.exe" -m unittest discover -s tests -p test_e2_max_sar_norm_cap.py -v
"D:\anaconda\envs\lightglue_env\python.exe" run_e2_max_sar_norm_cap.py calibrate --device cuda
"D:\anaconda\envs\lightglue_env\python.exe" run_e2_max_sar_norm_cap.py val200 --device cuda
```

校准命令可附加 `--smoke` 验证单景 Max 损失和 BF16 反向。正式校准输出 `calibration/thresholds.json`，训练入口校验整套校准产物和场景清单后读取该文件。修改协议时指定新的 `--output-root`。

## 验收

相对冻结 E2 和同预算 Max，各指标至少需要 140 个共同有限场景。CC、SCD、SSIM、MS-SSIM 至少三项均值改善。SCD 的 95% 逐景配对区间须支持增益，SSIM 和 MS-SSIM 中至少一项也须满足此条件。PSNR、NAB/F 的均值须保持，MI、FMI、VIF、QAB/F 须没有区间完全落在恶化方向的情形。ReverseAdaptive 保留独立的 val800 保真复查和后续 test1000 决策。
