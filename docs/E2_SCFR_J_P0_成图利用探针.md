# SCFR-J P0 成图利用探针

使用已经完成 1000 步训练的 SCFR-J。筛选场景沿用 V2-H 监督诊断的固定 val32。复用同一 checkpoint 的 val200 正常输出指标及重组后干预的分源指标，并记录历史原始文件的哈希。损失响应按原 V2-H 目标在原始 FP32 图像上重算。

## 路径总体作用与直接成图作用

- Pre-O、Pre-S 在 CFR 之前替换对应分源特征，分别使用逐通道空间均值与半幅循环位移。重新计算 CFR 及成图。
- Post-O、Post-S 移除对应分源在末端卷积中的 Logit。另使用与 Pre 相同的均值替代和循环位移，但在 CFR 之后操作，便于比较同一种干预的两处效果。
- 报告分源 MI、VIF、CC、MS-SSIM，以及正常输出与干预输出间的 RMS。重组前干预额外记录联合上下文特征 $Y_C$、上下文 Logit 及两路分源 Logit 的 RMS 变化。`rms_context_only` 仅将干预引起的中央 Logit 变化注入正常输出，用来估计中央读出的直接响应大小。

若同一种替代在重组前影响更强，同时中央特征与 Logit 发生变化，支持分源信息经过 CFR 进入联合上下文的解释。干预可能同时改变多个输出子空间，逐路 RMS 的大小可用于描述响应，其数值不等同于模态信息占比。

## 增益探针

固定面板使用正常输出及 O2、O4、O8、S4、OS4 五个增益组合。等 RMS 面板选取 O4、S4、OS4 三个方向，在**每景**取三路固定增益造成的最小输出 RMS，并在 Logit 空间沿各自方向二分缩放，使 Sigmoid 后的实际输出 RMS 匹配。记录每个端点的实际光学和 SAR 增益。O2、O4、O8 沿同一个光学 Logit 方向变化，用固定面板检查响应幅度，等 RMS 面板用 O4 表示该方向。

`gain_losses.csv` 给出逐景输出 RMS、$\Delta L_I$、$10\Delta L_G$、$\lambda_R\Delta L_{sat}$ 和总损失变化。`gain_comparisons.json` 提供 14 项正式指标和分源指标的配对变化、共同有效场景数及 95% 区间。路径分析另见 `path_summary.json`。以同 RMS 对照判断哪条方向更有效，再核对信息保真和损失方向。若结构收益伴随 MI、VIF 回撤，按信息折中解释；若结构与保真均改善而输出损失升高，重点核查 V2-H 对该方向的约束。

## 运行

在 `D:\#imageInfusion\CDDFuse` 的 Windows CMD 中运行以下单行命令。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" run_e2_scfr_readout_probe.py --stage screen --device cuda --output-dir test_result\e2_scfr_j_p0_v1\screen_val32_20261203
```

只有 val32 有实质性的结构与保真收益，才在 val200 的其余 168 景确认一个固定增益，并复核等 RMS 面板。以下以 O4 演示候选参数，实际取筛选支持的组合。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" run_e2_scfr_readout_probe.py --stage holdout168 --candidate O4 --from-run test_result\e2_scfr_j_p0_v1\screen_val32_20261203 --device cuda --output-dir test_result\e2_scfr_j_p0_v1\holdout168_O4_20261203
```

正式结果落盘后自动登记。若需要重试注册，可对原输出目录加 `--register-only`。P1 冻结特征训练与 SCFR-V2 的共享读出由 P0 结论决定。
