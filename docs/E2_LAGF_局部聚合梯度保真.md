# LAGF 局部聚合梯度保真验证

使用原 E2 Sobel 梯度幅值、最大强度损失和 V2-H 满足式互补关系损失。局部算子为 5×5、步长 1 的归一化平均池化，边界及无效 SAR 像素按有效支持重新归一化，局部项只在有效中心计入。原像素梯度项沿用 E2 在无效 SAR 像素处回退到光学幅值的规则。

| 组别 | 梯度目标及权重 |
| --- | --- |
| G0 | 原逐像素最大值 L1，权重 10 |
| LAGF-A | 50% 原像素项与 50% 局部项，局部目标先取最大值再池化，权重 10 |
| LAGF-B | 50% 原像素项与 50% 局部项，局部目标先分别池化再取最大值，权重 10 |
| L1-match-A、L1-match-B | 原逐像素最大值 L1，分别与 A、B 匹配核心参数的梯度范数 |

范数标定复用 V2-H 已锁定的 32 个训练样本和增强哈希，从 E2-E16 做 BF16 前向及 FP32 损失计算。按原训练积累方式，每 8 景先平均参数梯度，再合并四组在 Base Fusion、Detail Fusion、Decoder 上的 L2 范数。以候选相对 G0 的范数比乘以 10 得到各自 L1 对照的权重。筛选同时记录 val32 的输出梯度范数，用于核查训练标定迁移到验证集后的差异。

## 免训练筛选

在 `D:\#imageInfusion\CDDFuse` 的 Windows CMD 中执行这一行。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" run_e2_lagf.py screen --device cuda --output-dir test_result\e2_lagf_v1\screen_val32_20261203
```

- `target_excess.csv` 记录逐场景两种聚合顺序的目标均值、差值的均值和第 90 百分位、正差覆盖、等式误差及 V2-H 实际梯度总量。局部预算差值同时包含潜在的互补真实边缘，其语义需结合指标判断。
- 受限 Oracle 使用原图每边约 1/4 大小的扰动系数网格，双线性上采样后加到冻结 V2-H 输出上，再裁剪至 [0,1]。各组用同样的 30 步 Adam，投影约束施加在裁剪前的上采样扰动上。对第 1 步、最后一步及球内最优步的系数沿各自方向缩放，匹配裁剪后 RMS 0.005 或 0.010，并在这些已匹配端点中选目标值最低者。`oracle_losses.csv` 区分球内最优和等 RMS 的指标端点。
- 两档预算分别提供 LAGF-B 对 LAGF-A、各候选对 G0 和各自范数匹配 L1、以及对冻结 V2-H 的 14 项配对指标。各项统计使用各自共同有限的场景。
- 同一 val32 上复用前轮光学细节替代方向，测量正反扰动下的损失增量及起点方向导数。该方向的既有 14 项指标通过运行元数据引用并记录哈希。

若 B 相对 A 和 L1-match-B 显示跨预算的结构与保真折中收益，才进入单候选训练。若 A 的折中更好，可选 A。若两者均未取得有效收益，结束本轮局部聚合验证。

## 条件性训练与验收

以下以 LAGF-B 演示。仅在筛选支持所选候选后执行，每次只选一个候选，目录名与候选一致。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" run_e2_lagf.py train --device cuda --from-run test_result\e2_lagf_v1\screen_val32_20261203 --candidate LAGF-B --output-dir models\e2_lagf_v1\seed42\LAGF-B
```

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" run_e2_lagf.py val200 --device cuda --from-run models\e2_lagf_v1\seed42\LAGF-B --output-dir test_result\e2_lagf_v1\val200_LAGF-B_20261203
```

保持原 LWPD-E2 网络，从 E2-E16 初始化，沿用 V2-H 的训练顺序、学习率和 1000 步 AdamW 预算。验收复用历史 V2-H 的固定 val200 逐景指标。MI ≥ 4.52、FMI ≥ 0.709、VIF ≥ 0.400、Qabf ≥ 0.810、Nabf ≤ 0.02421、SCD ≥ 1.450。四个弱项至少两项达到绝对目标（CC 0.5668、MS-SSIM 0.5888、SSIM 0.5335、PSNR 13.9018 dB），且其配对 95% 区间下界大于零。其余弱项沿用上一轮半增益门槛的非劣界限。MS-SSIM 验收固定在原 E2-E16 与 V2-H 均有效的场景，候选在该集合新增非有限值会使覆盖验收失败。通用配对表仍保留各指标共同有限场景上的结果。
