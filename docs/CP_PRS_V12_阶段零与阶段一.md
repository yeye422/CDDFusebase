# CP-PRS V1.2 冻结验证

两阶段均复用 Optical Base LWPD-E2 的 seed42、epoch 16 checkpoint 和历史 val32 清单。阶段零评估条件预测，阶段一评估条件残差对成图的贡献。完整网络训练须等两阶段通过后再安排。

## Windows CMD

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
"D:\anaconda\envs\lightglue_env\python.exe" run_e2_cp_prs_probe.py stage0 --device cuda --output-root test_result/e2_cp_prs_v12
```

检查 `test_result/e2_cp_prs_v12/stage0_val32/decision.json`。仅当 `passed` 为 `true` 时执行下一条命令。阶段一会校验阶段零的 checkpoint、划分、代码和产物哈希，并继承其绝对正则系数与主配置。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" run_e2_cp_prs_probe.py stage1 --device cuda --output-root test_result/e2_cp_prs_v12
```

正式执行自动注册产物并触发索引检查。重跑不同协议时使用新的 `--output-root`。同一目录下完整且哈希一致的结果可直接复用。可附加 `--smoke` 检查单个场景的计算路径。冒烟模式用同一场景的水平镜像代替跨景 donor，其结果仅用于程序检查。

## 阶段零

- 使用完整 5×5 窗口和 FP32。R0 保留原光学 Detail。R1 用带符号 Pearson 相关系数作为原始通道单位下的局部斜率，并带均值截距。R2 为标量 OLS，退化窗口使用均值拟合。R3 和 R4 使用宽度为 1 和 4 的连续通道组。Ridge 的相对项为 0.05，绝对项为 16 个训练场景有效区域内光学 Detail 逐通道方差中位数的 0.001 倍，下限为 1e-8。
- Ridge 的 PRESS 留一保持完整窗口的惩罚矩阵 \(N\lambda_p I\) 固定。R1 和 R2 用删除单样本后的闭式统计。系数平均法对包含目标位置的 25 个重叠窗口的斜率和截距做等权平均。局部窗口 Q 和逐景中心预测 Q 分别报告。无目标方差时局部 Q 记为缺失。
- 跨景 donor 用种子 42 的固定循环映射分配，每个 donor 来自自己的冻结配对编码。同景错位取行列各偏移 8 像素的 SAR Detail。三个条件共用有效重叠区域，并要求中心预测和系数平均涉及的窗口完整。有效区域采用现有 SAR 几何掩膜。边缘取光学梯度能量高于该场景有效区域第 75 百分位的位置。
- `prediction.csv` 记录逐景、逐条件、逐区域的 Q、残差能量比、系数分布、窗口最大杠杆值分布、正则后条件数和不稳定窗口比例。`paired_comparison.csv` 记录逐景配对差、正增益场景比例及 10,000 次逐景 bootstrap 的 95% 置信区间。
- Ridge 通过要求是 32 景均能配对、真实配对相对两种错配的 Q_LOO 平均差的 95% 区间下界均大于零、且各对照中超过半数场景获益。任一景任一条件中，最大杠杆值达到 0.99、正则后条件数超过 1e6 或求解失败的窗口组占比超过 1% 时，该 Ridge 配置不通过。G=4 还须相对 G=1 满足同一逐景 Q_LOO 增益标准。边缘与普通区域结果用于诊断。

## 阶段一

- A 使用光学 Detail，B 使用 E2 融合 Detail。两组沿用原 E2 Base 和冻结 Decoder。每组保留 β=0 基线，并评估 β=0.1、0.25、0.5。所有增量在完整 Detail 张量上以样本级 RMS 归一化，公共支持区域外的增量为零。两种底座使用同一个参考量，即该景 E2 融合 Detail 的 RMS。
- 对照包括原始 SAR Detail、R1、R2、两种真实配对 Ridge、两种 Ridge 的跨景及错位残差，以及对阶段零入选残差做固定通道符号变换的等能量对照。残差用中心 LOO 预测计算。源 RMS 低于参考 RMS 的 1e-4 时跳过注入。归一化增益上限为 10。`injection_rms.csv` 记录目标与实际剂量及控制状态。
- 主验收固定为底座 B、β=0.25 和阶段零入选的 Ridge。每个底座与剂量档对各指标采用所有方法共同有限且均达等 RMS 的场景，主验收每项至少 26 景。入选方法须相对 β=0 及每个主对照在 SCD 或 QAB/F 上出现稳定正增益。主对照为原 SAR、R1、两种错配及符号变换。相对 β=0，FMI、VIF、QAB/F 的差值 95% 区间下界须不小于零，NAB/F 的差值 95% 区间上界须不大于零。A 组和 β 的其他档位用于敏感性分析。
- 依照设计冻结稿，成图统一使用 QXS 论文外部对比脚本所用的 `paper`（`PaperEvaluator`）。实验单列比较组。输出裁剪到 [0,1] 后四舍五入为 uint8，并以整图计分。各方法保留全部场景的 14 项原始分数，`coverage.json` 记录共同样本数和排除项，`metrics_summary.json` 和 `paired_comparison.csv` 使用共同样本。
