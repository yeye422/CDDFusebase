# P2 冻结验证与条件归因

## 启动

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_cddfuse_conditional_p2.cmd all --workers 4
```

启动器使用 lightglue_env，固定 --device cuda --metric-profile paper。preflight 核对 P1 计划、依赖、权重和 CUDA。smoke 在已知验证景 4666 检查剂量前向和报告，不登记也不拟合条件模型。all 仅使用 P1 的 160 景，冻结原版 E16，不更新网络。CPU 线程计算历史评价和统计。输出到 test_result/cddfuse_conditional_p2_v1/eval_协议哈希前12位。完整结果拒绝覆盖。中断时保留 pending 目录，再执行 all 会重新计算新增组。若成图完成后登记失败，排查原因后执行 run_cddfuse_conditional_p2.cmd register。正式运行会登记并调用索引检查渲染，也可单独核对：

```cmd
.venv\Scripts\python.exe maintain_experiment_index.py --check --render
```

## P2-A 分支剂量与上限

固定 P1 计划 e602d1f672a8，沿用 A 至 H 的原始逐景指标和区域记录。每景只编码一次。第一次额外重建 A 与归档 RGB 逐像素核对。新增 10 个固定剂量组和 1 个区间均值组，共 1760 张新增 RGB。全部按 8 位 RGB 回读 Y 计算旧 PaperEvaluator 14 项，每项以所有组共同有限场景统计。登记中的 Oracle、单项上限、编号组及折外策略均是诊断，不能当作独立测试结果。

- 14 个离散候选包括 A、B、C、D。光学 Base 单支减幅取 P1 B 的精确值约 0.712%、1.5%、2.4%、3%。SAR Detail 单支减幅取 P1 C 的精确值约 3.245%、6.4%、9.6%、12%。联合剂量为 D、1.5%+6.4%、2.4%+9.6%、2.4%+C、B+9.6%。首档复用既有剂量，避免重复近邻测试。
- dose_response.csv 报告全体、编号区间、源图条件及交叉组的候选减 A、胜负与结构未通过景数。先对比 D 和各联合组，再看 interaction.csv 的联合变化减两项单支变化。NAB/F 的负交互代表额外降低。region_guards.csv 记录共享边双源投影和私有边方向的一致性，投影最多损失 0.02，方向最多损失 0.01，缺测不通过。
- oracle_guarded 在每景结构通过、指标有限的候选中选 NAB/F 最低者，无合格改善时退回 A。MI、FMI、Qabf、VIF、SCD、SSIM、MS_SSIM 逐景允许损失分别为 0.01、0.005、0.0005、0.0005、0.01、0.001、0.001。这比 P1 对总体区间的限制不同。ceiling_* 仅要求结构通过且目标有限，逐项独立寻优。不同列的上限不可拼成一组。所有上限均利用真实评分，不能部署。
- choices.csv 给出各诊断策略的逐景剂量来源。paired_comparison.csv 含候选减参照和逐景配对 bootstrap 区间。若连结构保护下单项上限也难达到 Qabf +0.005 或 VIF +0.005，优先转向局部结构保护或特征重组，不继续堆叠全局增益预测器。只对本剂量网格有效。

## P2-B 条件归因

1. 先查 grid_G 与原连续 G 的差异。将两路减幅分别除以 0.024、0.096 后取最近网格点。新置换只检验 grid_G。H 仍是 P1 连续增益的一次区间内打乱。band_mean 给每景使用所在编号区间的 G 平均减幅，仅供混杂诊断。
2. permutations.csv 在整批和编号 12000 分界的区间内分别置换 2000 次，保持成对剂量分布，允许自配。每次从真实网格评分取值，无插值。每行报告相对 A 的变化、置换分布分位数、单侧经验 p 和剂量改变比例。两份 routes.npy 按 protocol.json 的 grid_order 解码。若只超过全局置换，支持粗分布差异，无法证明区间内逐景选择。若离散化已明显改变方向，暂不外推到连续 G。
3. source_features.csv 与 oof_predictions.csv 检验是否能预测 C 减 B 的 NAB/F。固定随机五折，训练折内标准化，岭回归惩罚 10，预测非负选 B，否则选 C。分别用 SAR 分位数、局部变异等辐射特征，双源粗边与频带能量等结构特征，以及两者组合。编号只用于分层和 oof_band_only 对照，后者用其余折同区间的平均响应决定分支。对比 B、C、D 和编号对照，检查 MI、SCD 以及结构代价。该探针只回答分支二选一，不预测最优连续剂量。
4. 这是对 P1 相同 160 景的回顾分析，随机折不能消除相邻裁块相关性。区间和多指标检验均属探索性，未校正多重比较。后续任何固定下来的条件需在额外未选景验证，不能用本批数据宣称泛化。
