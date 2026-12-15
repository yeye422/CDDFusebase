# P1 冻结验证 · 场景条件是否优于固定增益

P0 中，结构分歧组降低光学 Base 后 7/8 景 NAB/F 下降，但两景共享边保真超限。SAR 细纹理组降低 SAR Detail 后 8/8 景 MI 上升且 NAB/F 下降。P1 检验这些来源差异能否迁移至未参与 P0 输入扫描的验证场景。

## Windows CMD

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_cddfuse_conditional_p1.cmd all --workers 4
```

启动器固定 lightglue_env、CUDA 和 paper。网络只推理，CPU 线程并行做历史指标。可将 all 拆为 plan 和 evaluate。plan 只读取清单和选中的源图，写入 test_result/cddfuse_conditional_p1_v1/plan。已有计划时 all 自动复核后沿用。evaluate 对比文件指纹、图像和重建的计划，拒绝覆盖完成目录。中断后再执行 all 会从头评估，保留未完成目录。

正式结果在同级 eval_ 加计划哈希前 12 位。完成后自动登记并触发索引检查和渲染。如果结果已落盘、登记或全局检查报错，修复原因后运行 run_cddfuse_conditional_p1.cmd register，不重复成图。仓库索引也可独立核对：
```cmd
.venv\Scripts\python.exe maintain_experiment_index.py --check --render
```

smoke 只用已看过的 4666，强制两支均非零，检查官方前向、归档 RGB 一致性、评分和报告。结果保留于独立 smoke_ 目录，不登记，不能用于判断收益。

## 锁定规则

- 仅 QXS val1000。沿用 P0 计划 90b201308041 的源图阈值，排除全部 256 景候选、既往明确查看名单、val64、归档 val16 及 4666。按种子 20261216 无放回随机抽 160 景，不依融合输出选景。该集合与 P0 不相交，曾包含在历史 val1000 中，不能视为独立地理测试集。
- 复用原版 seed42 E16 权重 f3718409… 与 val1000_seed42_switch_20261215/control_e16 逐景原值。每景编码一次，原版解码用于区域参照，并逐像素核对归档 RGB。输出均按保存的 8 位 RGB 回读 Y 评分，每项取八组共同有限场景。
- 分歧分数 d 采用双强粗边内方向绝对余弦不超过 0.55 的比例。纹理分数 t 采用光学弱梯度、SAR 低方向相干区的归一化高频残差统计。两者分别用 P0 源图第 48 和 65 百分位线性映射到 [0,1] 并截断。支持不足时关闭对应调节。纹理为代理量，无噪声真值。
- 光学 Base 减幅 b = 0.024 d (1−t)，SAR Detail 减幅 h = 0.096 t (1−d)。输入分别为 (1−b)Bo+Bs 和 Do+(1−h)Ds。两种证据均饱和时回到原版，防止未经验证的强联合干预。只有场景级系数，局部掩膜仅用于统计与检查。
- A 原版，B/C/D 分别固定光学 Base、SAR Detail 和两者，E/F/G 分别按条件调节光学 Base、SAR Detail 和两者，H 在编号小于 12000 和其余两个区间内分别随机循环置换 G 的整对减幅，无自配。编号只用于置换和分层报告。固定组使用同批条件组各路平均减幅，匹配的是系数均值，不保证特征扰动 RMS 相同。

## 先看哪些结果

1. screen.json 和 screen.csv 给出 G 的探索性晋级条件。G 相对原版 NAB/F 均值需下降超过 0.005，且相对 A、B、C、D、H 的 NAB/F 配对 95% 区间上界均小于 0。对每个参照，MI、FMI、QAB/F、VIF、SCD、SSIM、MS-SSIM 的差值区间下界分别不低于 −0.01、−0.005、−0.0005、−0.0005、−0.01、−0.001、−0.001，需全景有限。这些是本轮预设筛选容差，不是领域标准。
2. guard_summary.csv 与 region_guards.csv 沿用 P0 的绝对损失阈值。共享边对光学和 SAR 的粗尺度无符号投影各不下降超过 0.02，私有边细尺度无向一致性各不下降超过 0.01。G 有任一超限或缺测则 review。
3. paired_comparison.csv 是候选减参照，2000 次逐景配对 bootstrap。额外看 E−B、F−C 和 G−E、G−F，区分单支选择与联合收益。by_group.csv 按条件、编号区间及交叉分组给出共同样本数和胜负。空单元无行，小样本不外推。gains.csv 给出实际减幅、供体和成图变化。regional_scene.csv 保存区域原值。
4. advance 仅支持继续验证。review 时优先核查保护项、是否胜过固定组和打乱组，不在本批反复调阈值。一次置换、未做多重校正的场景区间不足以支持论文显著性结论。
