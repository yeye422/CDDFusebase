# BSCR R3 冻结重建头归因

固定第一轮 66ec50587d90 的 R3 E5 权重，在同一 dev64 上改变 Sigmoid 和光学跳连之前的附加残差。所有组均保留融合层、联合 Transformer、原输出头和光学跳连。A0 仍使用 R3 训练后的联合路径，不能替代 R0。

|组|Base 头|Detail 头|执行方式|
|---|---|---|---|
|A0|关|关|新增|
|AB|开|关|新增|
|AD|关|开|新增|
|ABD|开|开|复用 9bd6fe99efdb_e5_dev/R3 的 PNG、14 项原始分数和 SAR 扰动记录|

## Windows CMD

~~~cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_cddfuse_bscr_heads.cmd check && run_cddfuse_bscr_heads.cmd evaluate
~~~

启动器指定 lightglue_env、--device cuda 和 --metric-profile paper。check 校验归档、源图、清单、代码、权重和冻结状态。smoke 仅在首景检查完整流程并写 tmp。evaluate 逐景缓存，重跑同一命令可续算。每景复算正常双头输出仅用于校验 PNG 哈希，不重复评分或重跑双头扰动。完成后自动登记并检查索引。

## 读结果

在 test_result/cddfuse_bscr_heads_v1 对应目录先读 comparison.md。逐组 metrics.csv 记录保存的 8 位 RGB 经 OpenCV YCrCb 回读 Y 后的 paper 14 项评分。diagnostics.csv 和 sar_trials.csv 沿用第一轮机制定义及自然、等幅、半剂量条件。changes.csv 给出各干预组与完整输出在量化前的平均绝对差（乘 255）。

- paired_comparison.csv 的 ABD-AB 表示保留 Base 时启用 Detail 的影响，ABD-AD 表示保留 Detail 时启用 Base 的影响。关闭时取反。再看 AD-A0、AB-A0 判断另一头关闭时结论是否一致。
- head_effects.csv 的 base 和 detail 分别平均另一头开关两种条件下的边际变化。两者之和等于 combined，即 ABD−A0。interaction 等于 ABD−AB−AD+A0，反映指标上的非加性，可能来自 Sigmoid、量化或评价函数。
- 每项取四组共同有限场景，按景配对重采样 10000 次，报告均差、95% 区间和数值上升景数。Nabf、过冲及区域外能量比例越低越好。结合点线投影与颗粒增益判断选择性。

本实验估计已训练模型中启用重建头的直接效果。无法仅据此判断去掉某个头重新训练会发生什么，也不能将整个 Detail 分支的扰动响应等同于新增 Detail 重建头的作用。
