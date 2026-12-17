# P6-D1-B 梯度来源与优化强度消融

## Windows CMD

~~~cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_cddfuse_p6d1b.cmd all
~~~

默认只训练 B0–B3 的 E5 并评价 dev64。启动器指定 CUDA、paper 和 lightglue_env。check 只校验环境及恢复 E4，smoke 四组均使用同一 E4 在 4666 检查评价接口，不计成绩。可按需要分步运行，以下为可选命令。

~~~cmd
run_cddfuse_p6d1b.cmd train --until 5
run_cddfuse_p6d1b.cmd evaluate --until 5 --cohort dev
run_cddfuse_p6d1b.cmd all --until 7
run_cddfuse_p6d1b.cmd evaluate --until 7 --cohort confirm
~~~

--until 可取 5、6、7，按连续整轮补齐所有组，只评价指定末轮。每个组每轮 128 次更新，至 E7 每组累计 384 次。确认名单在开发阶段不评分，选定轮次后再运行一次确认。中断后使用相同命令，已完成组及整景自动复用，未完成的训练轮重做。只启一个进程。

## 控制条件

直接继承 models/cddfuse_control_train8000_fullimage_amp_v1/seed42/epoch_004.pth 的全部原版模型、Adam 与调度器状态，校验 SHA-256。E4 的编码器和解码器各有 4000 次历史更新，两个融合器尚无 Adam 动量。阶段二重置随机流为 42，关闭 AMP、TF32 和缩放器，采用 P6-A2 的安全相关性。固定 P6-A2 的 1024 对训练图、256×256 整图及累积 8，逐轮对齐增强张量哈希。历史 train8000 E5 预算不同，不作为本轮 B0。无目标图后处理，无额外网络，所有组均保留最大亮度 L1 和 2 倍原分解项。

令 a、b、g 为光学、SAR 和成图 Sobel 幅值，S0 为原最大梯度 L1，S3 为 (1−w)|g−a|+w|g−b| 的全图均值。有效区 b>a 时 w=0.75，平局 0.5，其余为 0。无效区只取光学。记 n0、n3 为同一当前输出 F 上 10 倍 S0、S3 结构项对 F 的梯度 L2 范数。

|组|结构项|匹配对象|
|---|---|---|
|B0|10 S0|n0|
|B1|10 S3|n3|
|B2|10 S0 × stopgrad(n3/n0)|n3|
|B3|10 S3 × stopgrad(n0/n3)|n0|

两项范数同时为零时系数取 1，单侧为零或非有限时停止。逐景重新计算实际匹配误差。范数匹配只作用于当前输出上的结构梯度。模型独立更新后各自的 F 不同，无法保证跨组参数梯度、亮度叠加后总梯度或 Adam 步长相同。每模块梯度裁剪阈值 0.01，必须检查裁剪比例。每轮均匀抽取 16 个训练位置，分别将两种未匹配结构梯度传回同一参数状态，记录模块范数与余弦。

## 判读

- models/cddfuse_p6d1b_v1/协议哈希/组名 保存权重与 history_e*.json。window_log 对应逐窗口 jsonl，同前缀 csv 为逐景损失与匹配数据，probe.csv 为参数探针。检查跳过次数、最大匹配误差、裁剪次数、实际更新量。异常见 failure.json。
- test_result/cddfuse_p6d1b_v1 下保存清单与各轮、各集合独立结果。存档 RGB 回读 8-bit Y，旧版 paper 14 项，逐项共同有限场景，paired_comparison.csv 报六组配对差值与区间。另存逐景原值、分源诊断、点线与颗粒扰动 trials.csv、联合保持 joint.csv。
- contrasts.csv 按全景和 P6-D0 训练中位数划分的 LL/LH/HL/HH 汇总。B1−B0 是总效应。B1−B2 与 B3−B0 检查同范数规则下的方向效应。B2−B0、B1−B3 检查同方向下的强度效应。交互为 (B1−B2)−(B3−B0)。区间用逐景 2000 次配对重采样，小层及单种子仅供探索。
- 若只有 B2 复现 B1 且 B3 不优于 B0，不支持方向机制的独立收益。若两档范数下均改善过冲和 Nabf，同时保护结构，再扩大训练。建议 B1 相对 B0 的 Nabf、SAR 私有过冲各降至少 10%，私有投影、方向、Qabf、SSIM-O 平均损失不超过 0.01、0.002、0.003、0.005，另看 MI、VIF、SCD、MS-SSIM 及点线响应。以成图比较为主，跨组训练总损失数值不直接排名。
