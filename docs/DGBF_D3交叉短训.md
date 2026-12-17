# DGBF 机制评价与 D3 交叉短训

目标是分开回答两个问题。C3 在原始监督下是否靠空间对齐的 Detail 提高成图质量？D3 是否改变 C3 相对等参数 C1 的收益？本轮只使用开发集，不做完整训练或确认集选型。

## Windows CMD

在本机使用以下命令。两个 CMD 文件已固定 lightglue_env、CUDA 和 paper 口径。先检查历史归档和 E4 加载，再按需执行单景检查。

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
call run_dgbf_d3.cmd check
call run_dgbf_mechanism.cmd smoke
call run_dgbf_d3.cmd smoke
```

单景检查写入 tmp，不注册。D3 单景仅比较两组 E4 初始输出，另核对六组记录的字段及扰动顺序。它不能用于判断训练效果。

先运行免训练评价，查看结果后再启动两组短训。每条命令成功后再执行下一条。

```cmd
call run_dgbf_mechanism.cmd evaluate
call run_dgbf_d3.cmd train
call run_dgbf_d3.cmd audit
call run_dgbf_d3.cmd evaluate
.venv\Scripts\python.exe maintain_experiment_index.py --check --render
```

如已决定连续完成两阶段，可改用以下命令。

```cmd
call run_dgbf_d3.cmd all && .venv\Scripts\python.exe maintain_experiment_index.py --check --render
```

同协议重跑会校验已有结果，复用完成的 E5 分支和已缓存的场景。训练中途退出且无 E5 检查点时，该分支从 E4 重新开始。归档校验失败时核对文件和版本，保留原目录。正式结果自动注册，分阶段运行时每次新增结果后也应执行索引检查。

## C3 机制评价

使用 cddfuse_dgbf_v1/237be90bfac2_e5_dev 的 C3+S0。normal 复用历史指标并重放核验 RGB。off 恢复 Base 相加，mean 使用逐景平均权重，shift 将评分用的两源 Detail 水平循环平移 8 像素，swap 交换两源评分用 Detail。解码所用 Detail 始终保持原样。

查看 test_result/dgbf_mechanism_v1 下的 comparison.md、paired_comparison.csv 和 changes.csv。差值为干预减 normal。若 shift 后 SCD、MS_SSIM 等下降且 Nabf 上升，支持位置对应有益。只有输出变化或 swap 敏感，无法证明局部选择改善。循环边界和小范围效应也会影响解释。本项结论仅适用于 S0。

## D3 交叉短训

复用上面的 C0/C1/C3+S0 和 cddfuse_p6d1d_v1/feb844c0ab92_dev 的 D3 作为 C0+D3。仅 C1+D3、C3+D3 分别从匹配的原版 E4 初始化。seed42、FP32、train1024、每 8 景累积一次，共 128 次更新。D3 在有效区内光学梯度小于输出梯度且输出梯度小于 SAR 梯度时使用固定系数 0.8662。保留原分解项。检查点位于 models/dgbf_d3_v1。

查看 test_result/dgbf_d3_v1 下的六组 dev64 结果。两阶段均按各自比较组从保存的 8 位 RGB 转 Y 评价，14 项指标逐项取所有组共同有限的场景。

- comparison.md 给出均值和共同景数。paired_comparison.csv 的差值为候选减对照。先看两组新模型各自相对 C0_D3，再看 C3_D3 相对 C1_D3。
- interaction.csv 中 C3-C1 的交互量为 (C3_D3 − C1_D3) − (C3_S0 − C1_S0)。Nabf 负向更好。先看 all，再看分层。95% 区间来自 2000 次逐景配对重采样，不能代表跨种子稳定性。
- joint_summary.csv 按对照、候选和扰动强度分别统计颗粒增益下降且点、线投影均不降的景数 retained。n 仅包含该对比三项均有效的场景。用 joint.csv 回查逐景差值，结合 trials.csv、locked_trials.csv 和 mechanism.csv 判断权重变化的影响。

若仅 Nabf 下降且点线响应损失增加，暂缓扩大训练。若 C1+D3 更稳，优先保留 Base 自适应融合。若 C0+D3 仍占优，暂停评分器扩训。即使 C3+D3 领先，也需针对其自身权重验证错位后的质量变化，才能主张 D3 下的局部引导有效。
