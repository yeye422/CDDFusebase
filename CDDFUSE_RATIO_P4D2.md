# P4-D2 四组 E5 训练监督复筛

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_cddfuse_ratio_p4d2.cmd pilot --workers 4
```

仅训练 R0、R1、R3、R5，按顺序每组从同一历史原版 E4 开始，Phase II 各训练一轮。沿用 P4-D 6d4b0bd1e159 的 Adam、调度器、AMP scaler、seed 42、train8000、整图 256、微批 1、累积 8 和分解项。历史 E4 未记录随机状态，和 P4-D 一样在 E5 重置随机数及数据加载器。固定 CUDA、paper 和一次前向，推理不引入任何修正。每组计划 1000 个更新窗口，核对 history_e5.json 的 skipped_windows。

| 新增组 | 强度与结构 | 结构附加项 |
|---|---|---|
| R0 | 原版强度 L1 加 10 倍最大梯度 L1 | 无，不归一化 |
| R1 | 25% 与 75% | 无 |
| R3 | 25% 与 75% | 方向、私有边保护 |
| R5 | 25% 与 75% | R3 加弱过冲约束 |

R1/R3/R5 分别归一化强度和结构的输出梯度，按 1∶3 合成，再匹配原始融合梯度 RMS，分解项单独保留。R5 的过冲项沿用原标定，封顶后乘 0.25，然后与方向、私有边保护和原梯度项合成结构项。最终网络参数更新不保证等范数。

## 分步及重跑

```cmd
run_cddfuse_ratio_p4d2.cmd preflight
run_cddfuse_ratio_p4d2.cmd train --arm R0
run_cddfuse_ratio_p4d2.cmd evaluate --workers 4
```

preflight 核对依赖、历史 E4、旧实验清单及指标存档。train 可指定四组之一，省略 --arm 则训练四组。evaluate 需要四组 E5 均已完成。中断后重新运行 pilot，自动跳过已有完整 checkpoint 和已完成评测组，未保存的当前轮需要重跑。不同时启动多个写入进程。正式结果登记后触发索引校验和渲染。需要单独校验时执行：

```cmd
.venv\Scripts\python.exe maintain_experiment_index.py --check --render
```

## 判读

输出在 test_result/cddfuse_ratio_p4d2_v1/协议摘要下的 e5_dev 与 e5_confirm，各 160 景。只复用 D0、D6、D7 的既有 E5 逐景结果和权重指纹。每个集合分别按七组共同有限样本统计 14 项指标，使用保存的 RGB 回读 Y。overview.csv 列出分组收益和四项同时改善数量，paired_comparison.csv 按候选减参照给出逐景配对重采样区间。

1. R1−R0、D0−R0 分别检查 75% 和 50% 结构贡献与原始监督的差距。
2. R1−D0、R3−D6 分别检查基础监督和方向加私有结构保护时的比例变化。
3. R3−R1 检验方向加私有边保护，R5−R3 单独检验弱过冲项能否压低 NAB/F 并保住 QAB/F、VIF。
4. R5 与 D7 同时改变结构比例和过冲强度，不能据此单独归因。两个集合都已参与历史分析，E5 结论仅用于复筛。

## 四组从已有 E5 续训到 E7

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_cddfuse_ratio_p4d2_resume.cmd all --workers 4
```

锁定历史目录 5842114627a6。R0、R1、R3、R5 从各自 E5 恢复模型、Adam、调度器、AMP 和随机状态。先完成四组 E6 并分别评测 dev 和 confirm，再完成 E7 和两批评测。只比较同一轮次的四个 R 组。E5 断点缺失或指纹不符时停止，不会重新初始化。中断后重跑同一命令，复用已完成的轮次与评测，未保存的当前轮需重做。不要并行启动多个续训窗口。

仅检查恢复用 preflight。只运行到 E6 可追加 --until 6。若要分开训练和验证，用 train 代替 all，随后使用 evaluate。结果目录为 test_result/cddfuse_ratio_p4d2_v1/5842114627a6 下的 e6_dev、e6_confirm、e7_dev 和 e7_confirm。比较各轮的 overview.csv 和 paired_comparison.csv，优先观察相对同期 R0 的差距是否缩小。
