# Max-SARCap V2 更新尺度校准

V1 用冻结逐景梯度确定阈值。Shared Fusion 和 Decoder 的上限分别为 19.42 和 13.78，训练中的 SAR/O 范数比中位数约为 1.91 和 2.05，两个组各仅触发一次。

## 固定协议

- 只训练一个 V2 候选。总预算为 128 次 AdamW 更新，复用同预算 Max 的 E2-E16 初始权重、1024 个样本、顺序、随机种子 42、增强和历史学习率。完成后以输入哈希核对实际训练图像块与 Max 是否一致。
- 前 32 次更新使用原始 Max。每次以真实训练图像块计算两源梯度，batch size 为 2，累积 4 个 microbatch。先分别累积两源参数梯度，再按组求范数和 SAR/O 比值。校准期间模型随 Max 更新，参数组梯度在全局裁剪前记录。
- 第 32 次更新后冻结两个组各自的 SAR/O 比值第 75 百分位，采用线性插值，只纳入有限正比值。第 33 至 128 次更新以此为上限，沿用 V1 的 SAR 范数限幅。光学梯度、强度项、重建项、其他参数组和全局裁剪均沿用原路径。
- 校准和阈值选择完全在本轮训练数据上完成。val200 复用 Frozen E2 和同预算 Max 的逐景结果，三组按共同有限场景做配对分析。沿用 V1 验收条件。

## Windows CMD

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
"D:\anaconda\envs\lightglue_env\python.exe" -m unittest discover -s tests -p test_e2_max_sar_norm_cap_v2.py -v
"D:\anaconda\envs\lightglue_env\python.exe" run_e2_max_sar_norm_cap_v2.py --device cuda --output-root test_result/e2_max_sar_norm_cap_v2
```

可用 `--smoke` 检查单景 Max 损失和梯度限幅。正式命令包含同一次训练内的校准、限幅和 val200 评价。验证重复运行时复用已完成且哈希一致的产物。

`training/thresholds.json` 在首次限幅前记录校准规则、阈值和有效样本数。`training/gradient_trace.csv` 区分校准和限幅阶段，保留 SAR/O 限幅前后比值、触发状态、全局裁剪前后范数和 AdamW 实际组步长。有效干预率以第 33 至 128 次更新为分母。`val200/decision.json` 同时报告验收结果和两个组的实际触发率。
