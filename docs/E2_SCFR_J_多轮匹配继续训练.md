# SCFR-J 与 V2-H 多轮继续训练

P1 的停止决定适用于单独优化成图头。本轮从各自已完成的第 1 轮权重继续，比较原 V2-H 与完整 SCFR-J 的第 2、3、4 轮。两组沿用各自的训练目标。SCFR-J 加载原分源恢复头和两项已标定的权重。

第 1 轮的 V2-H checkpoint 含 AdamW 和随机数状态，SCFR-J 的模型及恢复头文件只含权重。当前可执行方案在第 2 轮开始时为**两组同时新建 AdamW 并统一设定随机种子**，保留所有可用模型及恢复头权重。第 2 轮起的 checkpoint 保存 AdamW 和随机数状态，第 3、4 轮从各自上一轮恢复。结果登记为 `matched_adamw_restart`。没有 `--restart-adamw` 时，脚本要求两组首轮文件均提供状态，缺失时退出。

每轮使用原固定 8000 对训练样本，两个实验组共享同一轮的数据顺序与增强种子。batch size 2、累积 4 次、每轮 1000 次更新。网络按首轮相同的联合训练参数组更新，沿用各组原学习率、梯度裁剪、权重衰减和 BF16 前向与 FP32 损失配置。

## Windows CMD

在 `D:\#imageInfusion\CDDFuse` 运行一条命令，依次完成三个配对轮次及各轮的固定 val200。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" run_e2_scfr_matched_continue.py --device cuda --restart-adamw --through 4
```

用 `--through 2` 可先完成第 2 轮再查看结果。之后使用 `--through 3` 或 `--through 4` 会复核并复用已完成的轮次。每轮训练和验证结果分别落盘并自动登记。

## 结果判读

- `models/e2_scfr_matched_continue_v1/matched_adamw_restart` 保存各轮训练记录、固定顺序清单及续训 checkpoint。损失日志的 `total` 是 V2-H 输出损失，`optimized_total` 在 SCFR-J 组还包含加权分源恢复损失。
- `test_result/e2_scfr_matched_continue_v1/matched_adamw_restart` 保存各轮固定 val200 的 14 项指标、分源指标、配对区间及 E2-E16 固定 MS-SSIM 覆盖。历史首轮结果复用逐景存档。
- `matched_pairs.json` 比较同轮 SCFR-J 与 V2-H，也报告各组相对首轮的变化。重点检查 SCFR-J 的 Nabf、光学 MI/VIF 和双源保真是否保持，以及结构优势是否随轮次扩大。第 2 轮的结论应注明两组共有的 AdamW 重置条件。
