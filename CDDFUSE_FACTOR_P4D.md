# P4-D 原版 CDDFuse 训练损失因子消融

## 建议先运行短程筛选

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_cddfuse_factor_p4d.cmd pilot --workers 4
```

pilot 直接继承原版整图 AMP 训练的 `models/cddfuse_control_train8000_fullimage_amp_v1/seed42/epoch_004.pth`，跳过 Phase I。与 best_phase1.pth 的四个模块参数一致。脚本核验 E4 的 SHA-256，恢复模型、Adam、调度器和 AMP scaler。历史 E4 未保存随机数与数据加载器状态，八组均以 seed 42 重置 Phase II 数据顺序和增强，不能精确复现历史 E5 轨迹。文件缺失或校验失败时停止，不会回退重训。

D0 至 D7 各训练第 5 轮，共 64000 次单图前向与反向，计划 8000 个梯度累积窗口，随后直接评测 8 × 320 景。E5 只比较各组短程收益，不与 E16 并表。旧版从头训练的目录保留，新协议不读取旧版 P4-D 输出。

## 完整消融和恢复

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_cddfuse_factor_p4d.cmd full --workers 4
```

full 可独立运行，也可接续 pilot。每组从历史 E4 开始，仅训练 E5 至 E16 共 12 轮。已完成 pilot 后，还需 8 × 11 × 8000 = 704000 次训练前向与反向。E16 验证时复用历史原版 E16 在同批场景的逐景 RGB 回读指标，作为外部历史参照。没有重新训练原版。历史与新实验的训练代码版本、随机轨迹可能有差异，归因以本次 D0 至 D7 为主。历史成绩只在 E16 对应清单内比较。

可按单组分批执行，先从 D0 和 D7 检查是否出现异常。以下两条不执行验证，后续再执行 pilot 自动补齐其余组。不要同时写入同一实验目录。

```cmd
run_cddfuse_factor_p4d.cmd train --arm D0 --epoch 5
run_cddfuse_factor_p4d.cmd train --arm D7 --epoch 5
```

八组指定轮次齐备后可单独评测。epoch 可选 5、16。已完成目录将复核后复用。

```cmd
run_cddfuse_factor_p4d.cmd evaluate --epoch 5 --workers 4
```

每轮原子保存 checkpoint，含网络、优化器、调度器、scaler、Python、NumPy、PyTorch CPU/CUDA 与 DataLoader 随机状态。中断后重跑原命令，最多重做未完成的当前轮。未完成的评测目录保留，完成的组复用。协议指纹含训练脚本和依赖，修改后会切换到新目录。正式结果按训练与验证登记并触发全局索引校验与渲染。若历史条目导致全局校验失败，检查日志并保留已完成结果。可独立执行：

```cmd
.venv\Scripts\python.exe maintain_experiment_index.py --check --render
```

## 固定协议

- 启动器固定 lightglue_env、--device cuda、--metric-profile paper。preflight 核对配置、清单和 E4。smoke 使用验证景 4666 与历史 E4 参数检查各组反向、RNG 恢复、直接推理及评分，无优化器更新、不登记。
- 复用原版整图 AMP 训练入口的参数、256×256、微批 1、累积 8、seed42、Adam、学习率 0.0001 和原版分解项系数 2。Phase I 直接复用。Phase II 全部模块可训练。固定轮次评价，不按不同损失的数值选择最佳模型。
- 仅训练时使用源图掩膜和一阶导数，推理只调用原版 forward_variant 一次，用原版光学色度回彩。不做初融反馈、测试时求导、步长搜索、二次解码或输出修正。
- 复用 P4-C 的 dev、confirm 各 160 景，分别报告。两批已用于历史研究，不能当成未使用的独立测试。每项以同组共同有限场景计算，完整保留 14 项原值、均值和标准差，含 MS-SSIM。评分从保存的 8 位 RGB 用 OpenCV 回读亮度。

## 因子设计

| 组别 | 过冲 O | 方向 D | 私有投影 P |
|---|---|---|---|
| D0 | 关 | 关 | 关 |
| D1 | 开 | 关 | 关 |
| D2 | 关 | 开 | 关 |
| D3 | 关 | 关 | 开 |
| D4 | 开 | 开 | 关 |
| D5 | 开 | 关 | 开 |
| D6 | 关 | 开 | 开 |
| D7 | 开 | 开 | 开 |

D0 为训练版 G050，D7 对应 S050 的输出梯度方向。沿用 P3 各项定义，O 惩罚比双源最大欧氏梯度更强的响应，D 惩罚与可信参考梯度垂直的分量，P 保护私有边在参考方向上至少 85% 的无符号投影。掩膜仅从增强后的光学与 SAR 计算。D0 也保留原版最大强度与最大 Sobel 目标。

对每个训练样本，在 FP32 下计算强度项 I、结构项 S 和原始融合项 L0 对当前生成亮度的导数。S 以 10 倍最大梯度损失为基础，各启用附加项初始梯度 RMS 设为 L0 的 35%，权重封顶 50。将 I、S 的输出梯度分别归一化并各乘 0.5，再统一缩放到本图原始 L0 的梯度 RMS。所有系数停止梯度，用加权标量损失反传，不建立二阶图。原分解项独立加入。匹配仅约束融合输出梯度，不保证参数梯度、裁剪后优化步长或最终成图扰动一致。检查 history_e*.json 的 ref_rms、balanced_rms、optimizer_steps、skipped_windows，并避免跨组直接比较不同定义的总损失。

## 结果判读

模型在 models/cddfuse_factor_p4d_v1/协议摘要下。结果位于 test_result/cddfuse_factor_p4d_v1/协议摘要下，分 e5_dev、e5_confirm、e16_dev、e16_confirm，图片单独放在 direct_rgb 下。

1. overview.csv 查看各组相对 D0 的变化及 MI、Qabf、Nabf、VIF 四项同时改善数。E16 还提供原版参照。
2. factor_effects.csv 报告 O、D、P 三个主效应及 OD、OP、DP、ODP 四项交互。采用 ±1 编码，效应为正号四组均值减负号四组均值。Nabf 负值为改善，交互是因子对比，不能直接解释为加入某一项的净收益。
3. paired_comparison.csv 查看两两配对差值与 2000 次重采样区间。重点核对 D7−D4、D7−D5、D7−D6，分别判断在另外两项存在时 P、D、O 的边际贡献。若未见稳定收益，优先保留更简单组合。
4. 查看整体和编号区间的效应方向。编号不参与训练。单种子、历史验证场景与多指标筛选只能给出探索性证据。若 E5 和 E16 方向不同，以 E16 为准。最终论文结论仍需额外种子和独立数据验证。
