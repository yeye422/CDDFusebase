# RJRF-B-V1 快速训练筛选

RJRF-B-V1 检查在 CF1-E04 的 Base 路径引入双变量响应曲面后，能否提高光学侧结构一致性，同时保留 SAR 信息和原有边缘表现。DPCA 分源诊断发现，仅替换一半 Base 时，光学侧 MS-SSIM 增加约 0.061，SAR 侧 MI 和 VIF 分别下降约 39% 和 19%。首轮用原 CF1-E04 作为静态参照，新增 CF1-FT 和 RJRF-B 两组。

## 模型和训练

RJRF-B 继承 CF1 的光学 Base 锚定和两个 Value 投影。新 Base 修正项由原幅值线性路径和双变量曲面共同产生。曲面使用 64 通道、5×5 双线性查表、一张静态曲面和四张区域基曲面，每八个通道共享一组中心化 Softmax 权重。条件来自两路 Base 和两路 Detail 的 3×3 局部活动。表和区域系数在 FP32 下计算。区域末层零初始化，四张基曲面按标准差 0.01 独立初始化。线性层使用原 `transform[1]` 与 `compress` 的对应权重乘积初始化，末端 1×1 卷积为单位映射。新模块的初始输出通过暖身校验。

输入尺度使用固定训练 64 景的所有像素，逐通道计算六路特征绝对幅值的第 75 百分位，下限为 `1e-6`，保存为冻结缓冲区。校准临时文件在 256×256 场景上约占 6 GiB，正常结束后自动清理。暖身从固定 4,000 景中最多执行 500 次优化器更新尝试，仅对齐原 Base 修正项。16 景暖身检查使用验证清单第 201–216 景，保存逐指标均值和有效覆盖率。若出现非有限成图、MI/FMI/VIF 或 SAR MI/VIF 回撤超过 10%，或 QAB/F 回撤超过 5%，当前版本停止。其余情况要求修正项平均相对 RMS 不超过 5%，或完整 Base 相对 RMS 不超过 5% 且上述信息指标、QAB/F 回撤分别不超过 5%、2.5%。这些是暖身工程阈值，正式筛选门槛见下文。

两组正式训练均冻结 Encoder、LWPD 和 Detail Fusion 参数。Detail Fusion 对 Base 输入保持可微。两组都训练各自的 Base Fusion、Decoder 和 CF1 成图头，使用 CF1 原始裁剪前成图损失及配置中的 Sobel 梯度权重。AdamW 的 Base 和 Decoder/成图头学习率分别为 `1e-4`、`2.5e-5`，weight decay 为 `1e-4`，梯度裁剪为 `1.0`。每张图使用 256×256 训练裁剪，batch size 2，累积 4 个 micro-batch，种子 42。相同轮次使用相同样本顺序、裁剪和增强序列。暖身与正式训练分开记录更新，正式训练从暖身后的模型权重启动，重新初始化优化器及 scaler。

## Windows CMD

P0 对独立双线性实现、边界坐标、原 CF1 初始输出、Detail 输入梯度、冻结状态和 checkpoint 往返做检查。正式 P0 对两组各执行两个实际批量配置的累计更新，选择共同通过的 FP16、BF16 或 FP32。`--smoke` 只用一景检查，正式训练使用完整 P0 保存的精度。训练遇到非有限前向立即停止，FP16 被 scaler 跳过的更新单独计数，每阶段要求至少 99% 的尝试有效。

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
set "RJRF_PYTHON=D:\anaconda\envs\lightglue_env\python.exe"
"%RJRF_PYTHON%" -u audit_rjrf_preflight.py --device cuda --smoke
"%RJRF_PYTHON%" -u audit_rjrf_preflight.py --device cuda
"%RJRF_PYTHON%" -u run_rjrf_frozen.py warmup --device cuda --seed 42 --max-steps 500
"%RJRF_PYTHON%" -u run_rjrf_frozen.py train --device cuda --seed 42 --arms CF1-FT RJRF-B --epochs 2
"%RJRF_PYTHON%" -u run_rjrf_frozen.py trend --device cuda --epochs 1 2 --offset 200 --limit 200
```

若第 2 轮已达标，直接做第 2 轮的同预算对照和 val1000 验证。预算对照从该轮 CF1-FT checkpoint 继续使用原融合损失，补足 RJRF-B 包括暖身在内的有效优化器更新数。它控制总更新数，暖身和正式训练的目标函数仍分别记录。

```cmd
"%RJRF_PYTHON%" -u run_rjrf_frozen.py budget --device cuda --epoch 2
"%RJRF_PYTHON%" -u run_rjrf_frozen.py validate --device cuda --epoch 2 --limit 1000
```

若第 2 轮存在正向趋势或两组接近，且有继续筛选的依据，可从已有 checkpoint 延长到第 4 轮。

```cmd
"%RJRF_PYTHON%" -u run_rjrf_frozen.py train --device cuda --seed 42 --arms CF1-FT RJRF-B --epochs 4
"%RJRF_PYTHON%" -u run_rjrf_frozen.py trend --device cuda --epochs 4 --offset 200 --limit 200
```

第 4 轮若达标，将同预算和验证命令的 `--epoch` 改为 `4`。若 `screening.json` 标记 `boundary_candidate`，相应两条命令均加 `--allow-boundary` 可进行边界确认。交互录入静态参照差值可使用 `run_rjrf_frozen.py screen`。

## 筛选标准

- 相对同批 CF1-E04，MS-SSIM、CC、SSIM、SCD 最小增量依次为 `0.015 / 0.025 / 0.005 / 0.050`。要求至少两项达标且包含一项 SSIM 类指标。PSNR 的 `+0.30 dB` 单独报告。
- 总 MI、FMI、VIF 以及 SAR MI、SAR VIF 各允许最多回撤 1%，QAB/F 最多回撤 0.5%，NAB/F 不得上升。MS-SSIM 固定使用 CF1 的有效集合。val200 复用通过来源核查的原 DPCA 参照，集合为原 121 景。候选若丢失其中任一场景，综合筛选不通过。val1000 锁定该验证集上 CF1 的有限集合，复用已核查的 200 景并补评其余场景。
- 相对同轮 CF1-FT，至少一项结构增量达到 MS-SSIM 或 SSIM `+0.003`、CC `+0.010`、SCD `+0.020`，且逐景配对的 95% bootstrap 区间下界为正。信息指标采用同样的百分比容限，NAB/F 允许最多绝对增加 0.001。确认阶段对标准及同预算 CF1-FT 均检查该门槛。
- 如果前两轮同一总 MI、VIF、SAR MI 或 SAR VIF 回撤均超过 5%，停止当前配置。边界候选要求两项结构指标达到各自目标的 80% 且包含一项 SSIM 类指标、信息回撤在各自容限的两倍内、NAB/F 增量不超过 0.001，并满足相对 CF1-FT 的增量要求。边界确认仍按正式门槛判定。

训练权重、配置、暖身报告和逐轮日志位于 `models/e2_rjrf_b_v1/seed42`。每轮保存模型、优化器、scaler、历史和随机状态，完成同轮 checkpoint 后可以恢复下一轮。验证保存到 `test_result/e2_rjrf_b_v1` 的各轮独立子目录，包含 14 项总指标、12 项分源指标、配对区间、MS-SSIM 有效场景、裁剪率、曲面与成图路径诊断、时间与显存、权重和清单的 SHA-256。完成阶段后登记实验并刷新索引。
