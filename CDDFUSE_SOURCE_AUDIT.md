# E5 到 E7 分源信息审查

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
audit_cddfuse_sources.cmd all --workers 4
```

可分别执行 dev、confirm。preflight 核对清单与 checkpoint，smoke 只读确认景 11362 的历史输出，不登记。启动器固定 CUDA、paper。无需训练或重新跑网络。CUDA 用于同支持区域的来源距离，CPU 线程负责读图与历史指标。每批 160 景，四个方法三个轮次，复用 1920 张归档结果。另为每景保存光学原图、SAR 亮度加光学色度、等权平均亮度加光学色度三种对照并回读评测。完成目录拒绝覆盖，重复命令可重试登记；中断后的未完成批次从头统计。

输出在 test_result/cddfuse_source_audit_v1/协议摘要/dev 或 confirm。两个集合、三个轮次单独登记。只比较同轮同清单各组，跨轮只看趋势。正式登记自动校验索引，必要时单独执行：
```cmd
.venv\Scripts\python.exe maintain_experiment_index.py --check --render
```

## 判读

- overview.csv 展示 EN、MI、SCD、Qabf、Nabf、VIF、MS_SSIM。all_metrics.csv 保留全部 14 项和诊断。模型复用历史逐图分数，每景重算 MI 和 SSIM 两个来源并核对历史总值。所有输入均为保存的 8 位 RGB 经 OpenCV YCrCb 回读的 Y。
- source_summary.csv 看 MI_O、MI_S、SSIM_O、SSIM_S、CC_O、CC_S。分源 MI、SSIM 和 CC 用全图；SSIM 两项均值等于历史 SSIM。near_S、near_O 是两种来源各自在 SAR>0 区域上与融合亮度平均绝对误差小于 0.02 的场景比例。另存 0.01 和 0.03 的敏感性结果。不能直接与此前回彩前模型浮点距离混表。
- structure.csv 同时看平坦区高频增量、双源私有结构和共享边。高频取归一化亮度减 σ=1.2 的高斯平滑，HF_S、HF_O 为侵蚀有效区内的高频相关系数，high_HF_S 为超过 0.95 的比例。flat_excess 为双源粗边幅值均处于各自最低 40%、且远离 SAR 前 2% 强响应一像素邻域时，融合高频绝对值相对光学的正增量均值。私有边投影、无向一致率、过冲比例及共享边投影沿用 P1 代理掩膜。投影比超过 1 可能代表过强增强，不能直接最大化。区域缺少 32 个像素则不计。高频相关性本身不足以区分相干斑和真实散射。
- mi_attribution.csv 区分总 MI 下降且光学 MI 增加、SAR MI 下降，以及双源 MI 同时下降等情况。paired.csv 为同轮候选减参照、逐景重采样 2000 次的区间。up 和 down 是数值方向。counts.csv 记录七种输出各项共同有限场景数。区域与整图指标支持范围不同，编号分层只作描述。
- 若某组近似 SAR 的比例降低、光学 SSIM 提高，再看其 SAR 私有边投影和方向是否维持，以及平坦区污染是否减轻。若双源同时损失，不能只用减少复制解释降分。对照用于揭示评价偏向，不能以其排名直接证明单源输出是有效融合。
