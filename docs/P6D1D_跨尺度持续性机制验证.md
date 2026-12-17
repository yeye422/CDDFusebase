# P6-D1-D 跨尺度结构持续性机制验证

## CMD

~~~cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_cddfuse_p6d1d.cmd all
~~~

启动器固定 lightglue_env、CUDA、paper。默认只跑 E5 开发集。check 读取父协议、权重、历史 RGB 和逐景指标并验证 E4 恢复。smoke 只用同一 E4 在 4666 检查六组接口，不注册。train 只训练三个新组，evaluate 只评价。单进程重复原命令可复用已完成训练组和逐景缓存，未完成的一轮从头运行。选型完成后才使用确认集。

~~~cmd
run_cddfuse_p6d1d.cmd evaluate --cohort confirm
~~~

## 配对控制

| 组 | 系数规则 | 来源 |
|---|---|---|
| D0 | 原始 Max | C0，原 B0 |
| D1 | SAR 原尺度和 σ=1.2 尺度方向绝对余弦 c，α=0.2+0.8c | C4 |
| D2 | D1 方向，输出端结构梯度范数匹配 Max | C5_C4 |
| D3 | 固定 α=0.8662 | C4 的训练逐景区间均值四位小数 |
| D4 | 逐景活动区内 C4 的平均 α | 同一当前输出计算，停止梯度 |
| D5 | 逐景活动区内对 C4 系数无放回随机置换 | 独立 CUDA 生成器，种子 20261221 |

D0–D2 复用 P6-D1-C 的 E5 权重、dev64 原始 RGB、逐景分数、扰动记录。确认集需要六组都推理，无需重训。所有方法按同一清单共同有限景重新汇总。D3–D5 从相同原版 E4 恢复模型、Adam、调度器。三组各一轮 1024 对、8 次累积、128 次更新，FP32、seed42，校验增强内容和顺序与原档一致。保留原始最大亮度、分解损失和推理图。诊断只用于解释，不修改输出。

活动区要求 SAR 有效且光学幅值 o < 当前融合幅值 g < SAR 幅值 s。只在此区替换 α。结构损失为 (1−w)|g−o| + w|g−s|，w=(1+α)/2，区间内导数为 −α。外部和端点保持原 C4 计算，避免改变绝对值折点处的子梯度。D4、D5 保持的是各自当前网络输出下的区间均值，并非不同训练轨迹之间逐景相等。D5 保留区间系数多重集，但也会改变空间平滑性和局部响应分布。不能仅凭 D1 优于 D5 判定网络识别真实散斑。

## 结果判读

- models/cddfuse_p6d1d_v1/协议哈希/组名 下 history_e5.json 记录更新与裁剪次数。window_log 指向逐窗口 JSONL，同名 CSV 记录每景 c4_alpha、interval_alpha、c4_std、interval_std、alpha_mae、alpha_corr 和梯度范数。常量或空区间时相关列用 0 占位，解释时应排除。match_error 是 D4/D5 的均值匹配误差。probe.csv 的 *_c4 和 *_candidate 比较当前权重下原 C4 与实际候选的模块梯度。
- test_result/cddfuse_p6d1d_v1 下 comparison.md 为主表。paired_comparison.csv 与 contrasts.csv 提供 14 项和分源指标、共同景数、按景 2000 次重采样区间及 D0 分层结果。核心差值为 D1−D3、D1−D4、D1−D5，Nabf 负值为改善。joint.csv 和 trials.csv 复核过冲、投影及点线响应。
- 先看 D1 是否超过 D3，再看 D4 是否复现收益，最后检验打乱的 D5。若仅优于 D3，不能认定局部条件有独立贡献。若打乱后表现接近，暂缓机制主张，检查区间覆盖与参数裁剪。区间跨零不能证明等效。优先检查 MI、VIF、SCD、Nabf，保护 Qabf、MS-SSIM 与分源结构。场景配对区间不覆盖训练及置换随机性。单种子 E5 只用于筛查，结论需另一置换种子和独立场景复核。
