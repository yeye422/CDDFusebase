# 完整 DCR-V3.2 匹配实验

DCR-Lite 的 P1 和 val200 结果保留在提交 51be1c2 对应的路径。此次状态引导版使用 models/e2_dcr_v32_full_state_v2 和 test_result/e2_dcr_v32_full_state_v2。两组都从成熟 LWPD-E2 加载相同的 Encoder/LWPD，融合与重建模块重新初始化，图像域监督与公共损失权重共享。DCR-J 额外计算内部尺度一致性。

## 冻结实现

- 粗、中、细尺度的分源 Base/Detail 特征分别为 16/32/64 通道。粗尺度 Detail 用两次掩码归一化高斯降采样统计平方值，再开方得到逐通道 RMS。BSC 的门控细节反馈作用于同源 Base。跨源输入包含两路特征及归一化后的差、乘积，由 64 通道的两个 Restormer 块建模。
- CDF-M 接收上采样 BSC 隐特征和基础图像。CDF-F 接收中尺度隐特征、逐级上采样的 BSC 隐特征和中尺度重建图。两级 CDF 均包含双源 Base/Detail、膨胀率 1/2/3 的深度卷积和残差细化，逐级生成有符号残差。基础头输出 1.2 × sigmoid(z) − 0.1。
- 基础局部均值以双源均值中点为目标。保留已记录的活动感知基础对比度区间。基础关系按局部与整张粗尺度图各半汇总，联合阈值 0.90，反相锚定阈值 0.75，子项总系数 0.1。细节方向系数为 0.05，能量区间为 0.75 × max(q_O a_O, q_S a_S) 至 1.05 × max(a_O, a_S)。保留条件限权、静默门控和反相锚定。两组保留原始光学输入，只屏蔽无效 SAR。有效区计算融合损失，无效区输出确定性回退到光学亮度，训练日志中的 L_invalid 为可反传的零。
- 基础、中、细尺度分别使用 7×7、9×9、13×13 重叠窗口。各尺度活动阈值由 32 个训练 patch 的双源有效非零活动量 P25 标定。基础、细节、互补关系的目标梯度预算为 1:1:0.25。每类先取可用范数比的中位数，再在四类的对数范数比中位数上按相同规则汇总。校准文件同时保存原始类别统计、同一预算下的算术平均权重及其与稳健权重的比值。
- P1 冻结 Encoder/LWPD 训练 3 轮。P2 续训 12 轮，解冻共享骨干并重启 AdamW。重建学习率从 1e−4 起步，联合第 6 轮后各组学习率按余弦降至初值的 20%，可选延长阶段保持该值。训练日志保存每轮实测耗时、实际学习率和各损失在重建部分、共享骨干上的加权及原始参数梯度范数。

## Windows CMD

一条命令运行 P0、P1 三轮、P2 十二轮、第 1/2/3/6/9/12/15 轮 val200 和跨轮趋势。

```cmd
"D:\#imageInfusion\CDDFuse\run_e2_dcr_v32_full.cmd"
```

若只跑到 P1，将 p1 加在命令末尾。任何阶段失败都会停止，重新运行同一命令可复用已完成的校准、训练 checkpoint 和验证结果。默认使用 D:\anaconda\envs\lightglue_env\python.exe，其他 CUDA Python 可通过 DCR_PYTHON 指定。

首次 smoke 复用一个真实 256×256 的 QXS 训练图块，分别执行 P1、P2 的 Batch=2、累积 4 次反向。控制台记录峰值显存、耗时与梯度。校准后再次执行同一命令会读取冻结权重，便于检查各组的实际加权梯度。

P0 的源图解析对照在固定 val200 上运行。基底以两源均值和标准差的均值为目标，分别搭配逐像素带符号绝对值最大细节和活动加权、反相协调细节。带 --with-analytic 的验证复用解析对照的逐景指标，解析对照、候选、成熟 E2-E16、V2-H R4 及外部方法统一执行光学回退后裁剪量化。--with-analytic 只增加参与对照的方法。按指标取当次所有方法共同有限场景。P0 训练 patch 校准与 val200 解析分数分别归档。

trend 对指定的所有轮次和两个训练组取 MS-SSIM 有限场景交集。总体、光学侧和 SAR 侧各自固定一份名单，并记录覆盖数、排除场景和输入文件哈希。每次验证另复制成熟 E2 固定有效集，并记录各方法对该固定集新增的无效场景及数量。可以在 P1 验证完成后先运行 --epochs 1 2 3，完整曲线另用七个轮次生成。

成熟 E2-E16 与 V2-H R4 复用已有 checkpoint 在所需验证集重新推理计分。已有外部融合图时，可运行 baseline --baseline-tag external_v1 --external METHOD=GRAY_DIRECTORY --device cuda，目录需提供该 split 所有 scene_id.png 的原尺寸灰度图。后续 validate 和 trend 使用同一个 --baseline-tag。历史 test1000 外部图集属于另一 split。

使用 extend 可追加 4 轮联合训练，延长至全局第 19 轮。完整验证和分量移除先运行 baseline --full --device cuda，再运行 validate --epoch 15 --full --ablation --device cuda。按实际选中的 checkpoint 调整轮次。所有规模及对照组合统一采用光学回退后的正式评价协议。

## 第 9 轮独立 val800 确认

P2 完成后，固定 DCR-J 与 E2-J 的全局第 9 轮，并与成熟 E2-E16、V2-H R4 配对比较。按原始 val1000 顺序排除开发 val200，保留其余 800 景。四组沿用光学回退与 reference_v2_candidate_with_paper_fmi 协议，按指标取共同有限场景。输出包含逐景综合和分源指标、配对 95% 置信区间、成熟 E2 固定 MS-SSIM 有效集、新增无效场景及尺度诊断。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" "D:\#imageInfusion\CDDFuse\confirm_e2_dcr_v32_val800.py" --device cuda
```

结果保存于 test_result/e2_dcr_v32_full_state_v2/epoch_009/val800_holdout。同一命令重跑会核验已完成报告的哈希并补登记。依据独立确认中的结构增益、信息保真与 SAR 分源结果决定后续 test1000 或监督修订。第 9 轮由 val200 预选，val800 保持固定确认用途。

## 阶段 1：Base / Detail 无训练归因

在开发 val200 上固定 DCR-J 第 9 轮的预测金字塔。四组只做分量替换，沿用同一 PCR、光学回退和评价口径。E2-J 第 9 轮、成熟 E2-E16、V2-H R4 与 DCR-J 第 9 轮的 checkpoint 身份由 val200 和独立 val800 归档交叉校验。

| 组别 | Base | Detail |
| --- | --- | --- |
| A | DCR 预测 | DCR 预测 |
| B | DCR 预测 | 逐像素 Signed Max |
| C | 方差保持型 | DCR 预测 |
| D | 方差保持型 | 逐像素 Signed Max |
| E | 方差保持型 | 复用已有 Polarity Weighted 逐景分数 |

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" "D:\#imageInfusion\CDDFuse\diagnose_e2_dcr_v32_base_detail.py" --device cuda
```

输出位于 test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_base_detail_p0_v1。A–D 各保存 200 张灰度图。配对报告按每项指标的五组共同有限场景比较，包含 14 项常规指标、分源指标、场景数和配对 95% 置信区间。用 B−A 和 D−C 检查更换 Detail 的表现，用 C−A 和 D−B 检查更换 Base 的表现。C 直接复用 A 的预测残差，归因范围是固定预测分量上的替换。

能量报告分中、细两级。分别计算注入 PCR 的残差，以及同一张最终评分图重新分解得到的有效残差。逐景记录融合与两源 RMS、相对两源的保持率和有效支持数。区域沿用各层已标定的活动阈值，主导区域要求一侧活动且 RMS 至少为另一侧的两倍，负相关区域要求双源活跃且相关系数小于零。五类区域允许重叠，缺少支持的场景不进入对应配对统计。

建议先对照 FMI、Qabf、Nabf 和 SAR 主导区域的细节保持率，再根据 B−A 和 C−A 的结果决定是否进入方向权重诊断。重跑同一命令可校验已归档的文件并补登记。

## Base 校正强度扫描与扩展确认

固定 DCR-J 第 9 轮的预测残差 R1、R0，将预测 Base 沿方差保持型 Base 方向插值。A0–A4 的 α 依次为 0、0.25、0.50、0.75、1.00。开发 val200 复用已核验的两个端点逐景分数，新增三个中间强度。报告对各指标统一使用五组共同有限场景，保留光学与 SAR 的分源指标和相对 A0 的配对 95% 置信区间。成图状态依赖的残差仍由原有 Base 预测得到，扫描测量固定残差条件下的末端校正。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" "D:\#imageInfusion\CDDFuse\diagnose_e2_dcr_v32_base_alpha.py" scan --device cuda
```

在 val200 上比较 CC、SCD、MS-SSIM、MI、FMI、VIF、Nabf、PSNR 与双源 SSIM，再选定一个非零 α。以下命令以 0.50 为参数示例。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" "D:\#imageInfusion\CDDFuse\diagnose_e2_dcr_v32_base_alpha.py" confirm --alpha 0.50 --device cuda
```

confirm 在批量评分前保存唯一候选及开发报告哈希。它复用 val800 的原 DCR-J、E2-J、成熟 E2-E16 和 V2-H R4 逐景分数，只新增所选候选的推理。该数据集已用于原 DCR-J 的模型确认，本轮属于预先冻结的扩展确认。两阶段分别写入 val200_base_alpha_v1、val800_base_alpha_v1，冻结记录写入 base_alpha_choice_v1。完成后再次运行同一命令会校验归档并补登记。可学习门控的设计由扩展确认结果决定。

## Base 三因素解耦

沿用已冻结的 α=0.50 作为固定校正参考。在开发 val200 固定 DCR-J 第 9 轮的 R1、R0，逐项替换粗尺度有效区上的全图统计。B1 只替换均值，B2 只替换标准差，B3 只替换归一化空间分布，B4 使用完整的双源标准差匹配 Base。目标标准差为两源标准差的算术平均。B0、B4 和 α=0.50 复用已归档逐景分数。本轮新增 B1–B3 推理。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" "D:\#imageInfusion\CDDFuse\diagnose_e2_dcr_v32_base_factors.py" --device cuda
```

DCR Base 标准差不超过数值保护阈值时，B2 回退至 DCR Base。参考形状沿用现有双源标准差匹配的反相退化处理；参考仍接近平坦时，B3 保留 DCR Base。报告记录每景的有效像素数、实际均值、实际标准差、与 DCR Base 的空间相关性及回退状态。

输出位于 test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_base_factors_v1。逐景评分、配对差和 95% 置信区间均包含综合与光学/SAR 分源指标。joint_nonadditivity.csv 记录完整校正相对 B0 的增益减去三个单因素增益之和。该统计量反映净非加性，四组替换结构只支持合并估计交互贡献。选定后续组合后再进行 val800 扩展确认。

## DCR-V4 开发前的免训练归因

P0 和 P1 固定使用原 val800 holdout。P0 复用成熟 LWPD-E2 Epoch 16 的逐景分数，并新增 E2-J、DCR-J 全局 Epoch 15。P1 将成熟 E2 与 DCR-J Epoch 15 的最终预测统一做掩码一致的 Gaussian–Laplacian 分解，再交叉替换实际成图分量。两个端点直接沿用原预测评分。单景检查验证金字塔重建误差不超过 1e−6。

| 组别 | Base 来源 | Detail 来源 |
| --- | --- | --- |
| A0 | 成熟 E2 | 成熟 E2 |
| A1 | DCR-J Epoch 15 | 成熟 E2 |
| A2 | 成熟 E2 | DCR-J Epoch 15 |
| A3 | DCR-J Epoch 15 | DCR-J Epoch 15 |

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" "D:\#imageInfusion\CDDFuse\diagnose_e2_anchored_dcr.py" --device cuda
```

输出分别写入 epoch_015/val800_final_v1 与 epoch_015/val800_e2_dcr_cross_v1，沿用光学回退、原评价协议和共同有限场景。报告包含逐景综合指标、分源指标、配对 95% 置信区间和相对成熟 E2 的 MS-SSIM 新增无效场景。交叉组记录两份 checkpoint 和哈希。

P1 的 screening.json 对 A1 和 A2 分别给出每项判断。CC、SCD、MS-SSIM 要求配对均值达到 +0.020、+0.050、+0.010，且置信区间下界大于零。SSIM 的置信区间上界须大于等于零。PSNR、MI、FMI、VIF、Qabf 的均值差下限依次为 −0.2 dB、−0.05、−0.005、−0.010、−0.005，Nabf 的均值差上限为 +0.003。A1 通过则评估 E2 锚定的 Base 残差分支；只有 A2 通过则调查 DCR Detail；两者均未通过则停止当前组件组合路线。

P1 完成后，可用同一命令在 --device 前加 scan，固定成熟 E2 Detail，只测试混合 Base 的 α=0.25、0.50、0.75，复用 A0 和 A1 的逐景分数。该扫描与 P0/P1 使用相同 val800，用于判断趋势。可训练残差分支和后续正式测试在筛选后决定。

## 原始 E2 监督的匹配归因

A1、A2 未通过综合筛选后，使用 E2-H、DCR-H 补齐监督对照。两组分别复用 E2-J、DCR-J 的初始化方法，只从成熟 E2 加载同样的 Encoder/LWPD，重新初始化并训练融合重建部分。Encoder/LWPD 全程冻结。第 1、2 轮分别与已归档 J 组核对 8000 景的场景顺序，沿用相同种子、增广、有效批量 8、AdamW 和重建学习率 1e−4。

采用成熟 E2 checkpoint 的原始目标。融合项为强度加 10 倍梯度，另加 0.1 倍双源重建项。E2-H 使用原生 Decoder 单源重建；DCR-H 通过共享的多尺度解码头重建每个源，同一源的编码特征填入两路输入。该适配只用于源重建，P0 检查融合输出与对应原架构逐值一致。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" "D:\#imageInfusion\CDDFuse\run_e2_dcr_h_attribution.py" --device cuda
```

默认命令各训练 1000 次更新，完成第 1 轮固定 val200 配对评估，复用同轮 E2-J、DCR-J 与成熟 E2 的逐景分数。参数 p0 只检查单批前反向。第 1 轮结果出来后，可用 p2 --arm DCR-H 续到 2000 次更新，或为两组各指定一次 --arm。只有同轮两组 H 都有结果时，才生成完整 2×2 交互表。继续阶段同样保持 Encoder/LWPD 冻结。

模型与报告分别写入 models/e2_dcr_h_attribution_v1 和 test_result/e2_dcr_h_attribution_v1。逐景综合指标、光学/SAR 分源指标、配对 95% 置信区间和固定 MS-SSIM 覆盖均保留。四组齐备时报告原始 E2 监督下的架构差、DCR 监督下的架构差、各架构的监督差及差中之差。J 组的 DCR 特有尺度一致性项属于原训练协议，解读交互时需要计入该差异。

## 成熟 E2 的两项免训练机制验证

实验 A 直接使用成熟 LWPD-E2-E16。保留原光学独有方差筛选、SAR 结构与强散射保护、20% 面积上限，新增 BaseSub。BaseSub 在相同支持区内施加低通光学与低通融合图之差，空间掩码仍可能在边界产生高频变化。BaseSub、DetailSub、FullSub、DetailAdd 与 SparseAmp 共用逐景 RMS 剂量，按裁剪后的 FP32 成图计算，原始与实际干预 RMS 都受 0.01 预算约束。按指标取匹配剂量组共同有限场景。成熟 E2 筛选继承原探针的结构门槛、综合信息下限及光学约束，同时要求相对成熟 E2 的 MI_S、VIF_S 配对 95% CI 下界分别不低于 −0.05、−0.01。V2-H 仍有独立入口作为辅助对照。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" "D:\#imageInfusion\CDDFuse\run_e2_substitution_probe.py" --base LWPD-E2-E16 --device cuda
```

A 的输出位于 test_result/e2_substitution_probe_v2_e16。优先查看 matched_rms_comparison.csv、screening.json、spatial_support.csv 和预览中的原图与替代区域。

实验 B 将均值、标准差、空间模式和完整双源标准差匹配迁移到成熟 E2 的粗尺度 Base。Gaussian–Laplacian 分解和重建共用掩码，固定成熟 E2 的两级 Detail，所有变体的无效区沿用原 E2。A 和 B 使用相同的固定 val200、评分实现及裁剪量化口径。A 归档存在且协议、哈希通过核查时，B 复用 A 的原模型逐景分数。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" "D:\#imageInfusion\CDDFuse\diagnose_e2_e16_base_factors.py" --device cuda
```

B 的输出位于 test_result/e2_e16_base_factors_v1。对照各组的 paired_comparison.csv、base_statistics.csv 和 MS-SSIM 共同有限场景数。两条命令均支持 --smoke，仅检查首景。A 与 B 分别提供局部稀疏替代及低频空间模式重组的证据，特征域 CSSF 的开发取决于综合保真、分源结构与伪影结果。

## Optical Base E2 冻结机制诊断

固定历史真实双源重建诊断所用的 Optical Base E2 Epoch 16（models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth），核对 checkpoint 和原划分的哈希。此前成熟 LWPD-E2 ablation 的 Epoch 16 使用另一个 checkpoint。此处复用已冻结的 val32（val200 的子集）和 val800 清单，FP32 推理，8-bit 裁剪，沿用 reference_v2_candidate_with_paper_fmi。test1000 不参与融合评价。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" "D:\#imageInfusion\CDDFuse\run_e2_frozen_mechanisms.py" all --device cuda
```

- audit 统计各 split 的边界连通零值、内部零值和膨胀覆盖；只对与边界 8 连通的零值做 2 像素椭圆膨胀，保存有效域掩码。test 仅做原始 SAR 几何统计。val32 输出逐景基准分数及散射、边缘、纹理和内部零值 ROI 候选。
- decoder 记录单源重建与融合的有符号边缘传递、四块的 LN/MDTA/GDFN 及残差响应、通道统计与注意力/门控响应。以各源高通 Detail 构造扰动，先记录穿过 Detail Fusion 的增益，再在 Decoder 入口配平 RMS。有限扰动采用融合 Detail RMS 的 1%、3%、5%，并计算相同方向的局部 JVP 和相对单源响应的有向投影。历史四景可用 decoder --cohort fixed4 核查。
- relation 在同一个半分辨率 Haar 特征网格比较 R0/R1/R2/R3a/R3b/Rold 与 R4 两类负对照。位移搜索采用原软互惠框架，另报告不带新权重的 R3b 对照。试验沿横纵轴施加 0–3 个网格像素位移，搜索半径为 1、2。配对网格可能已有真实配准误差，位移误差按所施加的合成位移相对该网格计算。可另外用 relation --cohort val200 确认趋势。
- relation 可提供 --roi-manifest 计算带人工核对的点/线 ROI 覆盖、散斑响应、AUROC 与 Fisher。文件格式为 {"rois":[{"scene":"220","label":"line","xyxy":[10,20,40,50]}]}，坐标位于原图，半开区间，有效标签为 line、point、speckle、water_shadow、misaligned。没有手工 ROI 时，归档只给未标注分布和合成位移结果。
- substitute 使用输入 LWPD Detail 的条件方差排序构建 Causal 区域，用融合图参与计算的 FWL 型缺口做代理 Oracle，并对同一合格支持做固定种子的排序打乱。面积上限为 5%、10%、15%、25%、40% 。特征预算为融合 Decoder 输入 RMS 的 5%、10%、20%，记录实际剂量及未配平场景。特征替代与图像替代另按输出 RMS 配平。SAR 强散射和结构保护约束输入选区，另记录 Decoder 输出在保护区的响应。历史加性实验只作为异协议背景，配对报告使用当前 B0 和各组共同有限场景。
- 替代初筛把 Qabf 的“不明显回撤”定义为差值不低于 −0.005。正确选区还须在 CC、SSIM 或 MS-SSIM 至少一项上有相对打乱对照的正向配对证据。该标准用于筛选冻结探针。

输出写入 test_result/e2_frozen_mechanisms_v1，每阶段单独归档。任一阶段可单独运行，将 all 换为 audit、decoder、relation 或 substitute。各入口的 --smoke 只检查一个场景，完整批量推理或掩码统计由上面的 CMD 启动。

## 冻结机制诊断复查

初版 relation_val32 中 R3 的几何输入取自高频 Detail 的二次 Haar LL，实际接近零。修复版以 LWPD 之前的共享特征构造几何描述，仍在原半分辨率网格上使用原匹配、搜索、拒配与负对照。Rold 继续使用原 LWPD Detail 的 Haar 高频描述。逐景保存双源共享特征与 Detail 的输入和四个子带 RMS、描述子 RMS、0–3 网格像素位移的覆盖与 EPE。仓库默认 ROI 来自对四个光学/SAR 图对的目视圈选，10 个弱标注框覆盖点、线和散斑纹理，统计用于探索性诊断。经复核后的 ROI 可用 --roi-manifest 替换。

Decoder 按原始融合成图的分源 SSIM 锁定 22 景 SAR 相似性占优、10 景光学相似性占优。分别缩放 Block1 GDFN、Block3 MDTA、Block4 MDTA 及 Block1 GDFN + Block3 MDTA 的残差分支。α 从 0 到 1 每 0.25 一档，α=1 复用归档的原图评分和边缘传递指标。两组独立统计逐景综合与分源指标、光学和 SAR 边缘传递、配对 95% CI 及 MS-SSIM 固定有效集。输入统计另列 LWPD 特征能量、三方向门控和融合特征能量。组别名称只表示基准输出的相似性关系。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" "D:\#imageInfusion\CDDFuse\run_e2_frozen_followup.py" --device cuda
```

默认依次执行关系与 Decoder 复查。两项均可单独运行，在 --device 前指定 relation 或 decoder。加 --smoke 只核查一景。输出写入 test_result/e2_frozen_mechanisms_v2。先检查修复后的 R3 接受率以及有匹配时的 EPE，再结合 Decoder 的同组配对差异判断读出干预是否改善光学边缘并守住 SAR 保真。

## 条件化双源读出与 R3 阈值复查

输入端预测器在原 val32 的 22/10 分组上固定阈值与方向。检查光学/SAR Detail RMS 和其比例、Base RMS 比例、两路平均与三方向 LWPD 门控。提交 val800 推理前写入 readout_rule_val32/rule.json。val800 的标签由原始融合的光学与 SAR SSIM 排序产生，仅供事后检验方向和阈值。记录各输入量的 AUC、Bootstrap 95% CI、准确率和双源召回。

读出对照为原始、固定 0.75、自适应三组。自适应固定使用光学 Detail RMS 的 val32 阈值，预测为 SAR 相似性占优时取 0.75，预测为光学相似性占优时取 1.0。只缩放冻结模型的 Block1 GDFN 残差。三组使用相同的 val800 与评分规则，保留同一批有限场景上的综合、分源及新增无效 MS-SSIM 结果。场景级自适应的候选集合由两个固定强度构成。

R3 在原 val32 保持描述子、软互惠、半径 1、空间一致性和二维合成错位。逐景拆开 top-second、top-median 的拒绝数、重叠、空间一致性拒绝。相对门槛由分差除以 top，固定为 0.10 和 0.20，原绝对门槛仍为 0.01 和 0.02。对照包含历史匹配器、零位移和未加门槛的 R3 加权匹配。报告接受率、接受匹配 EPE、所有像素 EPE，并保留共同接受点的支持数。接受率和接受 EPE 的改善需在各自配对置信区间得到支持，共同接受场景不足时判为未确认。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" "D:\#imageInfusion\CDDFuse\run_e2_frozen_conditional_readout.py" --device cuda
```

默认运行两项冻结诊断。可在 --device 前指定 readout 或 relation 独立运行；--smoke 仅做单景检查。结果写入 test_result/e2_frozen_mechanisms_v3。它们用于决定是否需要后续训练。

## 反向条件化读出正式重放

沿用冻结的 Optical Base E2 Epoch 16 和已有 val800。反向策略保留 val32 冻结的光学 Gate Mean 原始精度阈值 0.6553876101970673，预测光学相似性占优时缩放 Block1 GDFN 残差至 0.75，其余场景保持 1.0。重放同一批 val800，结果用于复核离线重组的可复现性。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" "D:\#imageInfusion\CDDFuse\run_e2_reverse_readout_replay.py" --device cuda
```

Baseline、Fixed075、Adaptive 和 ReverseAdaptive 各保存 800 张评分用的灰度融合图。每景计算原始和固定 0.75 两种成图与指标，再按冻结规则分配到两个 Adaptive 组。逐景验证分组输入、旧策略选择、三组原有综合/分源分数和反向组的离线重组分数。报告用四组共同有限场景做配对统计，并列出固定 MS-SSIM 有效集上的新增无效场景。结果在 test_result/e2_frozen_mechanisms_v4/reverse_readout_val800，--smoke 只检查一景。是否进入双源独立残差原型，依据重放结果决定。

## LMDM、D³R 与来源梯度的冻结诊断

本轮复用真实双源诊断所用 Optical Base E2 Epoch 16、固定 val32、val200 与 val800 清单。P0 逐项校验原有 val32 综合和分源分数。模型保持冻结，评分采用 reference_v2_candidate_with_paper_fmi、FP32 前向和 clamp + uint8。

- P1 在 Decoder 入口、第二个块后、第四个块后比较来源 Detail 扰动。扰动经同一个 Decoder 投影进入共同通道空间，并沿基线到相应注入点的计算路径做中心差分传递。同一景在所有位置和两源使用相同绝对 RMS，设为该景 Decoder 入口有效区 RMS 的 3%。打乱对照在有效区内置换整像素的通道向量，因此保持各通道能量。报告输入/输出 RMS、输出增益、双源边缘传递差、响应方向余弦、伪影及逐景综合/分源保真。
- P2 用固定种子从 train8000 先选 32 景，每景最多抽 512 个有效像素，闭式拟合带截距的 1×1 岭回归头。岭系数为训练协方差平均对角线的 0.001 倍。两个 Decoder 入口坐标系下的来源头从相同融合特征预测，保存系数、训练场景和采样量，val32 只用于评分。用光学结构、SAR 强散射、共有边缘和 SAR 纹理代理统计残差比例，并比较光学结构、SAR 强散射和 SAR 纹理残差在同期三处的等 RMS 读出。纹理代理用于排查噪声放大，其区域另记高通 RMS 变化。
- P3 使用冻结 checkpoint 中的原始强度、梯度及辅助重建系数。原训练口径仍用 SAR > 0 判定有效区，强度与梯度误差依各源对最大目标的归属分配，平局各半。P0–P2 的区域诊断使用几何掩码。逐景验证光学加 SAR 恢复原目标，再测共享融合、光学投影、SAR 投影、Decoder 和重建头的梯度范数、余弦和来源范数比。只求梯度，不执行更新。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" "D:\#imageInfusion\CDDFuse\run_e2_lmdm_d3r_diagnostics.py" --device cuda
```

默认依次执行 P0–P3，可在 --device 前指定 P0、P1、P2 或 P3 单独运行。--smoke 仅做单景计算，P2 使用合成系数。正式 P2 会拟合并保存训练集预测头。各阶段写入 test_result/e2_frozen_lmdm_d3r_v1，报告按各机制对照的共同有限场景计算配对差和置信区间。LMDM、D³R 的可训练原型根据这批机制结果决定。

## Post 低剂量、SAR 方向与梯度尺度复查

- P1-B 使用固定 val32，在最后一个 Decoder Transformer 后比较光学 Detail 的 0.5%、1%、2%、3% 注入。剂量以每景 Decoder 入口有效区 RMS 为基准，来源方向与同剂量空间打乱逐档配对。3% 沿用已归档的原 P1 分数和剂量记录。
- P2-B 冻结原来仅在训练集拟合的两个 Ridge 头。相同 val32 上，比较全域 SAR 残差的正负方向，沿用强散射区和纹理代理对照。所有注入均在 Post 使用入口有效区 RMS 的 3%。正负组在同一位置施加等幅反向的特征向量。检测 SAR 边缘响应有向余弦、边缘传递、纹理高通 RMS 及图像保真。区域对照复用原 P2，散斑区域仍是统计代理。
- P3-B 在原固定 val200 重新计算两源原损失分项及其总和，在五个原有参数组分别报告梯度范数、余弦、负余弦占比和 95% CI。val200 包含旧 val32，因此这一步扩大覆盖范围。计算梯度只用于诊断，模型不更新。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" "D:\#imageInfusion\CDDFuse\run_e2_post_readout_followup.py" --device cuda
```

默认运行三个冻结复查；可在 --device 前指定 P1-B、P2-B 或 P3-B 分开运行。--smoke 仅检查单景，复现原剂量和原区域对照的归档分数。结果写入 test_result/e2_frozen_lmdm_d3r_v2，逐景分数及配对报告按各项共同有限场景统计。

## RATSS 的冻结前置验证

锁定 Optical Base E2 Epoch 16 和现有评分协议。默认复用固定 val32 的原始逐景分数，也可在得到初步方向后指定 --cohort val200。两项对照独立运行。

- 读出校准在最后一个 Decoder Transformer 后比较静态通道增益、局部结构条件增益和同面积打乱。通道增益由冻结入口投影的 Base/Detail 滤波器范数比给出，作为末端通道增益的固定代理。局部条件只改变相同增益的作用区域。
- CSSF 冻结探针在 Decoder 入口只替换 Detail 投影中沿光学私有方向的分量。这个方向与当前像素的 SAR Detail 投影正交。Base、共有结构、SAR 强散射和独有结构候选、几何无效区及方向冲突代理区沿用原融合激活。输出仍经过原 Decoder。另记录保护区在输出图上的 RMS 变化，以检查 Decoder 的空间传播。
- 两项对照都用输入端统计产生空间条件。光学候选结合梯度强度和双源投影的条件响应；冲突区使用强边缘方向不一致的代理，未建立真实位移场。面积上限依次为 5%、10%、15%、20%。打乱组在相同安全域内使用与实际光学处理相同的像素数。
- 每个区域剂量面板的各干预按实际成图 RMS 配平，同时将特征 RMS 限制在对应 Decoder 状态有效区 RMS 的 0.5%。不可配平的场景单独记录。评分保留全量逐景指标、每项共同有限场景数及配对 95% CI。
- 初筛沿用历史冻结探针的保真容差，包括 MI 和 FMI 相对降幅上限 2% 和 1.5%、Qabf 下限 −0.005、SAR 侧 MI 和 VIF 容差 −0.05 和 −0.01。校准局部条件分别与静态和打乱对照比较光学边缘传递。报告也列出结构收益、VIF、Nabf、PSNR 与 MS-SSIM 覆盖的判断。

```cmd
"D:\anaconda\envs\lightglue_env\python.exe" "D:\#imageInfusion\CDDFuse\run_e2_frozen_ratss_probe.py" --device cuda
```

默认同时运行两项冻结验证。可单独指定 calibration 或 substitution；--smoke 只检查一个场景。结果写入 test_result/e2_frozen_ratss_probe_v1。优先查看 paired_comparison.csv、screening.json、state_and_area_coverage.csv 和 intervention_dose.csv。
