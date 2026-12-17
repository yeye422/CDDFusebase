# 光学–SAR 跨分支协同融合研究与单模块设计

**决策稿 · 2026-12-17 · 原版 CDDFuse · 尚未实现或训练**

本次只回答一个问题。保持原版成图路径时，光学和 SAR 的 Detail 能否帮助 Base 决定哪些邻近位置应当相互影响，在减少非目标区域响应的同时保住单源点、线和边界？

**首选在 Base 相加前加入一个由两源 Detail 控制的局部交互模块。** 两份 Detail 仅预测相邻位置之间的交互强度，光学 Base 与 SAR Base 各自传递自身内容，再按原版相加。第一版不让 Detail 像素值直接进入 Base，不修改原 DetailFuse，不加新损失。工程可行性较高，效果不确定，方法创新性有条件。单向引导、动态滤波、邻域交换都已有先例，只有把来源、位置和分支的作用分别验证出来，才值得将组合机制作为论文贡献。

## 1　文献查重

以成对图像生成一张可判读融合图为范围。先用 SciSpace 检索 CDDFuse 后续工作、频率交互和光学–SAR 像素级融合，再用出版页面、原文及作者页面补查相似模块。代表文献以机制接近程度选择。分类、检测、配准和深度图上采样的分数不能作为本项目融合性能的证据。下面不跨数据集排数值名次。

### 1.1　各分支怎么分工

| 研究与证据范围 | 已经解决或尝试的问题 | 本项目还能研究什么 |
|---|---|---|
| [CDDFuse，Zhao 等，CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Zhao_CDDFuse_Correlation-Driven_Dual-Branch_Feature_Decomposition_for_Multi-Modality_Image_Fusion_CVPR_2023_paper.pdf)，论文及本地实现 | 共享浅层，Base 与 Detail 分解，相关性约束，两支分别融合再解码 | 本地光学–SAR 版有光学跳连。要检验的是融合时新增的条件连接，不能假定两支此前统计独立或是严格的频带 |
| [FreqFuse，Zhang 等，2023](https://scispace.com/papers/infrared-and-visible-image-fusion-via-mixed-frequency-3ozh6bpwqk?utm_source=chatgpt&utm_medium=tool)，摘要 | 跨尺度混合频率信息参与特征加权与分层重建 | 混合频率指导融合已存在。这里不重做解码器 |
| [WDFusion，Song 等，2025](https://scispace.com/papers/wdfusion-multi-modal-image-fusion-via-wavelet-decoupled-czjou2y8kvio?utm_source=chatgpt&utm_medium=tool)，摘要 | 小波解耦、交换低频构造伪模态、跨模态学习及分频调制 | 分频交互、交换及调制都不能单独作为新颖性依据 |
| [PFGD-Net，Sun 等，2026](https://scispace.com/papers/a-progressive-frequency-guided-decomposition-method-for-xmpoqaj731je?utm_source=chatgpt&utm_medium=tool)，摘要 | 频率条件调制并为共享和细节分支设计不同增强模块 | 为不同分支安排不同模块也已有工作 |

### 1.2　最接近的直接竞争

- **[AFSFuse，Yan 等，2026](https://www.sciencedirect.com/science/article/pii/S0030399226015252)** 的出版摘要明确报告由 Detail 向 Base 的定向补偿。它直接排除了把这条箭头称为首创的可能。可核实的是信息注入方向，完整算子、源别权重和约束仍待全文逐层比对。不能仅凭摘要宣称本方案与其完全不同。
- **[DiffFuseNet，Wang 等，2026](https://www.sciencedirect.com/science/article/pii/S0031320326012240)** 的出版亮点明确使用双向跨频注意力。增加反向连接和注意力头本身没有充分区分度。上述两项是红外–可见光研究，不能推出光学–SAR 一定有效。
- **[Edge-Aware Dynamic Convolution and Cross-Modal Relation-Aware Fusion Network，Sensors 2026](https://www.mdpi.com/1424-8220/26/19/6166)** 用聚合特征与可见边缘预测逐位置 3×3 卷积核。已经覆盖“边缘引导动态卷积”。本方案的区别要落实到融合前、两源分别作用、邻接两端共用一次更新，并证明这些限制有实际价值。

### 1.3　同任务证据

| 光学–SAR 工作 | 可核验机制 | 设计启示 |
|---|---|---|
| [SOSTF，Ye 等，2022](https://ktqizhi.github.io/papers/ye2022unsupervised.pdf)，原文 | 将 SAR 结构和光学纹理放到不同角色 | 不能把按模态偏好分配结构纹理称为新贡献。需检查 SAR 独有弱点和暗响应 |
| [MAOSF，Fan 等，2026](https://scispace.com/papers/modality-aware-fusion-for-optical-and-sar-images-via-4obzi03zpjjd?utm_source=chatgpt&utm_medium=tool)，[作者公开稿](https://www.researchgate.net/publication/411809561_Modality-Aware_Fusion_for_Optical_and_SAR_Images_via_Complementary_Structure-Texture_Decomposition_and_Enhancement) | 互补结构纹理分解、分量融合、方向响应与位平面增强 | 必须与明确的结构纹理分工区别开。本方案不规定结构归 SAR、纹理归光学 |
| [WEMFusion，Wang 等，2026](https://www.mdpi.com/2072-4292/18/4/612)，原文 | 多尺度小波、光学偏重的高频增强、低频协同对齐与差异驱动融合 | 不能把跨频协作、来源差异或门控本身当创新。保持原有学习分解便于隔离新增连接 |
| [CSP-MCIN，Remote Sensing 2026](https://www.mdpi.com/2072-4292/18/7/975)，原文 | 相关性、语义先验、多尺度交互 | 本轮只用原编码器输出，不增加语义网络、标签或多尺度解码器 |

### 1.4　算子层面的近邻

[Su 等的像素自适应卷积](https://openaccess.thecvf.com/content_CVPR_2019/papers/Su_Pixel-Adaptive_Convolutional_Neural_Networks_CVPR_2019_paper.pdf)已有特征条件的空间核。[Kim 等的 DKN](https://cvlab.yonsei.ac.kr/projects/dkn/)能预测邻居与权重。[Metzger 等的引导各向异性扩散](https://openaccess.thecvf.com/content/CVPR2023/papers/Metzger_Guided_Depth_Super-Resolution_by_Deep_Anisotropic_Diffusion_CVPR_2023_paper.pdf)已用学习到的引导控制邻域传播。这些工作是算子先例。尤其最后一项意味着“用一个模态预测另一路的局部传播”已有强先例。本方案只有一步，不使用深度观测校正、不预测位移。允许有符号更新时也不具备纯平滑扩散的稳定性保证。

**查重结论**　现有证据支持开展小规模机制验证，不能据此确认首创。投稿前优先补齐 AFSFuse 的 DSFC、DiffFuseNet 跨频模块全文和相关官方实现，核对引导来源、是否在相加前操作、是否分源更新、参数是否在相邻两端共享。若已有相同计算图，应把贡献降为光学–SAR 机制研究或停止该设计。

## 2　实验如何改变设计

### 2.1　先找有影响的路径

[P5-A 原版 R0，E7，64 景，尺度 1.0](../test_result/cddfuse_paths_p5a_v1/acbf66b8ebc4/path_summary.csv) 的受控扰动平均增益如下。

| SAR 输入扰动 | Base | Detail |
|---|---:|---:|
| 颗粒 | 0.797 | 0.080 |
| 点 | 0.784 | 0.051 |
| 线 | 0.789 | 0.054 |
| SAR 私有区域 | 0.966 | 0.072 |

由此优先改变 Base 的局部传递行为。该表不代表全图贡献比例，也没有证明 Detail 能区分真实散射与颗粒。Detail 是否提供了 Base 自身没有的线索，是第一项需要否证的假设。

### 2.2　过去的反例

| 本地工作 | 对新设计的限制 |
|---|---|
| [Direct Fusion R2/R3](../direct_fusion.py) 与 [历史验证表](../test_result/direct_fusion_qxs/qxs_direct_seed42_v1/val/summary.csv) | 以前已经联合替换两支融合器，R2、R3 都去掉光学跳连。首轮不再同时修改多处 |
| [PDCF](../pdcf_modules.py) | 已有 Detail→Base、更新后 Base→Detail 的双向加性耦合及逆变换。直接跨分支残差相加在项目内也有先例 |
| [E2 结构联合](../e2_structure_joint.py)、[局部交换](../e2_residual_local_exchange.py)、[CFDR](../e2_cfdr.py) | 已有源图结构控制 Base、Base 参与 Detail、跨源 Detail 取值和图像域动态重建。这次只改变本源 Base 的邻近位置交互。上述是代码层面的重叠核查，不据此判定实验胜负 |
| [P5-B R0，56 景](../test_result/cddfuse_base_p5b_v1/650d976242e8/R0/paired_comparison.csv) | 邻域预测加受限中心补充比高斯 A1 的 Qabf 低 0.1885，VIF 低 0.0384。冻结输入干预和新模型不同，但足以反对用邻域估计直接替换中心观测 |
| [P5-C 开发筛查](../test_result/cddfuse_p5c_screen_v1/1d1bcd9221da_dev/decision.md) | C3 的 SAR 私有过冲增加 20.59%。特征分解性质不能代替最终成图检查 |
| [P6-A2](../test_result/cddfuse_p6a2_v1/df47309b6838_dev16/mechanism_mean.csv) | J3 关闭联合条件的平均成图变化仅 0.00444 灰度级。必须检查新增连接是否真的被用到 |
| [P6-D1-D](../test_result/cddfuse_p6d1d_v1/feb844c0ab92_dev/comparison.md) | 固定系数在多项指标上胜过复杂空间规则。新方案必须与静态和等衰减基线比较 |
| [P7 相位检查](../test_result/cddfuse_p7_v1/34e18144b5ba_dev16/mechanism.csv) | A3、A5 单轴平移误差约 50 个灰度级。保留原全分辨率 Decoder，避免固定奇偶子像素读出 |

### 2.3　新增核查的 A4 结果

本地已存在 [A4 四组正式开发记录](../test_result/cddfuse_p7_a4_v1/04217518f9c9_dev16/run_metadata.json)。这里的正式是指已完成的 dev16 记录，非独立测试结论。下表采用同一自由重建下的 [A4−A2 配对差值](../test_result/cddfuse_p7_a4_v1/04217518f9c9_dev16/paired_comparison.csv)。

| 指标 | 差值 | 按景重采样 95% 区间 |
|---|---:|---:|
| MI | +0.02660 | [+0.00372, +0.04842] |
| SCD | +0.02337 | [+0.00754, +0.03915] |
| Nabf ↓ | −0.00667 | [−0.00848, −0.00470] |
| Qabf | −0.00039 | [−0.00114, +0.00030] |
| VIF | +0.00140 | [−0.00003, +0.00265] |

Nabf 相对下降约 6.05%。[交互表](../test_result/cddfuse_p7_a4_v1/04217518f9c9_dev16/interaction.csv)显示异质编码对 MI、SCD 的作用在有界读出下反向。不能将 A5 的失败全部归给异质编码，也不应将 A4 的效果外推到原版 CDDFuse。

复核 [trials.csv](../test_result/cddfuse_p7_a4_v1/04217518f9c9_dev16/trials.csv)，在每景每类内平均正负号、幅度和模式，再对 16 景平均。数值均为 A2 → A4。

| 扰动 | 总响应增益 | 沿输入方向投影 | 探针区域外响应 |
|---|---:|---:|---:|
| 颗粒 | 0.985 → 0.953 | 0.785 → 0.777 | 0.435 → 0.403 |
| 点 | 1.189 → 1.138 | 0.893 → 0.882 | 0.553 → 0.505 |
| 线 | 1.222 → 1.168 | 0.861 → 0.852 | 0.634 → 0.580 |

颗粒增益下降且点、线增益都不降的场景为 0/16，改看投影为 1/16。点、线区域外响应下降约 8.7% 和 8.5%，同向投影只下降约 1.2% 和 1.0%。总增益包含区域外变化，不能把总增益下降都解释成目标损伤。旧探针的区域外指 9×9 支撑区域之外，远超一次相邻交换的范围，变化还可能来自后续全局模块。需要在新实验中同时量近邻扩散、远处响应、目标保留。

## 3　架构选择

| 候选 | 能解决的问题 | 为什么采用或暂缓 |
|---|---|---|
| Base 引导 Detail | 让全局语境约束局部细节 | 已有 E2 先例，冻结归因中 Detail 对目标扰动影响较小。作为备选 |
| 双向反复交互 | 两支同时修正 | 容易混淆来源，影响原分解和训练，PDCF、DiffFuseNet 已有类似方向。暂缓 |
| 融合后的 Detail 直接加到 Base | 简单增强局部纹理 | 来源已经合并，容易把颗粒重写到 Base，与 AFSFuse 的主张接近。仅作强对照 |
| **融合前的两源 Detail 分别调节两源 Base** | 在两源相加之前，决定各自哪些邻居可以互相影响 | 首选。可关闭、调换和错移引导，保持原融合器、监督和成图路径 |

### 3.1　插入位置

[原版训练路径](../train_OS.py) 对两份 Base 相加、两份 Detail 相加，分别送入融合层。[AttentionBase](../net.py) 的注意力矩阵按通道计算，局部信息由卷积等操作带入。首轮不改它的 Q、K、V，也不修改编码器内部同类型的 Base 提取层。

~~~text
原共享编码器
  光学 Base ──────→ 光学 Base 局部更新 ──┐
                         ↑               ├→ 相加 → 原 BaseFuse ───┐
  SAR  Base ──────→ SAR  Base 局部更新 ──┘                        │
                         ↑                                        ├→ 原 Decoder → Y
  光学 Detail ─┬→ 两源局部关系预测 → 两套邻接权重                 │    ↑
  SAR  Detail ─┘                                                  │  原光学跳连
  同两份 Detail ──────────────→ 相加 → 原 DetailFuse ──────────────┘
~~~

一份预测器同时产生两套权重，分别给两个 Base 更新，不新增第二份编码前向。第一阶段根本不调用这个模块。第二阶段只将原 Base 加法替换为下表所列的操作。Decoder 仍收到两份 64 通道特征，原光学色度回彩保留。

### 3.2　可直接实现的首版规格

以下是拟定的起始配置，不是经验最优值。空间分辨率全程保持 H×W，训练图为 256×256，省略批次维。

| 步骤 | 输入 → 输出 | 操作与约束 |
|---|---|---|
| 1. 读取 Detail | 两份 64 → 各 8 | 两源复用同一个无偏置 1×1 卷积。首轮只在新增的引导支路入口停止反向梯度，原 DetailFuse 和分解项正常训练，前向数值不变 |
| 2. 读局部上下文 | 16 → 16 | 固定光学在前、SAR 在后拼接，无偏置 3×3 普通卷积、步长 1、填充 1、GELU。预测器可以看到邻接两端的局部信息 |
| 3. 生成两套权重 | 16 → 16 | 无偏置 1×1 卷积，末层权重初始化为零。输出按 2 个来源、4 个通道组、向右和向下 2 条相邻连接排列。每组负责连续 16 个 Base 通道 |
| 4. 更新相邻位置 | 各 64 → 各 64 | 每条有效连接只计算一次，以同一权重同时更新两端。所有更新基于未修改的原始 Base，最后同时写回。上下左右各最多一次，仅一轮，不循环扫描 |
| 5. 原版融合 | 两份 64 → 64 | 两份更新后的 Base 相加进入原 BaseFuse。另一支仍由原始两份 Detail 相加进入原 DetailFuse |

**一步更新的含义。** 只看同一源的两个相邻位置。预测值经过 tanh 后乘 0.10。把两端特征之差乘这个系数，一端加、另一端减。约定正值让两端接近，零值保持原状，负值适当扩大差异。只做一次。边界不跨图连接，不用循环平移。SAR 的连接只要一端缺测就关闭，光学连接保留。沿用既有 SAR 有效位，不把掩膜作为额外学习输入。无效像素对共享编码器邻域仍可能有影响。

例如同一通道两端为 10 和 20，系数 +0.1 时变成 11 和 19，系数 0 时不变。假如 SAR 有孤立强点，理想行为是保留点心并限制向周围传播；若在均匀背景，理想行为可能是允许局部平均。网络能否学出上述差异需要实验验证。光学不支持的 SAR 结构不被硬性删除。没有方向梯度图、局部标准差、比值、手工可靠性阈值或可变形取样。

**为什么要分两源。** 在同一处，SAR 的散射边界可能偏离光学边界。两套权重允许一个来源保持边界、另一个来源做局部混合。若两套权重相同且有效连接一致，先更新再相加与先相加再更新等价。这个性质给出了可检验的退化对照。它不能证明网络会自动识别错配，也不能处理真正的视差。

**什么得到保证。** 末层零初始化使初始前向复现原版加法。常量 Base 不因引导凭空出现纹理；每一源在更新前后各通道的全图和不变，忽略浮点误差。该性质只到原 BaseFuse 入口为止，不保证最终亮度或物理能量守恒。Detail 仍能通过调节权重改变输出。模块只能改变已有空间差异，若问题主要来自全局模态偏好或完全缺失的特征，本方案能力有限。

**风险。** 正系数可能把亮点摊开，负系数可能放大颗粒或形成交替纹理。0.10 是限制每条边幅度的初始工程选择，没有全网稳定性保证。四邻域有轴向偏好，需单列斜线与斜岸。原 BaseFuse 的残差和后续 Decoder 仍可覆盖该效应。停止梯度仅隔断新增连接对 Detail 的直接梯度；共享主干仍随训练改变。

### 3.3　成本和实现边界

- 新增权重 512 + 2304 + 256 = **3072**，其中共享投影执行两次。256×256 下预测器约 0.235 GMAC，另有相邻差分、加权与累加。只计新增卷积乘加，未实测时延、显存或吞吐。16 通道权重图每景 FP32 约 4 MiB，训练还需额外激活。避免展开所有 3×3 邻域。
- 不引入新编码器、频域变换、手工滤波预处理、辅助头、额外标签或推理集成。训练沿用原两阶段重建与融合、分解相关性和 S0。建议将新增参数归入 BaseFuse 的优化器与裁剪组，记录旧参数与新增参数的梯度，避免共同裁剪让旧层步幅变化成为混杂因素。
- 首步零初始化时只有末层能收到新增分支的有效梯度。检查起始输出一致性、非零末层梯度、后续内部层更新、边界与缺测、常量输入、左右翻转及无原地覆盖。若加载同一阶段起点，应保持原优化器参数对应关系并给新增参数建立空状态。

## 4　最少需要哪些实验

### 4.1　分阶段做，失败即停止

**第一轮只检验一个候选。** 保留原版对照，新增上述 Detail 引导版本。先做单样本接口与初始化检查，再看短训是否出现可观察的成图作用。冻结旧模型下零初始化必然等同原版，不能用这个结果判断新模块有没有潜力。

**第二轮只在第一轮通过时做。** 优先训练参数、空间感受野、梯度处理完全相同的 Base 自引导版本。输入改成两份 Base，内容更新规则不变。如果它与 Detail 版相当，应撤回“跨分支带来收益”的结论。下表的其余控制按具体争议追加，不一次启动所有训练。

| 争议 | 最低成本诊断 | 支持机制还需要什么 |
|---|---|---|
| 真的用到了新增连接吗 | 同一权重关闭交换、只错移一份引导、只交换两套预测权重。原 Detail 成图路径、Base 和跳连完全不动 | 关闭或错位造成有方向的质量损失，且原图优于同强度衰减。仅输出变化不能证明有用 |
| 来源区分有用吗 | 将两源预测权重替换为两者均值，保持有效位规则。另在共同有效区核对退化等价性 | 独立训练相同预测器、两套输出求平均后共享的对照。若共享相当，就不主张分源必要 |
| 只是局部平滑吗 | 以开发集校准固定权重或模糊程度，使颗粒响应下降幅度匹配，再锁定验证 | 在相似颗粒下降幅度下，点、线投影、位置与边界保留优于静态对照。补只允许正权重的版本，检验负权重价值 |
| 只是输入更多或参数更多吗 | 对照 Base 自引导和早先提出的拼接 1×1，后者有 8192 个参数，不等容量 | 首要依据是同容量 Base 自引导。简单拼接若足够，优先选简单结构 |
| 两端共享更新有价值吗 | 比较中心不变的普通逐位置邻域加权，保持来源、邻域和训练预算一致 | 后续补独立预测四方向的普通动态核，并披露参数差异。若等效，不能把成对更新列作独立贡献 |
| 为什么不用直接注入 | 训练同位置的轻量 Detail → Base 残差，保持宽度和成本接近 | 记录实际参数及投影、过冲。不能把这个消融称为完整复现 AFSFuse |

### 4.2　数据与可比性

- 默认完整实验仍从头训练，沿用原始 train8000、4+12 及相同种子和增强。已有原版权重、结果能匹配时复用。本轮没有安排重训。
- 若后续明确选择低成本阶段二诊断，[P6-D1-B B0](../docs/P6D1B_梯度来源与优化强度消融.md) 是现成参照。因为新增模块只在融合期调用，可从严格相同的原版 E4 状态分叉，保持编码器、解码器、未训练融合器和优化器历史。只在核对 E4、训练清单、输入增强哈希、FP32、128 次更新和 dev64 后才比较。它属于阶段二诊断，不能称为独立从头实验。P7 的 E3 和旧 E16 不能加入该表。
- 保存 RGB 回读 Y，PaperEvaluator 全 14 项，按各组共同有限场景配对；按景报告差值、区间、获胜数和失败样例。单种子区间不覆盖训练随机性。后续至少补独立场景与多种子，反复使用过的 test1000 仅作历史参照。
- 诊断里把 9×9 探针内、外侧 1–3 像素环带、更远区域分开。按点、线、颗粒、正负极性报告投影、峰值偏移、误连和区域外响应。在原图上选光学弱线、SAR 独有亮暗点、双源共有边界和错位场景做盲审。无标注的人工扰动只支持响应选择性，不支持“真实散斑识别”。[P6-D2](P6D2_有效信息判据与历史反证.md) 已发现固定连续性判据会误连，应先用已知断线和空背景校验读出。

### 4.3　判定和退出条件

沿用原工程筛查线，Nabf 相对下降约 10%，Qabf 损失不超过 0.003，MI、VIF 配对均值不降，SCD 或 MS-SSIM 改善。门槛用于节省实验预算，不表示统计显著或物理真值。指标达线后还需通过以下检查。

1. 不允许以明显点目标丢失、线条断裂、误连或规则纹理换取 Nabf。区域外响应和目标本身投影分别报告，不能拿总增益当成目标可辨性。
2. 如果关闭新连接几乎无效，检查更新和权重分布，确认无接线错误后停止。若错位、取均值都无损，降低为普通静态或共享邻域模块。
3. 若 Base 自引导等效、直接注入等效，或仅靠统一衰减就能复现收益，停止将该方向包装为跨分支创新。若主表和结构证据都支持，再比较独立场景和多种子。不要在失败后同时改损失、编码器和解码器。

## 5　论文表述边界

目前可以说，路径归因显示原版 Base 对多类 SAR 扰动敏感，提出以融合前的两源 Detail 控制各自 Base 局部交互，并设计严格对照。暂不能说 Detail 已经懂得散斑、跨分支优于单分支、实现物理守恒、显著超越原版或首次提出该算子。最有研究价值的问题是**新增的来源对应关系能否在相同颗粒抑制水平下，保留更多真实可辨的单源结构**。

## 附　SciSpace 检索记录

以下为重点检索记录，出版原文及额外竞争方法见第 1 节。

- Zixiang Zhao 等，2023，[CDDFuse: Correlation-Driven Dual-Branch Feature Decomposition for Multi-Modality Image Fusion](https://scispace.com/papers/cddfuse-correlation-driven-dual-branch-feature-decomposition-2adi3lmee4?utm_source=chatgpt&utm_medium=tool)。
- Pengjun Zhang 等，2023，[Infrared and visible image fusion via mixed-frequency hierarchical guided learning](https://scispace.com/papers/infrared-and-visible-image-fusion-via-mixed-frequency-3ozh6bpwqk?utm_source=chatgpt&utm_medium=tool)。
- Leixiang Sun 等，2026，[A Progressive Frequency-Guided Decomposition Method for Infrared and Visible Image Fusion](https://scispace.com/papers/a-progressive-frequency-guided-decomposition-method-for-xmpoqaj731je?utm_source=chatgpt&utm_medium=tool)。
- Yuan-sheng Song 等，2025，[WDFusion: Multi-Modal Image Fusion via Wavelet-Decoupled Inter-Modal Interaction Learning](https://scispace.com/papers/wdfusion-multi-modal-image-fusion-via-wavelet-decoupled-czjou2y8kvio?utm_source=chatgpt&utm_medium=tool)。
- Yuanxin Ye 等，2022，[An Unsupervised SAR and Optical Image Fusion Network Based on Structure-Texture Decomposition](https://scispace.com/papers/an-unsupervised-sar-and-optical-image-fusion-network-based-19to1zf2?utm_source=chatgpt&utm_medium=tool)。
- Jianwei Fan 等，2026，[Modality-Aware Fusion for Optical and SAR Images via Complementary Structure-Texture Decomposition and Enhancement](https://scispace.com/papers/modality-aware-fusion-for-optical-and-sar-images-via-4obzi03zpjjd?utm_source=chatgpt&utm_medium=tool)。
- Jinwei Wang 等，2026，[WEMFusion: Wavelet-Driven Hybrid-Modality Enhancement and Discrepancy-Aware Mamba for Optical–SAR Image Fusion](https://scispace.com/papers/wemfusion-wavelet-driven-hybrid-modality-enhancement-and-fmbiernhb2bm?utm_source=chatgpt&utm_medium=tool)。
