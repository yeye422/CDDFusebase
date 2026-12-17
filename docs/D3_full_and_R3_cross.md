# C0+D3 完整训练与 R3+D3 短程交叉实验

两个实验独立，可先运行短程实验。建议同一块 GPU 串行执行，避免争用显存和同时写注册表。以下为 Windows CMD，启动器固定使用 lightglue_env 和 CUDA，图像评测均使用 paper。

## R3+D3 短训与冻结归因

~~~cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_bscr_d3.cmd check && run_bscr_d3.cmd all
~~~

也可依次执行 train、audit、evaluate。check 仅读取历史资料和初始化模型。smoke 用同一景的 R3+S0 权重回放四种开关并核对 RGB，不登记，不能解读为 D3 预测。正式运行固定原版 E4、seed42、FP32、train1024、累积 8、128 次更新，复用原 R3 的优化器与参数初始化规则。只训练一份 R3+D3。检查顺序和增强指纹、历史参数与新增参数的 Adam 步数。E5 训练保存后重复执行会跳过训练，未完成的短训从 E4 重启。

正式输出位于 test_result/bscr_d3_v1 下的独立 dev64 目录，按景缓存。两种监督均比较以下五组。C0 为各自监督的原版 E5。其余四组均使用对应监督下的同一份 R3 E5 权重，A0 关闭两个附加头，AB 仅开 Base，AD 仅开 Detail，ABD 双头全开。A0 与 C0 的训练过程不同。复用已有 C0+S0、C0+D3 的评分与逐层诊断，以及 R3+S0 四组归因。只补算四组 R3+D3。

- comparison.md 汇总十组结果。每项在十组共同有限场景上比较，使用存档 8 位 RGB 经 OpenCV YCrCb 转换后的 Y。各组 metrics.csv 保留逐景值、均值与标准差，diagnostics.csv 与 sar_trials.csv 保留机制统计与原始扰动。
- paired_comparison.csv 对同监督下的组别及同开关下的两种监督作配对比较，2000 次重采样。先比较 A0_D3、ABD_D3 与 C0_D3，再看 AB_D3 相对 A0_D3 的过冲、私有结构投影、点线投影及颗粒增益。
- head_effects.csv 对两种监督分别计算平均边际效应。Base 为 ((AB−A0)+(ABD−AD))/2，Detail 同理，interaction 为 ABD−AB−AD+A0。changes.csv 为相对双头输出的平均绝对变化，按量化前灰度值乘 255。
- interaction.csv 中各开关 K 的交互为 (K_D3−C0_D3)−(K_S0−C0_S0)。与双头间交互分开解读。两份效应表均按景配对重采样 10000 次。Nabf、过冲等指标需按越低越好解读。单种子区间不反映训练随机性。

## C0+D3 完整训练

~~~cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_c0_d3_full.cmd check && run_c0_d3_full.cmd train
~~~

匹配原版整图 AMP 基线的 8000/1000/1000 清单和配置。seed42 从头初始化，原版 E16 仅供协议校验和后续对照。前 4 轮原始重建，后 12 轮 D3 融合。保留最大亮度、梯度权重 10 和分解权重 2。仅在有效区内光学梯度小于融合梯度且融合梯度小于 SAR 梯度时令 α=0.8662，端点与区间外沿用历史实现。整图 256×256，batch 1，累积 8，AMP FP16 前向和 FP32 损失。每轮执行验证损失计算。

models/c0_d3_full_v1 下按协议哈希隔离，每轮保存 epoch_NNN.pth，包含历史、优化器、调度器、缩放器和随机状态。同一命令从最后完整轮次继续，完成后登记 E16。audit 可单独复查最终权重。代码或环境哈希改变会使用新目录。完整训练与 E5 短筛结果分组，禁止直接并表。

## 可选的 E16 正式测试

只在决定使用测试集时单独运行。不会由上面两条训练命令触发。

~~~cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_c0_d3_test1000.cmd all
~~~

复用匹配的原版 E16 RGB 和逐景 paper 分数。新增 D3 全部 1000 景灰度、RGB、三联图和 14 项指标，写入 test_result/c0_d3_e16_rgb_paper_test1000_v1，生成配对统计，刷新五方法表并登记。check 可在 E16 就绪前核对原版存档。正式训练和评测完成后自动更新实验注册表并检查索引。
