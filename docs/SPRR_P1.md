# SPRR 第一轮输出参数化对照

## 运行

Windows CMD 下运行以下命令。启动器固定使用 lightglue_env、CUDA 与 paper 口径。

~~~cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_sprr.cmd check && run_sprr.cmd all
~~~

check 不训练。all 按 SPRR1、SPRR2、SPRR3 顺序完成缺失的训练，检查 E5 后统一评价 dev64。可单独运行 train、audit、evaluate。只想先训练某一组时使用以下命令，evaluate 需要全部候选就绪。

~~~cmd
run_sprr.cmd train --arm SPRR1
run_sprr.cmd train --arm SPRR2
run_sprr.cmd train --arm SPRR3
run_sprr.cmd evaluate
~~~

smoke 在首景对照归档原版与未训练的新头，仅检查接口，结果不登记。训练保存在 models/sprr_s0_v1 下，逐轮保存，重复命令从最后完整轮次续训。评测在 test_result/sprr_s0_v1 下按景缓存。配置与代码摘要参与目录标识。避免在多个进程同时写注册表。完成后自动登记并检查索引。

## 对照与训练

|组|输出，x 为当前跳连源，z 为预测值|输出头参数|
|---|---|---:|
|SPRR0|sigmoid(x+z)，复用 P6-D1-B B0 的 E5|18,720|
|SPRR1|sigmoid(z)，去除显式跳连|18,720|
|SPRR2|sigmoid(logit(clamp(x,1/255,254/255))+z)|18,720|
|SPRR3|x(1−N)+(1−x)P，P 和 N 分别为两通道 logit 减 3 后的 Sigmoid|19,008|

SPRR1 仍然接收光学编码特征。SPRR2 零残差恢复截断后的输入。SPRR3 的 −3 是预先固定的门控偏移，非可训练参数，零预测时两个门均为约 4.74%，不等于严格恒等映射。该对照包含门控初始工作点和新增 288 个参数的影响。无跳连参数时，SPRR2 退回 sigmoid(z)，SPRR3 以 0.5 为中性锚点。实际第一阶段两次重建分别使用光学和 SAR 自身，第二阶段使用光学。

只替换输出参数化，不引入结构保护损失或 D3。三个候选均从头初始化全网，seed42，先按照原版 E4 的整图 AMP 协议训练 4 轮，每轮 8000 对，验证损失覆盖 1000 景。E5 继承各自 E4 的模型、Adam 和调度器，按历史 B0 的 S0 配方用 1024 对 FP32 训练一轮，累积 8，128 次更新，核对采样与增强指纹。第一阶段 AMP 跳过的更新在 history.json 中逐轮记录，部署时须用 run_sprr.build 按检查点 arm 构造模型后严格加载。普通原版解码器不能解释新头的输出语义。

## 结果解读

原版 E5 沿用 baebe0488f03_e5_dev/B0 的 RGB 与 14 项分数，重放匹配后只补算本轮机制诊断。四组评分均采用存档 8 位 RGB 经 OpenCV YCrCb 回读 Y。保持 dev64 配对，不使用 test1000 选型。

- comparison.md 和 paired_comparison.csv 展示均值与全部两两比较。各组 metrics.csv 和 diagnostics.csv 保存逐景值。strata.csv 按 SAR 最大梯度质量占比低于 50%、50% 至不足 90%、至少 90% 及整体报告各候选相对原版的差值。每项只取四组共同有限的场景，2000 次按景配对重采样。increases 是数值上升景数。
- 优先看高 SAR 组 O_retained 和 O_increment，同时检查 S_retained、S_increment、both_retained、S_overshoot。both_retained 表示两源私有边缘保留率均至少 50%。O_near、S_near 表示至少 95% 的 SAR 有效像素与相应源相差不超过 5 灰度级。警惕从近似 SAR 转向近似光学。
- 沿用 E16 光学私有区扰动和相同 SAR 对照。encoded、skip 分别只扰动光学编码路径或跳连。optical、sar 是两源各自的完整输出响应。proj 为有符号同向投影，gain 为范数增益。1.0 和 0.5 表示全、半剂量，均使用量化前最终亮度，避免跨参数化比较内部 logit 尺度。SPRR1 的 skip 应为零。无有效私有区时按缺失处理。
- 新头从重建阶段开始影响学习。Logit 与双向方案可能依靠输入直连降低重建损失，不能仅凭重建损失低选型。E5 仅用于短筛，不与 E16 指标直接并表。
