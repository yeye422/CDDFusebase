# 完整 DCR-V3.2 匹配实验

首轮简化实现归档为 DCR-Lite。提交 51be1c2 的 P1 三轮训练、逐景评价与注册记录保留原标签及路径。完整 DCR-V3.2 与原 E2 架构重新进行匹配训练。两组仅从原始成熟 LWPD-E2 复用相同的 Encoder/LWPD，融合与重建部分重新初始化。两组使用同一套修正的图像域监督和同一份新校准文件，完整 DCR-J 额外使用内部尺度一致性项。

## 实现口径

- MFO 在粗、中、细三个尺度为每个模态分别投影 Base 和 Detail，通道宽度依次为 16、32、64。BSC 用同模态 Detail 上下文门控修正两路 Base，将两路特征及其差与乘积送入 Restormer。基础头输出 1.2 × sigmoid(z) − 0.1。
- 中尺度 CDF 接收双源 Base、Detail 与上采样后的 BSC 隐特征。精细 CDF 接收双源 Base、Detail 与上采样后的中尺度隐特征。CDF 使用膨胀率 1、2、3 的深度卷积和残差细化。基底和两级有符号残差由 PCR 逐级相加。
- 基础均值以双源局部均值的中点为目标。标准差和两级细节 RMS 使用活动驱动的下界 0.75 × max(q_O a_O, q_S a_S) 与上界 1.05 × max(a_O, a_S)。基础结构以局部标准差代替细节 RMS。基础相关性系数为 0.1，细节方向系数为 0.05。
- 基础、中尺度、精细尺度的重叠窗口分别为 7×7、9×9、13×13，步长 1。每个尺度的活动阈值取 32 个固定训练 patch 中两源有效非零活动量的合并 P25。活动量在基础层为局部标准差，在细节层为局部 RMS。
- 保留条件限权、双源静默门控、 0.25 光学锚定阈值和连续反相门控。有效区监督使用掩码传播，无效区以对应的光学亮度监督预测，模型输入仍掩蔽无效区。整图无有效区时返回可反传的零。成图保留模型预测并按评价协议裁剪。
- 附件规定了宽域 Sigmoid、分尺度窗口、双源均值协调、对比度约束及按训练数据标定阈值。上面的 Sigmoid 范围、窗口尺寸、均值目标、基础对比度区间与 P25 是本次冻结的工程参数。
- 公共 λ_D、λ_R 仍按四类参考的输出梯度范数比等类别标定。P1 和 P2 在第一个微批和每 100 次更新处采样，分别记录融合重建与共享骨干上的 L_B、L_D、L_sat 原始及加权参数梯度范数。训练全程使用同一组冻结权重。

## Windows CMD

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
set "PY=D:\anaconda\envs\lightglue_env\python.exe"
"%PY%" -m unittest discover -s tests -p "test_e2_dcr_v32*.py"
"%PY%" run_e2_dcr_v32_full.py smoke --device cuda
"%PY%" run_e2_dcr_v32_full.py calibrate --device cuda
"%PY%" run_e2_dcr_v32_full.py p1 --device cuda
for %E in (1 2 3) do "%PY%" run_e2_dcr_v32_full.py validate --epoch %E --device cuda
"%PY%" run_e2_dcr_v32_full.py p2 --device cuda
for %E in (6 9 12 15) do "%PY%" run_e2_dcr_v32_full.py validate --epoch %E --device cuda
```

P1 冻结 Encoder/LWPD 三轮，P2 从本版本的 P1 第 3 轮起解冻并联合训练 12 轮。每个训练阶段支持从已校验的本版本 checkpoint 续跑。需要延长时，使用 extend 续四轮，达到 16 轮联合训练。获得收益后，完整验证命令为 validate --epoch 15 --full --ablation --device cuda，按实际选中的 checkpoint 调整轮次。

校准写入 models/e2_dcr_v32_full/calibration.json。四类参考的损失、激活率、梯度与训练样本，以及两种解析参考在相同训练 patch 上的逐景融合指标，归档至 test_result/e2_dcr_v32_full/p0_calibration。正式验证继续使用固定 val200、共同有限场景和 reference_v2_candidate_with_paper_fmi，结果写入 test_result/e2_dcr_v32_full。优先查看 MI、FMI、VIF 及光学分源指标能否随轮次恢复，并结合精细尺度下界聚集率和加权参数梯度解读。
