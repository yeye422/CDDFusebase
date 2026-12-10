# LWPD-E2 第三轮冻结机制验证

## 完整 val64 判读

**Cross Gate 依赖局部空间对应，光学侧响应幅度更大。** 平移 1、2 个 Haar 格点（原图 2、4 像素），光学 Cross 的有效区平均绝对门控变化为 **0.02447、0.03973**，SAR 为 **0.00664、0.00994**。光学 Qabf 分别下降 **0.00069、0.00188**，SAR 分别下降 **0.000049、0.000144**。块置换和格点置换保留对侧特征的通道联合分布，仍产生更大的门控变化和 Qabf 下降；共同支持区外沿用原门控。空间重排也会改变局部上下文，不足以单独证明门控识别了真实地物语义。

**两路小平移都对共有代理区比本源独有代理区更敏感。** 光学的区域差为 **+0.01813、+0.02155**，SAR 为 **+0.00404、+0.00602**，四项均通过 Holm 校正且分别在 64/64 景为正。两种大范围置换也保持这个共有区相对本源独有区的方向。

**共有区相对不确定纹理区的排序依赖扰动尺度。** SAR 在 1/2 格平移、块置换和格点置换下均为正且通过 Holm 校正。光学在 1 格平移时为 **+0.00713**，在格点置换时为 **−0.01204**，两项均通过 Holm 校正；2 格平移和块置换在此区域对照上的证据较弱。这支持对光学与 SAR 分别建模空间条件，并在局部错位和大范围扰动下分别验证。

截至本次运行，40 个 ROI 的人工类别仍未填写。有关区域选择性的结论以结构代理为限。

---

阶段 B，64 景固定 val64。终图用 paper RGB→Y。

原始区域沿用 Batch 1/2 的代理定义。SAR 不确定纹理仅取 SAR 自身触发的子集，按近邻光学方向对应、无对应但存在 SAR 跨尺度连通边缘、两者皆弱的顺序互斥归类。这些类别仍是结构代理，当前 40 个核验样本中有 0 个已填人工标签。三类纹理另做同景同 SAR 能量的直接对照，以最小可用扰动能量为共同剂量，任一组无能量时剔除三方配对。跨区域局部质量比较使用各自相对基线的变化。

软边界使用 3 像素内侧平滑过渡。硬/软比较逐模态匹配 Detail 扰动平方范数。空间对照用不环绕的整区平移，与目标比较有效面积、连通分量、最大连通分量占比及 4×4 网格占用分布；允许有限重叠，实际比例见 CSV。没有几何匹配的景只保留硬/软比较。

边界 CSV 记录特征离散乘积法则中由掩码梯度引入的项；终图 CSV 记录浮点输出扰动在掩码边界上的梯度 RMS。

剂量实验按 25%、50%、75%、100% 分别缩减 Base、Detail 或两者。内部混合残差以共同 E0 为参照。终图交互使用删除损失约定。100% 条件的全图评分复用 Batch 2，局部评分与内部响应重新提取。

Cross 干预只改对侧输入。在共同内部支撑上比较四向小平移、8×8 块置换和联合通道格点置换。平移剂量每景先平均四方向。置换仅重排内部对侧特征，保留其通道联合分布。输出门控在公共内部支撑外保持 E0，以隔离卷绕边界。这些干预仍可能改变局部连续性。覆盖、配对区间和校正结果见下。

| 比较 | 条件 | 区域 | 指标 | 景数 | 平均差 | 95% CI | Holm p |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| cross_selectivity | optical_block | shared_minus_optical_only | gate_abs_delta | 64 | 0.022361 | 0.013508 至 0.031968 | 0.0031994 |
| cross_selectivity | optical_block | shared_minus_uncertain_texture | gate_abs_delta | 64 | -0.0087226 | -0.017681 至 -0.00011574 | 0.11838 |
| cross_selectivity | optical_point | shared_minus_optical_only | gate_abs_delta | 64 | 0.019258 | 0.011193 至 0.027689 | 0.0031994 |
| cross_selectivity | optical_point | shared_minus_uncertain_texture | gate_abs_delta | 64 | -0.01204 | -0.021313 至 -0.0027171 | 0.044991 |
| cross_selectivity | optical_shift1 | shared_minus_optical_only | gate_abs_delta | 64 | 0.01813 | 0.013047 至 0.023514 | 0.0031994 |
| cross_selectivity | optical_shift1 | shared_minus_uncertain_texture | gate_abs_delta | 64 | 0.0071298 | 0.0040161 至 0.010298 | 0.0031994 |
| cross_selectivity | optical_shift2 | shared_minus_optical_only | gate_abs_delta | 64 | 0.021545 | 0.01493 至 0.02845 | 0.0031994 |
| cross_selectivity | optical_shift2 | shared_minus_uncertain_texture | gate_abs_delta | 64 | 0.0036342 | -0.00027713 至 0.0075694 | 0.11838 |
| cross_selectivity | sar_block | shared_minus_sar_only | gate_abs_delta | 64 | 0.0044319 | 0.0029728 至 0.0060214 | 0.0031994 |
| cross_selectivity | sar_block | shared_minus_uncertain_texture | gate_abs_delta | 64 | 0.0028877 | 0.0017615 至 0.0041194 | 0.0031994 |
| cross_selectivity | sar_point | shared_minus_sar_only | gate_abs_delta | 64 | 0.0043399 | 0.0028077 至 0.0060038 | 0.0031994 |
| cross_selectivity | sar_point | shared_minus_uncertain_texture | gate_abs_delta | 64 | 0.002771 | 0.0016725 至 0.0039535 | 0.0031994 |
| cross_selectivity | sar_shift1 | shared_minus_sar_only | gate_abs_delta | 64 | 0.0040383 | 0.0028348 至 0.0053617 | 0.0031994 |
| cross_selectivity | sar_shift1 | shared_minus_uncertain_texture | gate_abs_delta | 64 | 0.0022287 | 0.0014368 至 0.0031266 | 0.0031994 |
| cross_selectivity | sar_shift2 | shared_minus_sar_only | gate_abs_delta | 64 | 0.006022 | 0.0041814 至 0.0079358 | 0.0031994 |
| cross_selectivity | sar_shift2 | shared_minus_uncertain_texture | gate_abs_delta | 64 | 0.0036088 | 0.0023751 至 0.0049735 | 0.0031994 |
| spatial_output | optical_block | valid | FMI | 64 | -0.00045634 | -0.0021095 至 0.0010979 | — |
| spatial_output | optical_block | valid | Nabf | 64 | 0.00069755 | 0.00020929 至 0.0013021 | — |
| spatial_output | optical_block | valid | Qabf | 64 | -0.0055659 | -0.0076042 至 -0.0036219 | — |
| spatial_output | optical_block | valid | VIF | 64 | -0.0031916 | -0.0045399 至 -0.0019588 | — |
| spatial_output | optical_block | valid | local_sar_edge_quality | 64 | -0.01348 | -0.018128 至 -0.0089783 | — |
| spatial_output | optical_point | valid | FMI | 64 | 0.0011673 | -0.00068553 至 0.0029022 | — |
| spatial_output | optical_point | valid | Nabf | 64 | -0.0003972 | -0.0010115 至 0.00035453 | — |
| spatial_output | optical_point | valid | Qabf | 64 | -0.0043651 | -0.0060494 至 -0.0027707 | — |
| spatial_output | optical_point | valid | VIF | 64 | -0.0021447 | -0.003315 至 -0.0011806 | — |
| spatial_output | optical_point | valid | local_sar_edge_quality | 64 | -0.013842 | -0.018662 至 -0.0091882 | — |
| spatial_output | optical_shift1 | valid | FMI | 64 | 0.0002364 | -9.9108e-06 至 0.00048335 | — |
| spatial_output | optical_shift1 | valid | Nabf | 64 | -0.00014434 | -0.00024661 至 -4.7933e-05 | — |
| spatial_output | optical_shift1 | valid | Qabf | 64 | -0.00069255 | -0.00094487 至 -0.00045784 | — |
| spatial_output | optical_shift1 | valid | VIF | 64 | -2.1085e-06 | -2.0126e-05 至 1.7102e-05 | — |
| spatial_output | optical_shift1 | valid | local_sar_edge_quality | 64 | -0.0017899 | -0.0024775 至 -0.0011692 | — |
| spatial_output | optical_shift2 | valid | FMI | 64 | 0.00017021 | -0.00026236 至 0.00057633 | — |
| spatial_output | optical_shift2 | valid | Nabf | 64 | -0.0003169 | -0.00049015 至 -0.00015524 | — |
| spatial_output | optical_shift2 | valid | Qabf | 64 | -0.0018754 | -0.0025447 至 -0.0012367 | — |
| spatial_output | optical_shift2 | valid | VIF | 64 | -3.9686e-05 | -8.036e-05 至 -9.3446e-07 | — |
| spatial_output | optical_shift2 | valid | local_sar_edge_quality | 64 | -0.0048942 | -0.0066878 至 -0.0032536 | — |
| spatial_output | sar_block | valid | FMI | 64 | 0.00049488 | 1.0153e-05 至 0.001054 | — |
| spatial_output | sar_block | valid | Nabf | 64 | -0.00089836 | -0.001268 至 -0.00055354 | — |
| spatial_output | sar_block | valid | Qabf | 64 | -0.00054358 | -0.00076746 至 -0.00034668 | — |
| spatial_output | sar_block | valid | VIF | 64 | -0.00026906 | -0.00059472 至 -2.7352e-05 | — |
| spatial_output | sar_block | valid | local_sar_edge_quality | 64 | 6.1298e-05 | -0.00014147 至 0.00026596 | — |
| spatial_output | sar_point | valid | FMI | 64 | 0.00048253 | -3.0902e-05 至 0.00099834 | — |
| spatial_output | sar_point | valid | Nabf | 64 | -0.0012187 | -0.0017192 至 -0.00075997 | — |
| spatial_output | sar_point | valid | Qabf | 64 | -0.00042604 | -0.00058671 至 -0.00027579 | — |
| spatial_output | sar_point | valid | VIF | 64 | -0.00016957 | -0.00044002 至 3.8986e-05 | — |
| spatial_output | sar_point | valid | local_sar_edge_quality | 64 | 2.8936e-05 | -0.00023136 至 0.00028547 | — |
| spatial_output | sar_shift1 | valid | FMI | 64 | 7.2226e-05 | -6.4202e-05 至 0.0002078 | — |
| spatial_output | sar_shift1 | valid | Nabf | 64 | -4.3297e-05 | -8.1838e-05 至 -7.7624e-06 | — |
| spatial_output | sar_shift1 | valid | Qabf | 64 | -4.9283e-05 | -7.5161e-05 至 -2.6513e-05 | — |
| spatial_output | sar_shift1 | valid | VIF | 64 | 5.0184e-05 | 3.1372e-05 至 7.0839e-05 | — |
| spatial_output | sar_shift1 | valid | local_sar_edge_quality | 64 | -5.0171e-05 | -0.00010368 至 -2.641e-06 | — |
| spatial_output | sar_shift2 | valid | FMI | 64 | 0.0002139 | 4.1935e-05 至 0.00039241 | — |
| spatial_output | sar_shift2 | valid | Nabf | 64 | -0.00019741 | -0.00028074 至 -0.000122 | — |
| spatial_output | sar_shift2 | valid | Qabf | 64 | -0.00014415 | -0.00020253 至 -8.9822e-05 | — |
| spatial_output | sar_shift2 | valid | VIF | 64 | 0.00012248 | 7.6361e-05 至 0.00017384 | — |
| spatial_output | sar_shift2 | valid | local_sar_edge_quality | 64 | -7.7825e-05 | -0.00019575 至 2.9361e-05 | — |
