# LWPD-E2 第三轮冻结机制验证

## 完整 val64 判读

**软硬删除的主要结论一致，但边界会改变局部损失幅度。** 576 组逐景、区域和模态的几何与等能量对照全部匹配。对 SAR 独有代理区做等能量硬删和软删，FMI 平均损失分别为 **0.02595 / 0.02684**，硬减软差值的 95% CI 为 **[−0.00228, +0.00022]**；局部 SAR 边缘分数的损失则为 **0.00479 / 0.00773**，软删在 64/64 景造成更大的局部损失。相对几何和能量都匹配的平移对照，目标区软删仍额外降低局部 SAR 边缘分数 **0.00280**（95% CI **[0.00229, 0.00326]**，Holm p=0.0060）。掩码梯度项在该区软/硬比的中位数为 **0.768**，但浮点终图边界扰动梯度 RMS 均约 **0.00857**。一部分响应差异对掩码形状敏感，硬边界不足以解释全部局部贡献。不同掩码实验的剂量有差异；本轮该区几何对照的扰动能量中位数约为不缩放硬删的 **6.55%**，与 Batch 2 的全删损失幅度不能直接并表。

**SAR 不确定纹理内部的贡献随指标变化。** 三类逐景同剂量对照覆盖 64 景。删除有光学对应、仅 SAR 连续、两类结构证据均弱的纹理，FMI 平均损失依次为 **0.00148、0.00231、0.00106**；局部 SAR 边缘分数损失依次为 **0.00131、0.00042、0.00320**。仅 SAR 连续类相对证据均弱类的 FMI 额外损失为 **0.00125**（描述性 95% CI **[0.00049, 0.00201]**）；证据均弱类的局部 SAR 边缘损失则最大，64/64 景为正。同剂量下三类删除平均都使 Nabf 下降。能否辨出稳定结构与响应是否有用是不同问题，现有结果支持保留连续调节的设计假设。

**Base–Detail 的次加性随剂量增强，混合残差主要出现在成图阶段。** 弱纹理区 VIF 的交互项在 25%、50%、75%、100% 下依次为 **−0.01020、−0.03465、−0.05838、−0.07896**，均通过 Holm 校正；共有区同样为负，量级更小。弱纹理区 Qabf 在 25% 和 50% 为正，在 75% 和 100% 为负，说明全删结论不能直接外推到轻度调节。弱纹理区满剂量的平均混合残差在 decoder 降维后约 **4.94×10⁻⁸ RMS**，浮点输出约 **0.04015 RMS**；共有区分别为 **9.80×10⁻⁹**、**0.00455**。冻结解码成图的非线性已经产生可测交互，单凭指标的次加性无法确认 Base 与 Detail 的语义冗余。

截至本次运行，40 个 ROI 的人工类别仍未填写。SAR 独有和不确定纹理都按结构代理解释。

---

阶段 A，64 景固定 val64。终图用 paper RGB→Y。

原始区域沿用 Batch 1/2 的代理定义。SAR 不确定纹理仅取 SAR 自身触发的子集，按近邻光学方向对应、无对应但存在 SAR 跨尺度连通边缘、两者皆弱的顺序互斥归类。这些类别仍是结构代理，当前 40 个核验样本中有 0 个已填人工标签。三类纹理另做同景同 SAR 能量的直接对照，以最小可用扰动能量为共同剂量，任一组无能量时剔除三方配对。跨区域局部质量比较使用各自相对基线的变化。

软边界使用 3 像素内侧平滑过渡。硬/软比较逐模态匹配 Detail 扰动平方范数。空间对照用不环绕的整区平移，与目标比较有效面积、连通分量、最大连通分量占比及 4×4 网格占用分布；允许有限重叠，实际比例见 CSV。没有几何匹配的景只保留硬/软比较。

边界 CSV 记录特征离散乘积法则中由掩码梯度引入的项；终图 CSV 记录浮点输出扰动在掩码边界上的梯度 RMS。

剂量实验按 25%、50%、75%、100% 分别缩减 Base、Detail 或两者。内部混合残差以共同 E0 为参照。终图交互使用删除损失约定。100% 条件的全图评分复用 Batch 2，局部评分与内部响应重新提取。

Cross 干预只改对侧输入。在共同内部支撑上比较四向小平移、8×8 块置换和联合通道格点置换。平移剂量每景先平均四方向。置换仅重排内部对侧特征，保留其通道联合分布。输出门控在公共内部支撑外保持 E0，以隔离卷绕边界。这些干预仍可能改变局部连续性。覆盖、配对区间和校正结果见下。

| 比较 | 条件 | 区域 | 指标 | 景数 | 平均差 | 95% CI | Holm p |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| boundary_deletion | hard | optical_only | FMI | 64 | 0.00011754 | -0.00097555 至 0.0011993 | — |
| boundary_deletion | hard | optical_only | Nabf | 64 | 0.0030231 | 0.0022113 至 0.0039068 | — |
| boundary_deletion | hard | optical_only | Qabf | 64 | 0.00082316 | 0.00060568 至 0.00104 | — |
| boundary_deletion | hard | optical_only | VIF | 64 | 0.0017862 | 0.0012819 至 0.0023381 | — |
| boundary_deletion | hard | optical_only | local_sar_edge_quality | 64 | -0.00026106 | -0.00086321 至 0.00029676 | — |
| boundary_deletion | hard | sar_only | FMI | 64 | 0.025952 | 0.017368 至 0.033891 | — |
| boundary_deletion | hard | sar_only | Nabf | 64 | 0.0056407 | 0.0046826 至 0.0066656 | — |
| boundary_deletion | hard | sar_only | Qabf | 64 | 0.0034216 | 0.0028179 至 0.0040045 | — |
| boundary_deletion | hard | sar_only | VIF | 64 | 0.018498 | 0.015017 至 0.021898 | — |
| boundary_deletion | hard | sar_only | local_sar_edge_quality | 64 | 0.0047903 | 0.0041151 至 0.0054299 | — |
| boundary_deletion | hard | sar_uncertain_aligned | FMI | 64 | 0.0022752 | 0.0013122 至 0.0032225 | — |
| boundary_deletion | hard | sar_uncertain_aligned | Nabf | 64 | 0.00087118 | 0.0006924 至 0.0010651 | — |
| boundary_deletion | hard | sar_uncertain_aligned | Qabf | 64 | 0.00026955 | 0.00020876 至 0.00033162 | — |
| boundary_deletion | hard | sar_uncertain_aligned | VIF | 64 | 0.0016904 | 0.0013066 至 0.0021008 | — |
| boundary_deletion | hard | sar_uncertain_aligned | local_sar_edge_quality | 64 | 0.0026488 | 0.0023089 至 0.0030235 | — |
| boundary_deletion | hard | sar_uncertain_continuous | FMI | 64 | 0.010622 | 0.0074882 至 0.013758 | — |
| boundary_deletion | hard | sar_uncertain_continuous | Nabf | 64 | 0.0018778 | 0.0015875 至 0.0021846 | — |
| boundary_deletion | hard | sar_uncertain_continuous | Qabf | 64 | 0.0010823 | 0.0008855 至 0.0012789 | — |
| boundary_deletion | hard | sar_uncertain_continuous | VIF | 64 | 0.0069057 | 0.0054151 至 0.0083652 | — |
| boundary_deletion | hard | sar_uncertain_continuous | local_sar_edge_quality | 64 | 0.0038488 | 0.0033065 至 0.0043272 | — |
| boundary_deletion | hard | sar_uncertain_weak | FMI | 64 | 0.0012806 | 0.00063821 至 0.0018957 | — |
| boundary_deletion | hard | sar_uncertain_weak | Nabf | 64 | 0.00073643 | 0.0005638 至 0.00091751 | — |
| boundary_deletion | hard | sar_uncertain_weak | Qabf | 64 | 0.00029658 | 0.00023319 至 0.00036304 | — |
| boundary_deletion | hard | sar_uncertain_weak | VIF | 64 | 0.0019015 | 0.0014732 至 0.0023283 | — |
| boundary_deletion | hard | sar_uncertain_weak | local_sar_edge_quality | 64 | 0.0033278 | 0.0027126 至 0.0040988 | — |
| boundary_deletion | hard | shared | FMI | 64 | 0.0015295 | 0.00080526 至 0.0022989 | — |
| boundary_deletion | hard | shared | Nabf | 64 | 0.00087466 | 0.00074413 至 0.0010117 | — |
| boundary_deletion | hard | shared | Qabf | 64 | 0.00019704 | 0.00015615 至 0.00023924 | — |
| boundary_deletion | hard | shared | VIF | 64 | 0.0011337 | 0.00089163 至 0.001387 | — |
| boundary_deletion | hard | shared | local_sar_edge_quality | 64 | 0.0019784 | 0.0012191 至 0.0027345 | — |
| boundary_deletion | hard | uncertain_texture | FMI | 64 | 0.013992 | 0.0096263 至 0.018325 | — |
| boundary_deletion | hard | uncertain_texture | Nabf | 64 | 0.0051067 | 0.0044772 至 0.0057877 | — |
| boundary_deletion | hard | uncertain_texture | Qabf | 64 | 0.0020401 | 0.0017866 至 0.002281 | — |
| boundary_deletion | hard | uncertain_texture | VIF | 64 | 0.011057 | 0.0090356 至 0.0131 | — |
| boundary_deletion | hard | uncertain_texture | local_sar_edge_quality | 64 | 0.0046094 | 0.0040082 至 0.0051976 | — |
| boundary_deletion | soft | optical_only | FMI | 64 | 0.00026066 | -0.00060492 至 0.0011438 | — |
| boundary_deletion | soft | optical_only | Nabf | 64 | 0.0026655 | 0.0019401 至 0.0034201 | — |
| boundary_deletion | soft | optical_only | Qabf | 64 | 0.00078602 | 0.0005899 至 0.00099966 | — |
| boundary_deletion | soft | optical_only | VIF | 64 | 0.0017796 | 0.0012588 至 0.0023607 | — |
| boundary_deletion | soft | optical_only | local_sar_edge_quality | 64 | -0.00018743 | -0.00084109 至 0.00044514 | — |
| boundary_deletion | soft | sar_only | FMI | 64 | 0.026839 | 0.019338 至 0.034737 | — |
| boundary_deletion | soft | sar_only | Nabf | 64 | 0.004869 | 0.0039872 至 0.0058257 | — |
| boundary_deletion | soft | sar_only | Qabf | 64 | 0.0032194 | 0.0026843 至 0.0037404 | — |
| boundary_deletion | soft | sar_only | VIF | 64 | 0.017305 | 0.013997 至 0.020509 | — |
| boundary_deletion | soft | sar_only | local_sar_edge_quality | 64 | 0.0077292 | 0.0067514 至 0.0087744 | — |
| boundary_deletion | soft | sar_uncertain_aligned | FMI | 64 | 0.0022751 | 0.0013498 至 0.0032536 | — |
| boundary_deletion | soft | sar_uncertain_aligned | Nabf | 64 | 0.00087451 | 0.0006947 至 0.0010711 | — |
| boundary_deletion | soft | sar_uncertain_aligned | Qabf | 64 | 0.00026757 | 0.00020667 至 0.00033154 | — |
| boundary_deletion | soft | sar_uncertain_aligned | VIF | 64 | 0.0016911 | 0.0013047 至 0.0020869 | — |
| boundary_deletion | soft | sar_uncertain_aligned | local_sar_edge_quality | 64 | 0.0026652 | 0.0023175 至 0.0030375 | — |
| boundary_deletion | soft | sar_uncertain_continuous | FMI | 64 | 0.010853 | 0.007641 至 0.014047 | — |
| boundary_deletion | soft | sar_uncertain_continuous | Nabf | 64 | 0.0017724 | 0.0014869 至 0.0020518 | — |
| boundary_deletion | soft | sar_uncertain_continuous | Qabf | 64 | 0.0010383 | 0.00083881 至 0.0012343 | — |
| boundary_deletion | soft | sar_uncertain_continuous | VIF | 64 | 0.0068783 | 0.0053923 至 0.0082992 | — |
| boundary_deletion | soft | sar_uncertain_continuous | local_sar_edge_quality | 64 | 0.0038776 | 0.0032905 至 0.0043703 | — |
| boundary_deletion | soft | sar_uncertain_weak | FMI | 64 | 0.0012719 | 0.00057848 至 0.0018782 | — |
| boundary_deletion | soft | sar_uncertain_weak | Nabf | 64 | 0.00073617 | 0.00055999 至 0.00091904 | — |
| boundary_deletion | soft | sar_uncertain_weak | Qabf | 64 | 0.00029656 | 0.00023357 至 0.00036119 | — |
| boundary_deletion | soft | sar_uncertain_weak | VIF | 64 | 0.0019014 | 0.0014762 至 0.00234 | — |
| boundary_deletion | soft | sar_uncertain_weak | local_sar_edge_quality | 64 | 0.0033272 | 0.0027051 至 0.0040643 | — |
| boundary_deletion | soft | shared | FMI | 64 | 0.0016276 | 0.0008988 至 0.0023453 | — |
| boundary_deletion | soft | shared | Nabf | 64 | 0.00085781 | 0.00073317 至 0.00098687 | — |
| boundary_deletion | soft | shared | Qabf | 64 | 0.00018944 | 0.00015106 至 0.0002308 | — |
| boundary_deletion | soft | shared | VIF | 64 | 0.0011058 | 0.0008698 至 0.0013372 | — |
| boundary_deletion | soft | shared | local_sar_edge_quality | 64 | 0.0025063 | 0.0015822 至 0.0033926 | — |
| boundary_deletion | soft | uncertain_texture | FMI | 64 | 0.014082 | 0.009678 至 0.018488 | — |
| boundary_deletion | soft | uncertain_texture | Nabf | 64 | 0.0048484 | 0.0042505 至 0.00546 | — |
| boundary_deletion | soft | uncertain_texture | Qabf | 64 | 0.001945 | 0.0016935 至 0.0021905 | — |
| boundary_deletion | soft | uncertain_texture | VIF | 64 | 0.010908 | 0.0088592 至 0.012934 | — |
| boundary_deletion | soft | uncertain_texture | local_sar_edge_quality | 64 | 0.0047084 | 0.0040653 至 0.0053539 | — |
| boundary_form | hard_minus_soft_loss | optical_only | FMI | 64 | -0.00014312 | -0.00079161 至 0.00032895 | — |
| boundary_form | hard_minus_soft_loss | optical_only | Nabf | 64 | 0.00035766 | 0.00025259 至 0.00046783 | — |
| boundary_form | hard_minus_soft_loss | optical_only | Qabf | 64 | 3.7139e-05 | 7.9184e-06 至 6.9503e-05 | — |
| boundary_form | hard_minus_soft_loss | optical_only | VIF | 64 | 6.5503e-06 | -3.4847e-05 至 4.3891e-05 | — |
| boundary_form | hard_minus_soft_loss | optical_only | local_sar_edge_quality | 64 | -7.3631e-05 | -0.00030513 至 0.00013798 | — |
| boundary_form | hard_minus_soft_loss | sar_only | FMI | 64 | -0.00088754 | -0.002283 至 0.00021552 | — |
| boundary_form | hard_minus_soft_loss | sar_only | Nabf | 64 | 0.00077176 | 0.00066361 至 0.00088919 | — |
| boundary_form | hard_minus_soft_loss | sar_only | Qabf | 64 | 0.00020214 | 0.00012067 至 0.00028769 | — |
| boundary_form | hard_minus_soft_loss | sar_only | VIF | 64 | 0.001193 | 0.0008594 至 0.00153 | — |
| boundary_form | hard_minus_soft_loss | sar_only | local_sar_edge_quality | 64 | -0.0029389 | -0.0034912 至 -0.0024477 | — |
| boundary_form | hard_minus_soft_loss | sar_uncertain_aligned | FMI | 64 | 6.5199e-08 | -8.571e-05 至 9.9804e-05 | — |
| boundary_form | hard_minus_soft_loss | sar_uncertain_aligned | Nabf | 64 | -3.3356e-06 | -7.7657e-06 至 6.3097e-07 | — |
| boundary_form | hard_minus_soft_loss | sar_uncertain_aligned | Qabf | 64 | 1.9779e-06 | 2.912e-07 至 3.9236e-06 | — |
| boundary_form | hard_minus_soft_loss | sar_uncertain_aligned | VIF | 64 | -6.3633e-07 | -1.6836e-06 至 4.1685e-07 | — |
| boundary_form | hard_minus_soft_loss | sar_uncertain_aligned | local_sar_edge_quality | 64 | -1.6475e-05 | -5.1e-05 至 1.7873e-05 | — |
| boundary_form | hard_minus_soft_loss | sar_uncertain_continuous | FMI | 64 | -0.00023124 | -0.00054696 至 5.08e-05 | — |
| boundary_form | hard_minus_soft_loss | sar_uncertain_continuous | Nabf | 64 | 0.00010539 | 7.411e-05 至 0.00013891 | — |
| boundary_form | hard_minus_soft_loss | sar_uncertain_continuous | Qabf | 64 | 4.399e-05 | 2.5566e-05 至 6.3539e-05 | — |
| boundary_form | hard_minus_soft_loss | sar_uncertain_continuous | VIF | 64 | 2.7405e-05 | -6.0218e-07 至 5.6965e-05 | — |
| boundary_form | hard_minus_soft_loss | sar_uncertain_continuous | local_sar_edge_quality | 64 | -2.881e-05 | -0.00018524 至 0.0001554 | — |
| boundary_form | hard_minus_soft_loss | sar_uncertain_weak | FMI | 64 | 8.6978e-06 | 0 至 2.3066e-05 | — |
| boundary_form | hard_minus_soft_loss | sar_uncertain_weak | Nabf | 64 | 2.6847e-07 | 0 至 7.6199e-07 | — |
| boundary_form | hard_minus_soft_loss | sar_uncertain_weak | Qabf | 64 | 2.0086e-08 | 0 至 5.3373e-08 | — |
| boundary_form | hard_minus_soft_loss | sar_uncertain_weak | VIF | 64 | 5.7081e-08 | -5.2362e-08 至 2.236e-07 | — |
| boundary_form | hard_minus_soft_loss | sar_uncertain_weak | local_sar_edge_quality | 64 | 5.6897e-07 | 0 至 1.672e-06 | — |
| boundary_form | hard_minus_soft_loss | shared | FMI | 64 | -9.8148e-05 | -0.00039401 至 0.00019392 | — |
| boundary_form | hard_minus_soft_loss | shared | Nabf | 64 | 1.6853e-05 | 5.9446e-06 至 2.87e-05 | — |
| boundary_form | hard_minus_soft_loss | shared | Qabf | 64 | 7.5983e-06 | -8.7573e-07 至 1.6839e-05 | — |
| boundary_form | hard_minus_soft_loss | shared | VIF | 64 | 2.7867e-05 | 1.2304e-05 至 4.7671e-05 | — |
| boundary_form | hard_minus_soft_loss | shared | local_sar_edge_quality | 64 | -0.00052789 | -0.00079969 至 -0.00028107 | — |
| boundary_form | hard_minus_soft_loss | uncertain_texture | FMI | 64 | -8.9422e-05 | -0.00061721 至 0.00038186 | — |
| boundary_form | hard_minus_soft_loss | uncertain_texture | Nabf | 64 | 0.00025825 | 0.00018495 至 0.00033966 | — |
| boundary_form | hard_minus_soft_loss | uncertain_texture | Qabf | 64 | 9.5079e-05 | 6.2459e-05 至 0.00013115 | — |
| boundary_form | hard_minus_soft_loss | uncertain_texture | VIF | 64 | 0.0001493 | 7.441e-05 至 0.00024749 | — |
| boundary_form | hard_minus_soft_loss | uncertain_texture | local_sar_edge_quality | 64 | -9.8956e-05 | -0.00039281 至 0.00017303 | — |
| detail_vs_matched | optical_only | optical_only | FMI | 64 | -3.0199e-05 | -0.00045617 至 0.00038683 | 1 |
| detail_vs_matched | optical_only | optical_only | Nabf | 64 | 0.00067483 | 0.00043005 至 0.00093002 | 0.0059988 |
| detail_vs_matched | optical_only | optical_only | Qabf | 64 | -7.7999e-05 | -0.00012077 至 -3.9185e-05 | 0.0079984 |
| detail_vs_matched | optical_only | optical_only | VIF | 64 | 1.865e-05 | -4.9888e-05 至 8.3457e-05 | 1 |
| detail_vs_matched | optical_only | optical_only | local_sar_edge_quality | 64 | -0.00012858 | -0.00049189 至 0.00025653 | — |
| detail_vs_matched | sar_only | sar_only | FMI | 64 | 0.0029154 | -0.00033507 至 0.0061774 | 0.69426 |
| detail_vs_matched | sar_only | sar_only | Nabf | 64 | -0.0021898 | -0.0026834 至 -0.0017145 | 0.0059988 |
| detail_vs_matched | sar_only | sar_only | Qabf | 64 | -0.00032427 | -0.00050555 至 -0.00017565 | 0.0059988 |
| detail_vs_matched | sar_only | sar_only | VIF | 64 | -0.0004579 | -0.0007607 至 -0.00016771 | 0.074785 |
| detail_vs_matched | sar_only | sar_only | local_sar_edge_quality | 64 | 0.0027993 | 0.0022932 至 0.0032572 | 0.0059988 |
| detail_vs_matched | sar_uncertain_aligned | sar_uncertain_aligned | FMI | 64 | 8.3876e-05 | -0.00061927 至 0.00066702 | 1 |
| detail_vs_matched | sar_uncertain_aligned | sar_uncertain_aligned | Nabf | 64 | -9.1901e-05 | -0.00017236 至 -1.1165e-05 | 0.36653 |
| detail_vs_matched | sar_uncertain_aligned | sar_uncertain_aligned | Qabf | 64 | 2.0973e-06 | -2.2009e-05 至 2.7253e-05 | 1 |
| detail_vs_matched | sar_uncertain_aligned | sar_uncertain_aligned | VIF | 64 | 4.5328e-05 | 1.5556e-07 至 9.0491e-05 | 0.5169 |
| detail_vs_matched | sar_uncertain_aligned | sar_uncertain_aligned | local_sar_edge_quality | 64 | 0.0012777 | 0.0011007 至 0.001485 | — |
| detail_vs_matched | sar_uncertain_continuous | sar_uncertain_continuous | FMI | 64 | 0.0023874 | 0.0010011 至 0.0039324 | 0.021596 |
| detail_vs_matched | sar_uncertain_continuous | sar_uncertain_continuous | Nabf | 64 | -0.0010562 | -0.0013831 至 -0.00073272 | 0.0059988 |
| detail_vs_matched | sar_uncertain_continuous | sar_uncertain_continuous | Qabf | 64 | -6.0426e-05 | -0.00011067 至 -9.7015e-06 | 0.34153 |
| detail_vs_matched | sar_uncertain_continuous | sar_uncertain_continuous | VIF | 64 | 0.00011935 | 2.6232e-06 至 0.00024396 | 0.5169 |
| detail_vs_matched | sar_uncertain_continuous | sar_uncertain_continuous | local_sar_edge_quality | 64 | 0.0012289 | 0.00092092 至 0.0015001 | — |
| detail_vs_matched | sar_uncertain_weak | sar_uncertain_weak | FMI | 64 | 0.00065206 | 0.00014309 至 0.0012054 | 0.25195 |
| detail_vs_matched | sar_uncertain_weak | sar_uncertain_weak | Nabf | 64 | 5.2313e-05 | 8.5352e-06 至 0.00010182 | 0.36653 |
| detail_vs_matched | sar_uncertain_weak | sar_uncertain_weak | Qabf | 64 | 5.1624e-05 | 2.8628e-05 至 7.5817e-05 | 0.0059988 |
| detail_vs_matched | sar_uncertain_weak | sar_uncertain_weak | VIF | 64 | 0.00026746 | 0.00020178 至 0.00033747 | 0.0059988 |
| detail_vs_matched | sar_uncertain_weak | sar_uncertain_weak | local_sar_edge_quality | 64 | 0.0021202 | 0.0016883 至 0.0026326 | — |
| detail_vs_matched | shared | shared | FMI | 64 | -9.583e-06 | -0.0006775 至 0.00056863 | 1 |
| detail_vs_matched | shared | shared | Nabf | 64 | 3.9826e-05 | -2.6503e-05 至 0.00010845 | 1 |
| detail_vs_matched | shared | shared | Qabf | 64 | -3.8109e-05 | -6.6261e-05 至 -1.1298e-05 | 0.12478 |
| detail_vs_matched | shared | shared | VIF | 64 | -0.00010756 | -0.00016337 至 -5.6772e-05 | 0.0059988 |
| detail_vs_matched | shared | shared | local_sar_edge_quality | 64 | 0.0015831 | 0.00086689 至 0.0022591 | — |
| detail_vs_matched | uncertain_texture | uncertain_texture | FMI | 64 | 0.0015769 | 7.3173e-05 至 0.0031222 | 0.5169 |
| detail_vs_matched | uncertain_texture | uncertain_texture | Nabf | 64 | -0.00080849 | -0.0011652 至 -0.00045342 | 0.0079984 |
| detail_vs_matched | uncertain_texture | uncertain_texture | Qabf | 64 | -7.7098e-05 | -0.000154 至 -2.5492e-06 | 0.5169 |
| detail_vs_matched | uncertain_texture | uncertain_texture | VIF | 64 | 0.00035867 | 0.00019305 至 0.00053181 | 0.0059988 |
| detail_vs_matched | uncertain_texture | uncertain_texture | local_sar_edge_quality | 64 | 0.0014815 | 0.0011651 至 0.0017692 | — |
| interaction | dose_0.25 | shared | FMI | 64 | -0.00021788 | -0.00079799 至 0.00038025 | 0.62507 |
| interaction | dose_0.25 | shared | Nabf | 64 | -0.00042356 | -0.00054045 至 -0.00030863 | 0.0063987 |
| interaction | dose_0.25 | shared | Qabf | 64 | -0.0001806 | -0.00022304 至 -0.00014152 | 0.0063987 |
| interaction | dose_0.25 | shared | VIF | 64 | -0.00074556 | -0.00091952 至 -0.00058149 | 0.0063987 |
| interaction | dose_0.25 | shared | local_sar_edge_quality | 64 | -0.00065269 | -0.0016124 至 0.00025931 | — |
| interaction | dose_0.25 | weak_texture | FMI | 64 | 0.0031599 | -0.0025876 至 0.0093128 | 0.62507 |
| interaction | dose_0.25 | weak_texture | Nabf | 64 | -0.011831 | -0.014097 至 -0.0097142 | 0.0063987 |
| interaction | dose_0.25 | weak_texture | Qabf | 64 | 0.00063708 | 0.00046097 至 0.00082191 | 0.0063987 |
| interaction | dose_0.25 | weak_texture | VIF | 64 | -0.010198 | -0.012326 至 -0.0080804 | 0.0063987 |
| interaction | dose_0.25 | weak_texture | local_sar_edge_quality | 12 | -0.00022825 | -0.023037 至 0.026278 | — |
| interaction | dose_0.5 | shared | FMI | 64 | -0.0018535 | -0.0032156 至 -0.00054024 | 0.028194 |
| interaction | dose_0.5 | shared | Nabf | 64 | -0.00048556 | -0.000647 至 -0.00032964 | 0.0063987 |
| interaction | dose_0.5 | shared | Qabf | 64 | -0.00025182 | -0.00032722 至 -0.00017935 | 0.0063987 |
| interaction | dose_0.5 | shared | VIF | 64 | -0.0027257 | -0.0032798 至 -0.0021786 | 0.0063987 |
| interaction | dose_0.5 | shared | local_sar_edge_quality | 64 | 0.014536 | 0.0090163 至 0.020524 | — |
| interaction | dose_0.5 | weak_texture | FMI | 64 | -0.016934 | -0.027399 至 -0.0062542 | 0.0063987 |
| interaction | dose_0.5 | weak_texture | Nabf | 64 | -0.014556 | -0.016982 至 -0.01218 | 0.0063987 |
| interaction | dose_0.5 | weak_texture | Qabf | 64 | 0.0012163 | 0.00045842 至 0.0019322 | 0.0095981 |
| interaction | dose_0.5 | weak_texture | VIF | 64 | -0.034651 | -0.04126 至 -0.028022 | 0.0063987 |
| interaction | dose_0.5 | weak_texture | local_sar_edge_quality | 12 | -0.00088988 | -0.066651 至 0.054392 | — |
| interaction | dose_0.75 | shared | FMI | 64 | -0.0054438 | -0.008472 至 -0.0021777 | 0.0063987 |
| interaction | dose_0.75 | shared | Nabf | 64 | -0.00036482 | -0.00056 至 -0.00017316 | 0.0063987 |
| interaction | dose_0.75 | shared | Qabf | 64 | -0.00043819 | -0.00054144 至 -0.00033117 | 0.0063987 |
| interaction | dose_0.75 | shared | VIF | 64 | -0.00508 | -0.0060882 至 -0.0040728 | 0.0063987 |
| interaction | dose_0.75 | shared | local_sar_edge_quality | 64 | 0.027398 | 0.017733 至 0.037396 | — |
| interaction | dose_0.75 | weak_texture | FMI | 64 | -0.037491 | -0.051168 至 -0.024691 | 0.0063987 |
| interaction | dose_0.75 | weak_texture | Nabf | 64 | -0.014164 | -0.016569 至 -0.011852 | 0.0063987 |
| interaction | dose_0.75 | weak_texture | Qabf | 64 | -0.0081131 | -0.0091597 至 -0.0070958 | 0.0063987 |
| interaction | dose_0.75 | weak_texture | VIF | 64 | -0.058381 | -0.068309 至 -0.04808 | 0.0063987 |
| interaction | dose_0.75 | weak_texture | local_sar_edge_quality | 12 | -0.031718 | -0.15383 至 0.079416 | — |
| interaction | dose_1 | shared | FMI | 64 | -0.0089111 | -0.014174 至 -0.0041955 | 0.0063987 |
| interaction | dose_1 | shared | Nabf | 64 | -0.00054755 | -0.0008047 至 -0.00027915 | 0.0063987 |
| interaction | dose_1 | shared | Qabf | 64 | -0.00099093 | -0.0011717 至 -0.0008148 | 0.0063987 |
| interaction | dose_1 | shared | VIF | 64 | -0.0069818 | -0.0083515 至 -0.0056093 | 0.0063987 |
| interaction | dose_1 | shared | local_sar_edge_quality | 64 | 0.017747 | 0.0079839 至 0.028215 | — |
| interaction | dose_1 | weak_texture | FMI | 64 | -0.054386 | -0.073203 至 -0.037702 | 0.0063987 |
| interaction | dose_1 | weak_texture | Nabf | 64 | -0.013901 | -0.016285 至 -0.011647 | 0.0063987 |
| interaction | dose_1 | weak_texture | Qabf | 64 | -0.028145 | -0.03137 至 -0.024803 | 0.0063987 |
| interaction | dose_1 | weak_texture | VIF | 64 | -0.078956 | -0.091953 至 -0.066068 | 0.0063987 |
| interaction | dose_1 | weak_texture | local_sar_edge_quality | 12 | -0.14193 | -0.32687 至 0.007964 | — |
| texture_dose_difference | sar_uncertain_aligned_minus_weak | sar_uncertain_aligned | FMI | 64 | 0.00042119 | -3.208e-05 至 0.00086535 | — |
| texture_dose_difference | sar_uncertain_aligned_minus_weak | sar_uncertain_aligned | Nabf | 64 | -7.3354e-05 | -0.00016041 至 1.5218e-05 | — |
| texture_dose_difference | sar_uncertain_aligned_minus_weak | sar_uncertain_aligned | Qabf | 64 | -7.8243e-05 | -0.00010383 至 -5.2443e-05 | — |
| texture_dose_difference | sar_uncertain_aligned_minus_weak | sar_uncertain_aligned | VIF | 64 | -0.00041549 | -0.00052799 至 -0.00030999 | — |
| texture_dose_difference | sar_uncertain_aligned_minus_weak | sar_uncertain_aligned | local_sar_edge_quality | 64 | -0.0018887 | -0.0026738 至 -0.0012376 | — |
| texture_dose_difference | sar_uncertain_continuous_minus_weak | sar_uncertain_continuous | FMI | 64 | 0.001246 | 0.00049229 至 0.0020101 | — |
| texture_dose_difference | sar_uncertain_continuous_minus_weak | sar_uncertain_continuous | Nabf | 64 | 0.00025706 | 0.0001725 至 0.0003494 | — |
| texture_dose_difference | sar_uncertain_continuous_minus_weak | sar_uncertain_continuous | Qabf | 64 | -8.8209e-05 | -0.00011615 至 -6.1472e-05 | — |
| texture_dose_difference | sar_uncertain_continuous_minus_weak | sar_uncertain_continuous | VIF | 64 | -0.00045271 | -0.00057009 至 -0.00033917 | — |
| texture_dose_difference | sar_uncertain_continuous_minus_weak | sar_uncertain_continuous | local_sar_edge_quality | 64 | -0.0027833 | -0.003566 至 -0.0021133 | — |
| texture_equal_dose | sar_uncertain_aligned | sar_uncertain_aligned | FMI | 64 | 0.0014821 | 0.00095051 至 0.002011 | — |
| texture_equal_dose | sar_uncertain_aligned | sar_uncertain_aligned | Nabf | 64 | 0.0006579 | 0.00051243 至 0.00081502 | — |
| texture_equal_dose | sar_uncertain_aligned | sar_uncertain_aligned | Qabf | 64 | 0.0001758 | 0.00012989 至 0.00022289 | — |
| texture_equal_dose | sar_uncertain_aligned | sar_uncertain_aligned | VIF | 64 | 0.0012247 | 0.00094043 至 0.0015351 | — |
| texture_equal_dose | sar_uncertain_aligned | sar_uncertain_aligned | local_sar_edge_quality | 64 | 0.0013116 | 0.0011028 至 0.0015427 | — |
| texture_equal_dose | sar_uncertain_continuous | sar_uncertain_continuous | FMI | 64 | 0.0023069 | 0.0015177 至 0.0031499 | — |
| texture_equal_dose | sar_uncertain_continuous | sar_uncertain_continuous | Nabf | 64 | 0.00098832 | 0.00078989 至 0.0011956 | — |
| texture_equal_dose | sar_uncertain_continuous | sar_uncertain_continuous | Qabf | 64 | 0.00016583 | 0.00011108 至 0.00022076 | — |
| texture_equal_dose | sar_uncertain_continuous | sar_uncertain_continuous | VIF | 64 | 0.0011875 | 0.00088786 至 0.0015076 | — |
| texture_equal_dose | sar_uncertain_continuous | sar_uncertain_continuous | local_sar_edge_quality | 64 | 0.00041703 | 0.00029205 至 0.00053971 | — |
| texture_equal_dose | sar_uncertain_weak | sar_uncertain_weak | FMI | 64 | 0.0010609 | 0.00044339 至 0.0016248 | — |
| texture_equal_dose | sar_uncertain_weak | sar_uncertain_weak | Nabf | 64 | 0.00073125 | 0.00055904 至 0.0009104 | — |
| texture_equal_dose | sar_uncertain_weak | sar_uncertain_weak | Qabf | 64 | 0.00025404 | 0.00020203 至 0.00030517 | — |
| texture_equal_dose | sar_uncertain_weak | sar_uncertain_weak | VIF | 64 | 0.0016402 | 0.0012724 至 0.0020147 | — |
| texture_equal_dose | sar_uncertain_weak | sar_uncertain_weak | local_sar_edge_quality | 64 | 0.0032003 | 0.0025594 至 0.0039732 | — |
