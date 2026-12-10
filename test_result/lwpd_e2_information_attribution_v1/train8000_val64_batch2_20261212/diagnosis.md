# LWPD-E2 跨模态信息归因 · Batch 2

冻结正式 train8000 检查点，固定 val64 中 64 景，终图采用 paper RGB→Y。
沿用 Batch 1 默认区域定义。运行时人工核验为 0/40，本轮按预先固定的结构代理分区。归档后另做了 [40 处 AI 视觉盲审](../train8000_val64_20261212/audit/assistant_blind_summary.json)，原人工核验表仍未填标，实验掩码与统计值保持原样。

Detail 屏蔽在区域内置零。独有区只处理对应模态，其余处理两源。随机对照在同景同模态的目标区外采样，匹配逐模态的扰动平方范数。最后一个随机像素可部分衰减。匹配不足的景不计入该配对。
各模态区域干预共 512 次非零目标，其中 511 次匹配成功。

C1 置零 Cross 的对侧输入，C2 置零本侧输入，C3 打乱对侧 8×8 特征块，C4 联合打乱对侧特征格点，各通道使用同一置换。置零可能产生分布外响应。局部块置换与像素置换保留联合通道分布，仍可能改变局部特征连续性。Haar 支撑投影允许不同区域相交。

Detail 删除差值定义为 E0−删除；等能量对照差值为随机删除−目标删除。Cross 差值为干预−E0。分支交互按删除损失定义为 I = Q(B删除)+Q(D删除)−Q(BD删除)−Q(E0)。置信区间重采样场景。等能量比较、Cross 空间选择性和分支交互各自做 Holm 校正。

| 家族 | 条件 | 区域 | 指标 | 景数 | 平均差 | 95% CI | Holm p |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| cross | optical_C1 | valid | FMI | 64 | -0.00029051 | -0.0048145 至 0.0043949 | — |
| cross | optical_C1 | valid | Nabf | 64 | -0.012043 | -0.016998 至 -0.0075436 | — |
| cross | optical_C1 | valid | Qabf | 64 | -0.0093835 | -0.012846 至 -0.0061347 | — |
| cross | optical_C1 | valid | VIF | 64 | -0.0071938 | -0.010191 至 -0.0043791 | — |
| cross | optical_C2 | valid | FMI | 64 | -0.0013867 | -0.0030396 至 0.00027123 | — |
| cross | optical_C2 | valid | Nabf | 64 | 0.0026454 | 0.0012263 至 0.0043713 | — |
| cross | optical_C2 | valid | Qabf | 64 | -0.0033092 | -0.0043272 至 -0.0023713 | — |
| cross | optical_C2 | valid | VIF | 64 | -0.0017733 | -0.0025507 至 -0.0011406 | — |
| cross | optical_C3 | valid | FMI | 64 | 0.0034891 | 0.0013168 至 0.0056786 | — |
| cross | optical_C3 | valid | Nabf | 64 | 0.00090517 | 0.00028204 至 0.0017259 | — |
| cross | optical_C3 | valid | Qabf | 64 | -0.0065616 | -0.0089504 至 -0.0043636 | — |
| cross | optical_C3 | valid | VIF | 64 | -0.0032581 | -0.0046547 至 -0.0019714 | — |
| cross | optical_C4 | valid | FMI | 64 | 0.0049652 | 0.0028253 至 0.0072955 | — |
| cross | optical_C4 | valid | Nabf | 64 | -0.00025127 | -0.00095742 至 0.00063302 | — |
| cross | optical_C4 | valid | Qabf | 64 | -0.0051298 | -0.0069604 至 -0.0033792 | — |
| cross | optical_C4 | valid | VIF | 64 | -0.0021994 | -0.0034156 至 -0.0011867 | — |
| cross | sar_C1 | valid | FMI | 64 | 0.00012453 | -0.0020891 至 0.0022304 | — |
| cross | sar_C1 | valid | Nabf | 64 | -0.0017078 | -0.0046268 至 0.0011645 | — |
| cross | sar_C1 | valid | Qabf | 64 | -0.0015299 | -0.0020099 至 -0.0010535 | — |
| cross | sar_C1 | valid | VIF | 64 | -0.0015525 | -0.0020229 至 -0.0010959 | — |
| cross | sar_C2 | valid | FMI | 64 | -0.0014669 | -0.0030616 至 -0.00020943 | — |
| cross | sar_C2 | valid | Nabf | 64 | 0.00099654 | -0.00043958 至 0.0024665 | — |
| cross | sar_C2 | valid | Qabf | 64 | -0.000719 | -0.00095895 至 -0.00049789 | — |
| cross | sar_C2 | valid | VIF | 64 | -0.00081164 | -0.0011868 至 -0.00046765 | — |
| cross | sar_C3 | valid | FMI | 64 | 0.00025348 | -0.00052896 至 0.00098868 | — |
| cross | sar_C3 | valid | Nabf | 64 | -0.0010591 | -0.0014859 至 -0.00067442 | — |
| cross | sar_C3 | valid | Qabf | 64 | -0.00060372 | -0.00083525 至 -0.00038907 | — |
| cross | sar_C3 | valid | VIF | 64 | -0.00027963 | -0.00060344 至 -2.6902e-05 | — |
| cross | sar_C4 | valid | FMI | 64 | 0.00028183 | -0.00031349 至 0.00091403 | — |
| cross | sar_C4 | valid | Nabf | 64 | -0.0014406 | -0.0019914 至 -0.00093626 | — |
| cross | sar_C4 | valid | Qabf | 64 | -0.00047235 | -0.00064759 至 -0.00030553 | — |
| cross | sar_C4 | valid | VIF | 64 | -0.00016887 | -0.00045484 至 5.6589e-05 | — |
| cross_selectivity | optical_C3 | shared_minus_uncertain | gate_abs_delta | 64 | -0.0089124 | -0.017694 至 -0.00057685 | 0.045791 |
| cross_selectivity | optical_C4 | shared_minus_uncertain | gate_abs_delta | 64 | -0.011854 | -0.020833 至 -0.0033735 | 0.019596 |
| cross_selectivity | sar_C3 | shared_minus_uncertain | gate_abs_delta | 64 | 0.0030393 | 0.0019103 至 0.0042996 | 0.00079984 |
| cross_selectivity | sar_C4 | shared_minus_uncertain | gate_abs_delta | 64 | 0.0025686 | 0.0014832 至 0.0037276 | 0.00079984 |
| detail_vs_matched | optical_only | optical_only | FMI | 63 | -9.5835e-05 | -0.0021796 至 0.0028697 | 1 |
| detail_vs_matched | optical_only | optical_only | Nabf | 63 | -0.0034849 | -0.004797 至 -0.0022186 | 0.0043991 |
| detail_vs_matched | optical_only | optical_only | Qabf | 63 | -0.001897 | -0.0025049 至 -0.0013671 | 0.0043991 |
| detail_vs_matched | optical_only | optical_only | VIF | 63 | -0.00080628 | -0.0012404 至 -0.00041218 | 0.0043991 |
| detail_vs_matched | optical_only | optical_only | local_optical_edge_quality | 63 | 0.012561 | 0.0083545 至 0.016587 | 0.0043991 |
| detail_vs_matched | optical_only | optical_only | local_sar_edge_quality | 63 | 7.5679e-05 | -0.0012445 至 0.0014924 | — |
| detail_vs_matched | sar_only | sar_only | FMI | 64 | 0.022825 | 0.016487 至 0.029739 | 0.0043991 |
| detail_vs_matched | sar_only | sar_only | Nabf | 64 | -0.019272 | -0.022448 至 -0.016096 | 0.0043991 |
| detail_vs_matched | sar_only | sar_only | Qabf | 64 | -0.0019356 | -0.0027224 至 -0.0012462 | 0.0043991 |
| detail_vs_matched | sar_only | sar_only | VIF | 64 | -0.0062539 | -0.0080612 至 -0.0046001 | 0.0043991 |
| detail_vs_matched | sar_only | sar_only | local_optical_edge_quality | 64 | -0.0068974 | -0.0096057 至 -0.004426 | — |
| detail_vs_matched | sar_only | sar_only | local_sar_edge_quality | 64 | 0.058588 | 0.055472 至 0.061509 | 0.0043991 |
| detail_vs_matched | shared | shared | FMI | 64 | 0.0048142 | 0.0024416 至 0.0073932 | 0.0043991 |
| detail_vs_matched | shared | shared | Nabf | 64 | -0.0019085 | -0.0022694 至 -0.0015792 | 0.0043991 |
| detail_vs_matched | shared | shared | Qabf | 64 | -0.00051884 | -0.00069648 至 -0.00037052 | 0.0043991 |
| detail_vs_matched | shared | shared | VIF | 64 | -0.0046822 | -0.0056498 至 -0.0037761 | 0.0043991 |
| detail_vs_matched | shared | shared | local_optical_edge_quality | 64 | -0.0072709 | -0.014068 至 -0.00042598 | — |
| detail_vs_matched | shared | shared | local_sar_edge_quality | 64 | 0.040677 | 0.035691 至 0.045309 | — |
| detail_vs_matched | uncertain_texture | uncertain_texture | FMI | 64 | 0.020059 | 0.0138 至 0.026341 | 0.0043991 |
| detail_vs_matched | uncertain_texture | uncertain_texture | Nabf | 64 | -0.016646 | -0.018939 至 -0.014255 | 0.0043991 |
| detail_vs_matched | uncertain_texture | uncertain_texture | Qabf | 64 | -0.00089966 | -0.0014907 至 -0.00037368 | 0.0089982 |
| detail_vs_matched | uncertain_texture | uncertain_texture | VIF | 64 | -0.0075078 | -0.0090854 至 -0.0059283 | 0.0043991 |
| detail_vs_matched | uncertain_texture | uncertain_texture | local_optical_edge_quality | 64 | 0.011443 | 0.006007 至 0.016852 | — |
| detail_vs_matched | uncertain_texture | uncertain_texture | local_sar_edge_quality | 64 | 0.067559 | 0.063322 至 0.072473 | — |
| detail_vs_matched | weak_texture | weak_texture | FMI | 64 | -0.017661 | -0.024836 至 -0.011198 | 0.0043991 |
| detail_vs_matched | weak_texture | weak_texture | Nabf | 64 | -0.0046873 | -0.0062019 至 -0.0032327 | 0.0043991 |
| detail_vs_matched | weak_texture | weak_texture | Qabf | 64 | 0.006564 | 0.0057199 至 0.0074546 | 0.0043991 |
| detail_vs_matched | weak_texture | weak_texture | VIF | 64 | -0.00023477 | -0.0024131 至 0.0020031 | 1 |
| detail_vs_matched | weak_texture | weak_texture | local_optical_edge_quality | 6 | -0.036565 | -0.11394 至 0.010689 | — |
| detail_vs_matched | weak_texture | weak_texture | local_sar_edge_quality | 12 | 0.11431 | -0.056591 至 0.30395 | — |
| interaction | shared | shared | FMI | 64 | -0.0089111 | -0.013991 至 -0.0039922 | 0.0015997 |
| interaction | shared | shared | Nabf | 64 | -0.00054755 | -0.00079831 至 -0.00027932 | 0.0015997 |
| interaction | shared | shared | Qabf | 64 | -0.00099093 | -0.0011768 至 -0.00081998 | 0.0015997 |
| interaction | shared | shared | VIF | 64 | -0.0069818 | -0.0083768 至 -0.0056201 | 0.0015997 |
| interaction | shared | shared | local_optical_edge_quality | 64 | 0.012907 | 0.0070361 至 0.01884 | — |
| interaction | shared | shared | local_sar_edge_quality | 64 | 0.017747 | 0.0079094 至 0.028381 | — |
| interaction | weak_texture | weak_texture | FMI | 64 | -0.054386 | -0.073008 至 -0.036988 | 0.0015997 |
| interaction | weak_texture | weak_texture | Nabf | 64 | -0.013901 | -0.016222 至 -0.011572 | 0.0015997 |
| interaction | weak_texture | weak_texture | Qabf | 64 | -0.028145 | -0.031247 至 -0.024782 | 0.0015997 |
| interaction | weak_texture | weak_texture | VIF | 64 | -0.078956 | -0.09121 至 -0.066641 | 0.0015997 |
| interaction | weak_texture | weak_texture | local_optical_edge_quality | 6 | 0.0069464 | -0.0099064 至 0.035247 | — |
| interaction | weak_texture | weak_texture | local_sar_edge_quality | 12 | -0.14193 | -0.32452 至 0.0093644 | — |

## 完整 val64 判读

**独有代理区的 Detail 对本源局部边缘有贡献。** 相比同景等能量随机删除，定向删除造成的额外局部边缘损失为光学 **0.01256**（63 景）和 SAR **0.05859**（64 景），两项 Holm p 均为 0.00440。只有场景 1677 的光学独有代理区无法在区外找到足够的匹配能量。SAR 独有代理区额外 FMI 损失为 **0.02283**，光学独有代理区 FMI 的区间跨零。定向删除这两类区域时，Qabf、VIF 比等能量随机删除高，Nabf 也更高。局部贡献与整图指标呈现不同的取舍。

**SAR 局部贡献的语义范围。** Batch 1 的 AI 盲审中，10 处 SAR 独有代理样本有 0 处被判为可辨认的 SAR 独有地物，5 处被判为不确定纹理。这与 Batch 2 的删除证据回答的是不同问题：定向删除说明这批代理位置的 SAR 响应参与终图边缘成形；真实 SAR 独有地物是否在这些位置受到保护，仍需人工核验。报告中的 SAR 独有区指标均以脚本的 `sar_only` 掩码为准。 [逐图盲审记录](../train8000_val64_20261212/audit/assistant_blind_review.csv)

**不确定纹理具有可测的信息贡献。** 相对等能量随机删除，定向删除这一类区域的 FMI 额外损失 **0.02006**，局部 SAR 边缘额外损失 **0.06756**，Nabf 更高 **0.01665**。FMI 与 Nabf 的等能量比较通过 Holm 校正。类别仍来自结构代理，局部边缘损失衡量的是响应对融合的贡献。

**Cross 对空间排列敏感，光学与 SAR 的区域选择性方向相反。** 块打乱及格点打乱均改变门控。光学 Cross 的“共有区减不确定区”绝对门控变化分别为 **−0.00891、−0.01185**；SAR 分别为 **+0.00304、+0.00257**，四项 Holm p 均小于 0.05。块打乱后，两模态的 Qabf 均下降，光学侧下降 **0.00656**，SAR 侧下降 **0.00060**。两种置换均保留对侧上下文的通道联合分布，但会改变对齐与局部布局。几何对应和局部连续性的独立贡献仍待拆分。

**Base–Detail 的整图删除损失呈次加性，弱纹理区更明显。** 共有区的 FMI/Qabf/VIF 交互为 **−0.00891 / −0.00099 / −0.00698**，弱纹理区为 **−0.05439 / −0.02814 / −0.07896**，这些比较均通过 Holm 校正。以弱纹理区 VIF 为例，Base 和 Detail 单独删除的平均损失分别为 **0.26203** 和 **0.08943**，联合删除为 **0.27250**。该模式与当前冻结后端上的功能重叠或非线性响应相符。弱纹理区局部边缘只覆盖 6 景光学和 12 景 SAR，局部交互证据较弱。
