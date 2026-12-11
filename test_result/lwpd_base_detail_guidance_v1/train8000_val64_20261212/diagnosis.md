# LWPD-E3 · 冻结 E2 的 Base–Detail 指导验证

## 完整 val64 判读

**Base 共识强度与 Detail 召回的关系因模态而异。** 匹配同景、空间格和源图边缘强度后，光学 Base 强组相对弱组的 Detail 位置召回在细、粗尺度分别低 **7.42** 和 **6.20 个百分点**，有效配对为 64 和 62 景，均通过 Holm 校正。SAR 的差值为 **+2.15 / +2.89 个百分点**，有效配对为 55 和 60 景，两项区间均跨零。Base 共识强度因此无法直接用作两路统一的 Detail 保留强度。

**Base 对共有代理有方向 Gate 之外的补充区分力。** 控制现有 Gate 和原始子带能量后，Base 强组的共有代理比例在两模态的 LH、HL、HH 六项对照中均高 **3.35–3.70 个百分点**，每项都在 64/64 景为正，Holm p=0.00360。这个结果验证了 Base 对独立源图共有代理的额外区分能力，尚未验证用它调节 Detail 会获得融合性能收益。

**三类 Detail 的同剂量贡献有差异，取决于模态与指标。** 128 个场景×模态组均完成面积和扰动能量匹配，每个条件使用 128 像素。相对等能量随机衰减，定向衰减共有、本源独有、不确定代理区时，SAR 局部边缘分数分别额外下降 **0.00963 / 0.00311 / 0.00682**，均通过 Holm 校正；光学共有、本源独有区分别额外下降 **0.00337 / 0.00096**，也通过校正。这些是各类相对其随机对照的结果，直接的跨类别局部边缘差值尚未通过 Holm 校正。整图上，SAR 共有、本源独有的 VIF 效应与不确定区存在校正后差异，但三类的 FMI 等能量对照均未通过校正。

**阶段三的设计边界。** 结果支持用 Base 共识区分结构代理，以及按模态和区域验证 Detail 处理方式。光学强 Base 区的召回短板与不确定区的可测贡献都应保留在对照里。现有冻结干预尚未证明 Base 引导能优于统一残差，也不足以把不确定响应当作噪声或确认真实地物语义。

---

阶段 both，固定 val64 中的 64 景。Base 由 Haar 低频单元的空间响应插值得到。指标仅验证结构代理，不作为人工地物语义标签。

阶段一将共有源边缘按 Base 共识强弱分组，在同景、同空间格、同源边缘强度分层内配对。另在方向 Gate 与原始子带能量分层后，比较 Base 共识对独立源图共有代理的补充区分度。配对差值均为高组减低组。

阶段二使用 Base 定义的共有、本源独有和不确定三类。每个接收模态独立干预，同景三类及区外随机对照的像素数与扰动平方范数完全匹配。幅度缩放使用六个候选区域的共同最小能量，部分像素为衰减；局部质量在同一目标像素上评分。正的随机减目标差值表示定向衰减使该指标更低，Nabf 的好坏方向相反。

本批有效的同景三类×对照模态组数为 128，阶段一不产生这一配对。区间按景重采样，主要检验按家族做 Holm 校正。

| 家族 | 比较 | 指标 | 景数 | 平均差 | 95% CI | Holm p |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| ablation | optical/own_only/E0_minus_target | FMI | 64 | 6.5322e-05 | -7.9097e-05 至 0.00021111 | — |
| ablation | optical/own_only/E0_minus_target | Nabf | 64 | 0.00013113 | 8.4977e-05 至 0.00018139 | — |
| ablation | optical/own_only/E0_minus_target | Qabf | 64 | 5.2457e-05 | 3.3828e-05 至 7.3299e-05 | — |
| ablation | optical/own_only/E0_minus_target | VIF | 64 | 9.9025e-05 | 6.3465e-05 至 0.00014044 | — |
| ablation | optical/own_only/E0_minus_target | local_optical_edge_quality | 64 | 0.00095136 | 0.00041029 至 0.0015866 | — |
| ablation | optical/own_only/excess_minus_uncertain | FMI | 64 | 0.00012059 | -0.00018179 至 0.00045 | 1 |
| ablation | optical/own_only/excess_minus_uncertain | Nabf | 64 | 6.1702e-05 | 2.5117e-05 至 0.00010147 | 0.028794 |
| ablation | optical/own_only/excess_minus_uncertain | Qabf | 64 | 1.0906e-05 | -8.0994e-06 至 3.0215e-05 | 1 |
| ablation | optical/own_only/excess_minus_uncertain | VIF | 64 | 7.9116e-06 | -1.2428e-05 至 2.838e-05 | 1 |
| ablation | optical/own_only/excess_minus_uncertain | local_optical_edge_quality | 57 | -0.00026754 | -0.0028959 至 0.0025666 | 1 |
| ablation | optical/own_only/random_minus_target | FMI | 64 | 7.0459e-05 | -0.00016045 至 0.00029027 | 1 |
| ablation | optical/own_only/random_minus_target | Nabf | 64 | 4.4051e-05 | 1.6362e-05 至 7.241e-05 | 0.10558 |
| ablation | optical/own_only/random_minus_target | Qabf | 64 | 7.4038e-06 | -5.3455e-06 至 2.2069e-05 | 1 |
| ablation | optical/own_only/random_minus_target | VIF | 64 | 9.8515e-06 | -7.1297e-06 至 2.6731e-05 | 1 |
| ablation | optical/own_only/random_minus_target | local_optical_edge_quality | 64 | 0.00096409 | 0.0004355 至 0.0016041 | 0.022196 |
| ablation | optical/shared/E0_minus_target | FMI | 64 | 5.8836e-05 | -0.00012675 至 0.00024585 | — |
| ablation | optical/shared/E0_minus_target | Nabf | 64 | 6.5448e-05 | 3.9848e-05 至 9.3831e-05 | — |
| ablation | optical/shared/E0_minus_target | Qabf | 64 | 4.2516e-05 | 2.6132e-05 至 6.0108e-05 | — |
| ablation | optical/shared/E0_minus_target | VIF | 64 | 5.7449e-05 | 3.4639e-05 至 8.3695e-05 | — |
| ablation | optical/shared/E0_minus_target | local_optical_edge_quality | 64 | 0.0034197 | 0.0017808 至 0.0055287 | — |
| ablation | optical/shared/excess_minus_uncertain | FMI | 64 | 0.00010169 | -0.00020988 至 0.00043847 | 1 |
| ablation | optical/shared/excess_minus_uncertain | Nabf | 64 | 3.7399e-06 | -2.4963e-05 至 3.2322e-05 | 1 |
| ablation | optical/shared/excess_minus_uncertain | Qabf | 64 | 7.6707e-07 | -1.9384e-05 至 2.0782e-05 | 1 |
| ablation | optical/shared/excess_minus_uncertain | VIF | 64 | -3.3281e-05 | -6.5997e-05 至 -3.2481e-06 | 1 |
| ablation | optical/shared/excess_minus_uncertain | local_optical_edge_quality | 57 | 0.00248 | -0.00052887 至 0.0058154 | 1 |
| ablation | optical/shared/random_minus_target | FMI | 64 | 5.1558e-05 | -0.00011512 至 0.00022551 | 1 |
| ablation | optical/shared/random_minus_target | Nabf | 64 | -1.3911e-05 | -3.8887e-05 至 1.0087e-05 | 1 |
| ablation | optical/shared/random_minus_target | Qabf | 64 | -2.7355e-06 | -1.6803e-05 至 1.2527e-05 | 1 |
| ablation | optical/shared/random_minus_target | VIF | 64 | -3.1341e-05 | -5.4892e-05 至 -1.1614e-05 | 0.034993 |
| ablation | optical/shared/random_minus_target | local_optical_edge_quality | 64 | 0.0033711 | 0.0016396 至 0.0054927 | 0.015597 |
| ablation | optical/uncertain/E0_minus_target | FMI | 64 | -8.4067e-05 | -0.00027223 至 8.7775e-05 | — |
| ablation | optical/uncertain/E0_minus_target | Nabf | 64 | 7.9719e-05 | 5.1423e-05 至 0.00011278 | — |
| ablation | optical/uncertain/E0_minus_target | Qabf | 64 | 4.9484e-05 | 3.2619e-05 至 6.8451e-05 | — |
| ablation | optical/uncertain/E0_minus_target | VIF | 64 | 9.342e-05 | 6.1618e-05 至 0.00012964 | — |
| ablation | optical/uncertain/E0_minus_target | local_optical_edge_quality | 57 | 0.0017287 | -0.0014144 至 0.0050377 | — |
| ablation | optical/uncertain/random_minus_target | FMI | 64 | -5.0133e-05 | -0.00028552 至 0.00016008 | 1 |
| ablation | optical/uncertain/random_minus_target | Nabf | 64 | -1.7651e-05 | -4.0786e-05 至 3.4366e-06 | 1 |
| ablation | optical/uncertain/random_minus_target | Qabf | 64 | -3.5025e-06 | -1.5869e-05 至 1.0603e-05 | 1 |
| ablation | optical/uncertain/random_minus_target | VIF | 64 | 1.9399e-06 | -1.8056e-05 至 2.2714e-05 | 1 |
| ablation | optical/uncertain/random_minus_target | local_optical_edge_quality | 57 | 0.0013181 | -0.001583 至 0.0039957 | 1 |
| ablation | sar/own_only/E0_minus_target | FMI | 64 | 0.0029303 | 0.0019029 至 0.0040131 | — |
| ablation | sar/own_only/E0_minus_target | Nabf | 64 | 0.00023328 | 0.00017723 至 0.00029208 | — |
| ablation | sar/own_only/E0_minus_target | Qabf | 64 | 0.00033413 | 0.00027564 至 0.00039467 | — |
| ablation | sar/own_only/E0_minus_target | VIF | 64 | 0.0023459 | 0.0018646 至 0.0028253 | — |
| ablation | sar/own_only/E0_minus_target | local_sar_edge_quality | 64 | 0.0030239 | 0.0016192 至 0.0045144 | — |
| ablation | sar/own_only/excess_minus_uncertain | FMI | 64 | 0.00043838 | -0.0012086 至 0.0019676 | 1 |
| ablation | sar/own_only/excess_minus_uncertain | Nabf | 64 | -0.00020355 | -0.0002827 至 -0.00012345 | 0.009998 |
| ablation | sar/own_only/excess_minus_uncertain | Qabf | 64 | -6.0175e-05 | -9.6626e-05 至 -2.409e-05 | 0.074785 |
| ablation | sar/own_only/excess_minus_uncertain | VIF | 64 | -0.00053525 | -0.00071237 至 -0.00036802 | 0.009998 |
| ablation | sar/own_only/excess_minus_uncertain | local_sar_edge_quality | 64 | -0.0037138 | -0.0077771 至 0.00067423 | 1 |
| ablation | sar/own_only/random_minus_target | FMI | 64 | 0.00017755 | -0.00074973 至 0.00097035 | 1 |
| ablation | sar/own_only/random_minus_target | Nabf | 64 | -0.00029183 | -0.00036434 至 -0.00021923 | 0.009998 |
| ablation | sar/own_only/random_minus_target | Qabf | 64 | -4.0525e-05 | -6.8526e-05 至 -1.2975e-05 | 0.14717 |
| ablation | sar/own_only/random_minus_target | VIF | 64 | -0.00033691 | -0.00045474 至 -0.00022705 | 0.009998 |
| ablation | sar/own_only/random_minus_target | local_sar_edge_quality | 64 | 0.0031095 | 0.0017139 至 0.0046584 | 0.009998 |
| ablation | sar/shared/E0_minus_target | FMI | 64 | 0.0025425 | 0.0015584 至 0.0035193 | — |
| ablation | sar/shared/E0_minus_target | Nabf | 64 | 0.00040395 | 0.00031244 至 0.00049834 | — |
| ablation | sar/shared/E0_minus_target | Qabf | 64 | 0.00029502 | 0.00023918 至 0.0003507 | — |
| ablation | sar/shared/E0_minus_target | VIF | 64 | 0.0019255 | 0.0015139 至 0.0023326 | — |
| ablation | sar/shared/E0_minus_target | local_sar_edge_quality | 64 | 0.0098008 | 0.0063356 至 0.013882 | — |
| ablation | sar/shared/excess_minus_uncertain | FMI | 64 | 0.00026393 | -0.0011823 至 0.0016648 | 1 |
| ablation | sar/shared/excess_minus_uncertain | Nabf | 64 | 3.8952e-05 | -4.2365e-05 至 0.0001213 | 1 |
| ablation | sar/shared/excess_minus_uncertain | Qabf | 64 | -9.4643e-05 | -0.00013478 至 -5.6533e-05 | 0.009998 |
| ablation | sar/shared/excess_minus_uncertain | VIF | 64 | -0.00083631 | -0.0010537 至 -0.00062551 | 0.009998 |
| ablation | sar/shared/excess_minus_uncertain | local_sar_edge_quality | 64 | 0.0028018 | -0.0011798 至 0.0070006 | 1 |
| ablation | sar/shared/random_minus_target | FMI | 64 | 3.1023e-06 | -0.0009244 至 0.00079026 | 1 |
| ablation | sar/shared/random_minus_target | Nabf | 64 | -4.9329e-05 | -0.00010263 至 6.334e-06 | 1 |
| ablation | sar/shared/random_minus_target | Qabf | 64 | -7.4992e-05 | -0.00010178 至 -4.7119e-05 | 0.009998 |
| ablation | sar/shared/random_minus_target | VIF | 64 | -0.00063797 | -0.00079986 至 -0.00048665 | 0.009998 |
| ablation | sar/shared/random_minus_target | local_sar_edge_quality | 64 | 0.0096251 | 0.0061649 至 0.01374 | 0.009998 |
| ablation | sar/uncertain/E0_minus_target | FMI | 64 | 0.0025401 | 0.0017449 至 0.0034274 | — |
| ablation | sar/uncertain/E0_minus_target | Nabf | 64 | 0.00041227 | 0.00032069 至 0.0005097 | — |
| ablation | sar/uncertain/E0_minus_target | Qabf | 64 | 0.00039695 | 0.00033399 至 0.00045926 | — |
| ablation | sar/uncertain/E0_minus_target | VIF | 64 | 0.0027935 | 0.0022221 至 0.0033745 | — |
| ablation | sar/uncertain/E0_minus_target | local_sar_edge_quality | 64 | 0.0069308 | 0.0033087 至 0.010851 | — |
| ablation | sar/uncertain/random_minus_target | FMI | 64 | -0.00026083 | -0.0010642 至 0.00056992 | 1 |
| ablation | sar/uncertain/random_minus_target | Nabf | 64 | -8.8281e-05 | -0.00014795 至 -3.2458e-05 | 0.16737 |
| ablation | sar/uncertain/random_minus_target | Qabf | 64 | 1.965e-05 | -7.6252e-06 至 4.7141e-05 | 1 |
| ablation | sar/uncertain/random_minus_target | VIF | 64 | 0.00019833 | 9.8232e-05 至 0.00030633 | 0.015597 |
| ablation | sar/uncertain/random_minus_target | local_sar_edge_quality | 64 | 0.0068233 | 0.0032087 至 0.010736 | 0.009998 |
| base_detail | optical/coarse | edge_recall | 62 | -0.062009 | -0.09181 至 -0.030775 | 0.00079984 |
| base_detail | optical/fine | edge_recall | 64 | -0.074201 | -0.10873 至 -0.03937 | 0.0011998 |
| base_detail | sar/coarse | edge_recall | 60 | 0.028912 | -0.0083785 至 0.066053 | 0.28474 |
| base_detail | sar/fine | edge_recall | 55 | 0.021465 | -0.017349 至 0.061634 | 0.29854 |
| direction_complement | optical/HH/base_given_gate_energy | shared_proxy_rate | 64 | 0.035627 | 0.030319 至 0.041541 | 0.0035993 |
| direction_complement | optical/HH/gate_given_base_energy | shared_proxy_rate | 64 | -0.0039311 | -0.0059187 至 -0.0019538 | 0.0043991 |
| direction_complement | optical/HH/gate_given_energy | shared_proxy_rate | 64 | -0.0034146 | -0.0065684 至 -0.00056716 | 0.19076 |
| direction_complement | optical/HL/base_given_gate_energy | shared_proxy_rate | 64 | 0.033517 | 0.028992 至 0.038241 | 0.0035993 |
| direction_complement | optical/HL/gate_given_base_energy | shared_proxy_rate | 64 | -0.0016958 | -0.0038629 至 0.00050977 | 0.76185 |
| direction_complement | optical/HL/gate_given_energy | shared_proxy_rate | 64 | -0.00093401 | -0.0039648 至 0.0018685 | 1 |
| direction_complement | optical/LH/base_given_gate_energy | shared_proxy_rate | 64 | 0.034268 | 0.02906 至 0.039943 | 0.0035993 |
| direction_complement | optical/LH/gate_given_base_energy | shared_proxy_rate | 64 | -0.0024506 | -0.0052461 至 0.00019191 | 0.60888 |
| direction_complement | optical/LH/gate_given_energy | shared_proxy_rate | 64 | -0.0026918 | -0.0064442 至 0.00041878 | 0.76185 |
| direction_complement | sar/HH/base_given_gate_energy | shared_proxy_rate | 64 | 0.036874 | 0.031515 至 0.043018 | 0.0035993 |
| direction_complement | sar/HH/gate_given_base_energy | shared_proxy_rate | 64 | 0.001597 | -0.00050977 至 0.0037105 | 0.76185 |
| direction_complement | sar/HH/gate_given_energy | shared_proxy_rate | 64 | 0.00054464 | -0.001267 至 0.0023416 | 1 |
| direction_complement | sar/HL/base_given_gate_energy | shared_proxy_rate | 64 | 0.037018 | 0.031501 至 0.043093 | 0.0035993 |
| direction_complement | sar/HL/gate_given_base_energy | shared_proxy_rate | 64 | 5.2167e-06 | -0.0015695 至 0.0015268 | 1 |
| direction_complement | sar/HL/gate_given_energy | shared_proxy_rate | 64 | -0.0022353 | -0.0040673 至 -0.00035035 | 0.20316 |
| direction_complement | sar/LH/base_given_gate_energy | shared_proxy_rate | 64 | 0.03702 | 0.031438 至 0.04307 | 0.0035993 |
| direction_complement | sar/LH/gate_given_base_energy | shared_proxy_rate | 64 | -0.0039176 | -0.0067471 至 -0.0015385 | 0.017996 |
| direction_complement | sar/LH/gate_given_energy | shared_proxy_rate | 64 | -0.006469 | -0.0094844 至 -0.0038615 | 0.0035993 |

## 阶段三判读条件

先看 Base 强弱的召回差是否在尺度间稳定，再确认控制方向门控与能量后仍能区分独立的共有代理。只有出现额外指导证据，且三类 Detail 在同剂量下的终图贡献有可重复差异，才进入差异化处理比较。区间过宽或配对覆盖不足时记为证据不足。区域删除只衡量当前冻结模型对这些响应的使用，能否从跨模态互补中获得增益需由阶段三另行验证。
