# 实验数据索引

更新时间：2026-12-10  
Schema：v1

## 使用规则

- 只有 `comparable_group` 完全相同的实验才能直接进入同一张定量对比表。
- 新实验必须先写入 `EXPERIMENT_REGISTRY.json`，再执行校验和渲染。
- `test`、`val`、offset、样本数、checkpoint、评价器或输出策略任一不同，都必须使用不同分组。
- Markdown 仅用于阅读；JSON 注册表和原始结果文件才是事实来源。

校验命令：

```cmd
cd /d D:\#imageInfusion\CDDFuse
.venv\Scripts\python.exe maintain_experiment_index.py --check --render
```

## BISHIP-F1A-TRAIN-35D010C0B1083797

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| BISHIP-F1A-TRAIN-35D010C0B1083797 | BiSHIP F1-A B2 | training_complete | train@0 | 1024 | loss=1.0594, fusion=1.0554, grad_norm_max=5.0752, skipped_steps=0.0000 |

来源：

- `BISHIP-F1A-TRAIN-35D010C0B1083797`：`test_result/biship_v1/f1a_seed42/heads/B2/training.json`；checkpoint `test_result/biship_v1/f1a_seed42/heads/B2/head.pth`。

## BISHIP-F1A-TRAIN-4E0D9AC8A13C4996

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| BISHIP-F1A-TRAIN-4E0D9AC8A13C4996 | BiSHIP F1-A B1 | training_complete | train@0 | 1024 | loss=1.0535, fusion=1.0495, grad_norm_max=4.0454, skipped_steps=0.0000 |

来源：

- `BISHIP-F1A-TRAIN-4E0D9AC8A13C4996`：`test_result/biship_v1/f1a_seed42/heads/B1/training.json`；checkpoint `test_result/biship_v1/f1a_seed42/heads/B1/head.pth`。

## BISHIP-F1A-TRAIN-603C7A3FBFC5D3E1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| BISHIP-F1A-TRAIN-603C7A3FBFC5D3E1 | BiSHIP F1-A B3 | training_complete | train@0 | 1024 | loss=1.0720, fusion=1.0680, grad_norm_max=15.1775, skipped_steps=0.0000 |

来源：

- `BISHIP-F1A-TRAIN-603C7A3FBFC5D3E1`：`test_result/biship_v1/f1a_seed42/heads/B3/training.json`；checkpoint `test_result/biship_v1/f1a_seed42/heads/B3/head.pth`。

## BISHIP-F1A-TRAIN-9E35A78332342361

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| BISHIP-F1A-TRAIN-9E35A78332342361 | BiSHIP F1-A B7 | training_complete | train@0 | 1024 | loss=1.0540, fusion=1.0500, grad_norm_max=4.1738, skipped_steps=0.0000 |

来源：

- `BISHIP-F1A-TRAIN-9E35A78332342361`：`test_result/biship_v1/f1a_seed42/heads/B7/training.json`；checkpoint `test_result/biship_v1/f1a_seed42/heads/B7/head.pth`。

## BISHIP-F1A-TRAIN-CBE991FEDA3923A0

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| BISHIP-F1A-TRAIN-CBE991FEDA3923A0 | BiSHIP F1-A B0 | training_complete | train@0 | 1024 | loss=1.0330, fusion=1.0290, grad_norm_max=3.9420, skipped_steps=0.0000 |

来源：

- `BISHIP-F1A-TRAIN-CBE991FEDA3923A0`：`test_result/biship_v1/f1a_seed42/heads/B0/training.json`；checkpoint `test_result/biship_v1/f1a_seed42/heads/B0/head.pth`。

## E2-EQUAL-FINAL-DIAG-25CE0636FEED

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-EQUAL-FINAL-DIAG-25CE0636FEED | Frozen E2 equal final-effect source intervention | diagnostic_fixed_subset | val@0 | 16 | calibrated_conditions=384.0000 |

来源：

- `E2-EQUAL-FINAL-DIAG-25CE0636FEED`：`test_result/e2_equal_final_effect_v1/val16_strength004_seed42/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE11412

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE11412 | E2 + PAC-Mamba residual scale intervention (0, 0.5, 1) | diagnostic_single_scene | val@599 | 1 | original_e2_nabf=0.0343, pac_off_nabf=0.0460, pac_half_nabf=0.0465, pac_on_nabf=0.0474, on_off_raw_mae=0.0008, applied_residual_rms_ratio=0.0132 |

来源：

- `E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE11412`：`test_result/e2_pac_mamba_diagnosis_v1/val_scene11412/summary.json`；checkpoint `models/e2_pac_mamba_v1/seed42/epoch_012.pth`。

## E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE15600

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE15600 | E2 + PAC-Mamba residual scale intervention (0, 0.5, 1) | diagnostic_single_scene | val@799 | 1 | original_e2_nabf=0.1142, pac_off_nabf=0.1186, pac_half_nabf=0.1185, pac_on_nabf=0.1179, on_off_raw_mae=0.0019, applied_residual_rms_ratio=0.0111 |

来源：

- `E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE15600`：`test_result/e2_pac_mamba_diagnosis_v1/val_scene15600/summary.json`；checkpoint `models/e2_pac_mamba_v1/seed42/epoch_012.pth`。

## E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE19977

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE19977 | E2 + PAC-Mamba residual scale intervention (0, 0.5, 1) | diagnostic_single_scene | val@999 | 1 | original_e2_nabf=0.1339, pac_off_nabf=0.1305, pac_half_nabf=0.1306, pac_on_nabf=0.1306, on_off_raw_mae=0.0024, applied_residual_rms_ratio=0.0113 |

来源：

- `E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE19977`：`test_result/e2_pac_mamba_diagnosis_v1/val_scene19977/summary.json`；checkpoint `models/e2_pac_mamba_v1/seed42/epoch_012.pth`。

## E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE3616

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE3616 | E2 + PAC-Mamba residual scale intervention (0, 0.5, 1) | diagnostic_single_scene | val@199 | 1 | original_e2_nabf=0.0358, pac_off_nabf=0.0497, pac_half_nabf=0.0498, pac_on_nabf=0.0515, on_off_raw_mae=0.0008, applied_residual_rms_ratio=0.0127 |

来源：

- `E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE3616`：`test_result/e2_pac_mamba_diagnosis_v1/val_scene3616/summary.json`；checkpoint `models/e2_pac_mamba_v1/seed42/epoch_012.pth`。

## E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE4

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE4 | E2 + PAC-Mamba residual scale intervention (0, 0.5, 1) | diagnostic_single_scene | val@0 | 1 | original_e2_nabf=0.0511, pac_off_nabf=0.0667, pac_half_nabf=0.0680, pac_on_nabf=0.0687, on_off_raw_mae=0.0008, applied_residual_rms_ratio=0.0118 |

来源：

- `E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE4`：`test_result/e2_pac_mamba_diagnosis_v1/val_scene4/summary.json`；checkpoint `models/e2_pac_mamba_v1/seed42/epoch_012.pth`。

## E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE7377

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE7377 | E2 + PAC-Mamba residual scale intervention (0, 0.5, 1) | diagnostic_single_scene | val@399 | 1 | original_e2_nabf=0.0254, pac_off_nabf=0.0395, pac_half_nabf=0.0403, pac_on_nabf=0.0411, on_off_raw_mae=0.0006, applied_residual_rms_ratio=0.0128 |

来源：

- `E2-PAC-MAMBA-V1-RESIDUAL-DIAG-VAL-SCENE7377`：`test_result/e2_pac_mamba_diagnosis_v1/val_scene7377/summary.json`；checkpoint `models/e2_pac_mamba_v1/seed42/epoch_012.pth`。

## E2-SOURCE-OBJECTIVE-PROBE-V1-211-E326C674B7

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-SOURCE-OBJECTIVE-PROBE-V1-211-E326C674B7-e2 | E2 source-objective v1: e2 | diagnostic_fixed_subset | val@0 | 1 | EN=7.4785, MI=4.2120, FMI=0.9086, PSNR=16.5352, Qabf=0.8835, Nabf=0.0317, AG=25.4296, SF=56.1296, SD=48.7349, CC=0.5239, SCD=1.0299, SSIM=0.5214, MS_SSIM=0.5371, VIF=0.3947 |
| E2-SOURCE-OBJECTIVE-PROBE-V1-211-E326C674B7-old_target | E2 source-objective v1: old_target | diagnostic_fixed_subset | val@0 | 1 | EN=7.4767, MI=4.2505, FMI=0.9125, PSNR=16.5439, Qabf=0.8841, Nabf=0.0302, AG=25.3752, SF=56.0460, SD=48.6836, CC=0.5240, SCD=1.0330, SSIM=0.5216, MS_SSIM=0.5372, VIF=0.3981 |
| E2-SOURCE-OBJECTIVE-PROBE-V1-211-E326C674B7-new_target | E2 source-objective v1: new_target | diagnostic_fixed_subset | val@0 | 1 | EN=7.4740, MI=4.2528, FMI=0.9171, PSNR=16.5567, Qabf=0.8840, Nabf=0.0277, AG=25.3228, SF=55.9523, SD=48.5990, CC=0.5241, SCD=1.0339, SSIM=0.5218, MS_SSIM=0.5373, VIF=0.3982 |

来源：

- `E2-SOURCE-OBJECTIVE-PROBE-V1-211-E326C674B7-e2`：`test_result/e2_source_objective_probe_v1/scene211_image/e2/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `E2-SOURCE-OBJECTIVE-PROBE-V1-211-E326C674B7-old_target`：`test_result/e2_source_objective_probe_v1/scene211_image/old_target/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `E2-SOURCE-OBJECTIVE-PROBE-V1-211-E326C674B7-new_target`：`test_result/e2_source_objective_probe_v1/scene211_image/new_target/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## E2-TARGET-DIAG-749FF4BFE485

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-TARGET-DIAG-749FF4BFE485 | Saved E2-B/G1 target-conflict and BGC1 diagnostic; no candidate training | diagnostic_fixed_subset | val@0 | 6 | target_gap_abs_mean=0.3836, correction_mean=0.0425, removed_excess_ratio=0.0462 |

来源：

- `E2-TARGET-DIAG-749FF4BFE485`：`test_result/e2_target_diagnosis_v1/fixed6_review_v1/summary.json`；checkpoint `models/e2_general_loss_v1/b_seed42/epoch_016.pth`。

## E2-TARGET-DIAG-E5D71BD3E750

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-TARGET-DIAG-E5D71BD3E750 | Saved E2-B/G1 target-conflict and BGC1 diagnostic; no candidate training | diagnostic_single_scene | val@0 | 1 | target_gap_abs_mean=0.4231, correction_mean=0.0374, removed_excess_ratio=0.0448 |

来源：

- `E2-TARGET-DIAG-E5D71BD3E750`：`test_result/e2_target_diagnosis_v1/scene4_fp32_20261104/summary.json`；checkpoint `models/e2_general_loss_v1/b_seed42/epoch_016.pth`。

## E2-TARGET-DIAG-EE5E90C58906

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-TARGET-DIAG-EE5E90C58906 | Saved E2-B/G1 target-conflict and BGC1 diagnostic; no candidate training | diagnostic_single_scene | val@0 | 1 | target_gap_abs_mean=0.4231, correction_mean=0.0374, removed_excess_ratio=0.0448 |

来源：

- `E2-TARGET-DIAG-EE5E90C58906`：`test_result/e2_target_diagnosis_v1/scene4_20261104/summary.json`；checkpoint `models/e2_general_loss_v1/b_seed42/epoch_016.pth`。

## LLCTX-SINGLE-DIAG-4E0745F092DC

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| LLCTX-SINGLE-DIAG-4E0745F092DC | LL-context current-output on/off; original E2 as single-scene reference | diagnostic_single_scene | val@0 | 1 | on_off_raw_mae=0.0055, on_off_u8_changed_fraction=0.9120, on_nabf=0.0709, off_nabf=0.0680, original_nabf=0.0511 |

来源：

- `LLCTX-SINGLE-DIAG-4E0745F092DC`：`test_result/lwpd_llctx_diagnosis_v1/scene4_20261104/summary.json`；checkpoint `models/lwpd_e2_llctx_v1/seed42/epoch_012.pth`。

## LLCTX-SINGLE-DIAG-C27319CA6B86

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| LLCTX-SINGLE-DIAG-C27319CA6B86 | LL-context one-scene intervention probes; original E2 as reference | diagnostic_single_scene | val@0 | 1 | on_off_raw_mae=0.0055, on_off_u8_changed_fraction=0.9120, on_nabf=0.0709, off_nabf=0.0680, original_nabf=0.0511 |

来源：

- `LLCTX-SINGLE-DIAG-C27319CA6B86`：`test_result/lwpd_llctx_diagnosis_v1/scene4_repair_probes_20261104/summary.json`；checkpoint `models/lwpd_e2_llctx_v1/seed42/epoch_012.pth`。

## MARS-FROZEN-PRIOR-0E1CEBB6F330

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| MARS-FROZEN-PRIOR-0E1CEBB6F330 | Frozen MaRS vs E2 optical edge linear probe | invalid | val@0 | 8 | val_count=8.0000 |

来源：

- `MARS-FROZEN-PRIOR-0E1CEBB6F330`：`test_result/mars_frozen_prior_probe_v1/smoke_train8_val8_gray/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## MARS-FROZEN-PRIOR-5A89C5152272

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| MARS-FROZEN-PRIOR-5A89C5152272 | Frozen MaRS vs E2 optical edge linear probe | invalid | val@0 | 8 | val_count=8.0000 |

来源：

- `MARS-FROZEN-PRIOR-5A89C5152272`：`test_result/mars_frozen_prior_probe_v1/train32_val8_gray_seed42/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## MARS-FROZEN-PRIOR-B0508DF657FF

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| MARS-FROZEN-PRIOR-B0508DF657FF | Frozen E2 + MaRS incremental structure admission screen (v3) | diagnostic_fixed_subset | val@0 | 64 | val_count=64.0000 |

来源：

- `MARS-FROZEN-PRIOR-B0508DF657FF`：`test_result/mars_frozen_prior_probe_v3/train32_val64_gray_d32/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## MFFA-V1-PHASE1-QXS-VAL1000-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| MFFA-V1-PHASE1-QXS-VAL1000 | MFFA v1 Phase-1 symmetric frequency autoencoder | development_passed | val@0 | 1000 | optical_mae=0.0000, optical_ssim=1.0000, sar_mae=0.0004, sar_psnr=59.7408, sar_ssim=1.0000, optical_high=0.0127, sar_high=0.0081 |

来源：

- `MFFA-V1-PHASE1-QXS-VAL1000`：`test_result/mffa_v1/phase1_dtypefix_seed42_val1000/summary.json`；checkpoint `models/mffa_v1/phase1_dtypefix_seed42/best.pth`。

## QXS-ASCD-V1-FROZEN-SEED42-TEST1000-EPOCH04-REF-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-ASCD-V1-FROZEN-SEED42-TEST1000-EPOCH04-REF-FMI-CF0 | 光学 Base 锚定 E2 | formal_test | test@0 | 1000 | 0.6783 | 0.8130 | 0.0196 | 0.5267 | 0.5866 | 0.3909 |
| QXS-ASCD-V1-FROZEN-SEED42-TEST1000-EPOCH04-REF-FMI-CF1 | CF1 原位加权 | formal_test | test@0 | 1000 | 0.7193 | 0.8127 | 0.0156 | 0.5249 | 0.5861 | 0.4063 |
| QXS-ASCD-V1-FROZEN-SEED42-TEST1000-EPOCH04-REF-FMI-ASCD-V1 | 冻结 E2 前端 + ASCD-V1 | formal_test | test@0 | 1000 | 0.5622 | 0.7816 | 0.0228 | 0.5209 | 0.6010 | 0.3415 |

来源：

- `QXS-ASCD-V1-FROZEN-SEED42-TEST1000-EPOCH04-REF-FMI-CF0`：`test_result/e2_ascd_v1_frozen/test1000/epoch_004/registry_metrics.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-ASCD-V1-FROZEN-SEED42-TEST1000-EPOCH04-REF-FMI-CF1`：`test_result/e2_ascd_v1_frozen/test1000/epoch_004/registry_metrics.json`；checkpoint `models/e2_cfdr_v21_frozen/seed42/to_epoch_004/CF1/epoch_004.pth`。
- `QXS-ASCD-V1-FROZEN-SEED42-TEST1000-EPOCH04-REF-FMI-ASCD-V1`：`test_result/e2_ascd_v1_frozen/test1000/epoch_004/registry_metrics.json`；checkpoint `models/e2_ascd_v1_frozen/seed42/epoch_004.pth`。

## QXS-ASCD-V1-FROZEN-SEED42-TRAIN8000-EPOCH04

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-ASCD-V1-FROZEN-SEED42-TRAIN8000-EPOCH04 | 冻结 E2 前端 + ASCD-V1 | training_complete | train@0 | 8000 | train_loss=0.9980 |

来源：

- `QXS-ASCD-V1-FROZEN-SEED42-TRAIN8000-EPOCH04`：`models/e2_ascd_v1_frozen/seed42/history.csv`；checkpoint `models/e2_ascd_v1_frozen/seed42/epoch_004.pth`。

## QXS-BISHIP-F1A-VAL64-A0128EAB50EAFC55

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-BISHIP-F1A-VAL64-A0128EAB50EAFC55-B0 | BiSHIP F1A B0 | development_validation | val@0 | 64 | 0.6525 | 0.7905 | 0.0264 | 0.5324 | 0.5875 | 0.3391 |
| QXS-BISHIP-F1A-VAL64-A0128EAB50EAFC55-B1 | BiSHIP F1A B1 | development_validation | val@0 | 64 | 0.6363 | 0.7888 | 0.0272 | 0.5319 | 0.5875 | 0.3344 |
| QXS-BISHIP-F1A-VAL64-A0128EAB50EAFC55-B2 | BiSHIP F1A B2 | development_validation | val@0 | 64 | 0.6368 | 0.7887 | 0.0269 | 0.5322 | 0.5881 | 0.3325 |
| QXS-BISHIP-F1A-VAL64-A0128EAB50EAFC55-B3 | BiSHIP F1A B3 | development_validation | val@0 | 64 | 0.6321 | 0.7873 | 0.0279 | 0.5312 | 0.5874 | 0.3303 |
| QXS-BISHIP-F1A-VAL64-A0128EAB50EAFC55-B7 | BiSHIP F1A B7 | development_validation | val@0 | 64 | 0.6384 | 0.7885 | 0.0274 | 0.5312 | 0.5881 | 0.3346 |

来源：

- `QXS-BISHIP-F1A-VAL64-A0128EAB50EAFC55-B0`：`test_result/biship_v1/f1a_seed42/val64/B0/metrics.csv`；checkpoint `test_result/biship_v1/f1a_seed42/heads/B0/head.pth`。
- `QXS-BISHIP-F1A-VAL64-A0128EAB50EAFC55-B1`：`test_result/biship_v1/f1a_seed42/val64/B1/metrics.csv`；checkpoint `test_result/biship_v1/f1a_seed42/heads/B1/head.pth`。
- `QXS-BISHIP-F1A-VAL64-A0128EAB50EAFC55-B2`：`test_result/biship_v1/f1a_seed42/val64/B2/metrics.csv`；checkpoint `test_result/biship_v1/f1a_seed42/heads/B2/head.pth`。
- `QXS-BISHIP-F1A-VAL64-A0128EAB50EAFC55-B3`：`test_result/biship_v1/f1a_seed42/val64/B3/metrics.csv`；checkpoint `test_result/biship_v1/f1a_seed42/heads/B3/head.pth`。
- `QXS-BISHIP-F1A-VAL64-A0128EAB50EAFC55-B7`：`test_result/biship_v1/f1a_seed42/val64/B7/metrics.csv`；checkpoint `test_result/biship_v1/f1a_seed42/heads/B7/head.pth`。

## QXS-CDDFUSE-LWPD-ANCHOR-ARCHIVES-TEST1000-V1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-CDDFUSE-LWPD-ANCHOR-ARCHIVES-TEST1000-V1-control | 原版 CDDFuse（从头训练） | archived_test_comparison | test@0 | 1000 | 0.6597 | 0.7855 | 0.0327 | 0.5286 | 0.5933 | 0.3571 |
| QXS-CDDFUSE-LWPD-ANCHOR-ARCHIVES-TEST1000-V1-lwpd | CDDFuse＋仅替换 LWPD-E2 分解 | archived_test_comparison | test@0 | 1000 | 0.6471 | 0.7898 | 0.0252 | 0.5355 | 0.5968 | 0.3513 |
| QXS-CDDFUSE-LWPD-ANCHOR-ARCHIVES-TEST1000-V1-optical_base | LWPD-E2 光学 Base 锚定版 | archived_test_comparison | test@0 | 1000 | 0.6783 | 0.8130 | 0.0196 | 0.5267 | 0.5875 | 0.3909 |

来源：

- `QXS-CDDFUSE-LWPD-ANCHOR-ARCHIVES-TEST1000-V1-control`：`test_result/cddfuse_lwpd_replacement_v1/test1000_three_arm_comparison_v1/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/control/epoch_016.pth`。
- `QXS-CDDFUSE-LWPD-ANCHOR-ARCHIVES-TEST1000-V1-lwpd`：`test_result/cddfuse_lwpd_replacement_v1/test1000_three_arm_comparison_v1/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。
- `QXS-CDDFUSE-LWPD-ANCHOR-ARCHIVES-TEST1000-V1-optical_base`：`test_result/cddfuse_lwpd_replacement_v1/test1000_three_arm_comparison_v1/registry_metrics.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-CDDFUSE-LWPD-E2-GATE-INTERVENTION-V1-VAL4

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-CDDFUSE-LWPD-E2-GATE-INTERVENTION-V1-VAL4-unchanged | LWPD-E2 未干预 | diagnostic_fixed_subset | val | 4 | PSNR=13.4145, Qabf=0.8058, Nabf=0.0205, SSIM=0.5291, FMI=0.5867, optical_strong_edge_quality=0.4393, sar_strong_edge_quality=0.7661 |
| QXS-CDDFUSE-LWPD-E2-GATE-INTERVENTION-V1-VAL4-optical | 仅放宽光学高频门控 | diagnostic_fixed_subset | val | 4 | Delta_PSNR=-0.0008, Delta_Qabf=0.0001, Delta_Nabf=0.0004, Delta_SSIM=0.0000, Delta_FMI=0.0001, Delta_optical_strong_edge_quality=0.0007, Delta_sar_strong_edge_quality=-0.0008 |
| QXS-CDDFUSE-LWPD-E2-GATE-INTERVENTION-V1-VAL4-sar | 仅放宽 SAR 高频门控 | diagnostic_fixed_subset | val | 4 | Delta_PSNR=-0.0015, Delta_Qabf=-0.0000, Delta_Nabf=0.0002, Delta_SSIM=-0.0001, Delta_FMI=0.0005, Delta_optical_strong_edge_quality=-0.0001, Delta_sar_strong_edge_quality=0.0001 |

来源：

- `QXS-CDDFUSE-LWPD-E2-GATE-INTERVENTION-V1-VAL4-unchanged`：`test_result/cddfuse_lwpd_feature_diagnosis_v1/gate_val4_20261210/diagnosis.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。
- `QXS-CDDFUSE-LWPD-E2-GATE-INTERVENTION-V1-VAL4-optical`：`test_result/cddfuse_lwpd_feature_diagnosis_v1/gate_val4_20261210/diagnosis.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。
- `QXS-CDDFUSE-LWPD-E2-GATE-INTERVENTION-V1-VAL4-sar`：`test_result/cddfuse_lwpd_feature_diagnosis_v1/gate_val4_20261210/diagnosis.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。

## QXS-CDDFUSE-LWPD-FEATURE-DIAGNOSIS-V1-VAL64

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-CDDFUSE-LWPD-FEATURE-DIAGNOSIS-V1-VAL64-control | 原始 CDDFuse | diagnostic_fixed_subset | val@0 | 64 | Optical_SAR_input_RMS_ratio=1.3467, Base_Pearson=0.1707, Detail_Pearson=0.6141, DetailFuse_RMS_gain=0.6715, DetailFuse_spatial_Pearson=0.9038 |
| QXS-CDDFUSE-LWPD-FEATURE-DIAGNOSIS-V1-VAL64-lwpd | CDDFuse + LWPD-E2 | diagnostic_fixed_subset | val@0 | 64 | Optical_SAR_input_RMS_ratio=1.1143, Base_Pearson=0.2046, Detail_Pearson=0.0029, DetailFuse_RMS_gain=1.1159, DetailFuse_spatial_Pearson=0.9059, optical_HF_retention=0.5516, sar_HF_retention=0.8639 |

来源：

- `QXS-CDDFUSE-LWPD-FEATURE-DIAGNOSIS-V1-VAL64-control`：`test_result/cddfuse_lwpd_feature_diagnosis_v1/val64_20261210/diagnosis.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/control/epoch_016.pth`。
- `QXS-CDDFUSE-LWPD-FEATURE-DIAGNOSIS-V1-VAL64-lwpd`：`test_result/cddfuse_lwpd_feature_diagnosis_v1/val64_20261210/diagnosis.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。

## QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-ANCHOR-ARCHIVES-TEST1000-V1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-ANCHOR-ARCHIVES-TEST1000-V1-control | 原版 CDDFuse（从头训练） | archived_test_comparison | test@0 | 1000 | 0.6597 | 0.7855 | 0.0327 | 0.5286 | 0.5936 | 0.3571 |
| QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-ANCHOR-ARCHIVES-TEST1000-V1-lwpd | CDDFuse＋仅替换 LWPD-E2 分解（8,000 对整图 AMP） | archived_test_comparison | test@0 | 1000 | 0.6709 | 0.8095 | 0.0370 | 0.5251 | 0.5872 | 0.3934 |
| QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-ANCHOR-ARCHIVES-TEST1000-V1-optical_base | LWPD-E2 光学 Base 锚定版 | archived_test_comparison | test@0 | 1000 | 0.6783 | 0.8130 | 0.0196 | 0.5267 | 0.5878 | 0.3909 |

来源：

- `QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-ANCHOR-ARCHIVES-TEST1000-V1-control`：`test_result/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/test1000_three_arm_comparison_v1/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/control/epoch_016.pth`。
- `QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-ANCHOR-ARCHIVES-TEST1000-V1-lwpd`：`test_result/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/test1000_three_arm_comparison_v1/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-ANCHOR-ARCHIVES-TEST1000-V1-optical_base`：`test_result/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/test1000_three_arm_comparison_v1/registry_metrics.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-PAPER-V1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-PAPER-V1-b0 | 原版 CDDFuse B0（IVF 初始化，8,000 对） | archived_test_comparison | test@0 | 1000 | 0.6946 | 0.7138 | 0.1145 | 0.5312 | 0.5737 | 0.3948 |
| QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-PAPER-V1-lwpd | CDDFuse＋仅替换 LWPD-E2 分解（8,000 对整图 AMP） | archived_test_comparison | test@0 | 1000 | 0.6709 | 0.7243 | 0.1211 | 0.5251 | 0.5708 | 0.3934 |
| QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-PAPER-V1-optical_base | LWPD-E2 光学 Base 锚定版（8,000 对） | archived_test_comparison | test@0 | 1000 | 0.6783 | 0.7276 | 0.0623 | 0.5267 | 0.5713 | 0.3909 |
| QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-PAPER-V1-control | 原版 CDDFuse（从头训练，1,024 对） | archived_test_comparison | test@0 | 1000 | 0.6597 | 0.6971 | 0.1157 | 0.5286 | 0.5750 | 0.3571 |

来源：

- `QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-PAPER-V1-b0`：`test_result/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/test1000_four_arm_paper_v1/registry_metrics.json`；checkpoint `models/qxslab_saropt_from_ivf/CDDFuse_OS_20260924_012025/best.pth`。
- `QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-PAPER-V1-lwpd`：`test_result/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/test1000_four_arm_paper_v1/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-PAPER-V1-optical_base`：`test_result/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/test1000_four_arm_paper_v1/registry_metrics.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-PAPER-V1-control`：`test_result/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/test1000_four_arm_paper_v1/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/control/epoch_016.pth`。

## QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-V1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-V1-b0 | 原版 CDDFuse B0（IVF 初始化，8,000 对） | archived_test_comparison | test@0 | 1000 | 0.6946 | 0.7999 | 0.0348 | 0.5312 | 0.5902 | 0.3948 |
| QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-V1-lwpd | CDDFuse＋仅替换 LWPD-E2 分解（8,000 对整图 AMP） | archived_test_comparison | test@0 | 1000 | 0.6709 | 0.8095 | 0.0370 | 0.5251 | 0.5872 | 0.3934 |
| QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-V1-optical_base | LWPD-E2 光学 Base 锚定版（8,000 对） | archived_test_comparison | test@0 | 1000 | 0.6783 | 0.8130 | 0.0196 | 0.5267 | 0.5878 | 0.3909 |
| QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-V1-control | 原版 CDDFuse（从头训练，1,024 对） | archived_test_comparison | test@0 | 1000 | 0.6597 | 0.7855 | 0.0327 | 0.5286 | 0.5936 | 0.3571 |

来源：

- `QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-V1-b0`：`test_result/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/test1000_four_arm_comparison_v1/registry_metrics.json`；checkpoint `models/qxslab_saropt_from_ivf/CDDFuse_OS_20260924_012025/best.pth`。
- `QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-V1-lwpd`：`test_result/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/test1000_four_arm_comparison_v1/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-V1-optical_base`：`test_result/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/test1000_four_arm_comparison_v1/registry_metrics.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-CDDFUSE-LWPD-FULLIMAGE-AMP-B0-ANCHOR-ARCHIVES-TEST1000-V1-control`：`test_result/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/test1000_four_arm_comparison_v1/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/control/epoch_016.pth`。

## QXS-CDDFUSE-LWPD-REPLACEMENT-TRAIN8000-FULLIMAGE-AMP-V1-TEST1000

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-CDDFUSE-LWPD-REPLACEMENT-TRAIN8000-FULLIMAGE-AMP-V1-TEST1000 | CDDFuse with LWPD-E2 decomposition only (train8000 full images), AMP FP16 | reference_candidate_test | test@0 | 1000 | 0.6709 | 0.8095 | 0.0370 | 0.5251 | 0.5869 | 0.3934 |

来源：

- `QXS-CDDFUSE-LWPD-REPLACEMENT-TRAIN8000-FULLIMAGE-AMP-V1-TEST1000`：`test_result/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/test1000/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。

## QXS-CDDFUSE-LWPD-REPLACEMENT-TRAIN8000-FULLIMAGE-AMP-V1-TRAIN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-CDDFUSE-LWPD-REPLACEMENT-TRAIN8000-FULLIMAGE-AMP-V1-TRAIN | CDDFuse with LWPD-E2 decomposition only (train8000 full images), AMP FP16 | training_complete | train@0 | 8000 |  |

来源：

- `QXS-CDDFUSE-LWPD-REPLACEMENT-TRAIN8000-FULLIMAGE-AMP-V1-TRAIN`：`models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/history.csv`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。

## QXS-CDDFUSE-LWPD-REPLACEMENT-V1-TEST1000

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-CDDFUSE-LWPD-REPLACEMENT-V1-TEST1000-control | Original CDDFuse (scratch) | reference_candidate_test | test@0 | 1000 | 0.6597 | 0.7855 | 0.0327 | 0.5286 | 0.5931 | 0.3571 |
| QXS-CDDFUSE-LWPD-REPLACEMENT-V1-TEST1000-lwpd | CDDFuse with LWPD-E2 decomposition only | reference_candidate_test | test@0 | 1000 | 0.6471 | 0.7898 | 0.0252 | 0.5355 | 0.5966 | 0.3513 |

来源：

- `QXS-CDDFUSE-LWPD-REPLACEMENT-V1-TEST1000-control`：`test_result/cddfuse_lwpd_replacement_v1/test1000/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/control/epoch_016.pth`。
- `QXS-CDDFUSE-LWPD-REPLACEMENT-V1-TEST1000-lwpd`：`test_result/cddfuse_lwpd_replacement_v1/test1000/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。

## QXS-CDDFUSE-LWPD-REPLACEMENT-V1-TRAIN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-CDDFUSE-LWPD-REPLACEMENT-V1-TRAIN-control | Original CDDFuse (scratch) | training_complete | train@0 | 1024 |  |
| QXS-CDDFUSE-LWPD-REPLACEMENT-V1-TRAIN-lwpd | CDDFuse with LWPD-E2 decomposition only | training_complete | train@0 | 1024 |  |

来源：

- `QXS-CDDFUSE-LWPD-REPLACEMENT-V1-TRAIN-control`：`models/cddfuse_lwpd_replacement_v1/control/history.csv`；checkpoint `models/cddfuse_lwpd_replacement_v1/control/epoch_016.pth`。
- `QXS-CDDFUSE-LWPD-REPLACEMENT-V1-TRAIN-lwpd`：`models/cddfuse_lwpd_replacement_v1/lwpd/history.csv`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。

## QXS-CDDFUSE-LWPD-REPLACEMENT-V1-VAL64

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-CDDFUSE-LWPD-REPLACEMENT-V1-VAL64-control | Original CDDFuse (scratch) | validation_complete | val@0 | 64 | EN=7.3279, MI=3.8420, FMI=0.6826, PSNR=13.9571, Qabf=0.7915, Nabf=0.0323, AG=18.9102, SF=44.5627, SD=50.4691, CC=0.5620, SCD=1.2293, SSIM=0.5299, MS_SSIM=0.5847, VIF=0.3612 |
| QXS-CDDFUSE-LWPD-REPLACEMENT-V1-VAL64-lwpd | CDDFuse with LWPD-E2 decomposition only | validation_complete | val@0 | 64 | EN=7.3310, MI=3.7969, FMI=0.6778, PSNR=14.2147, Qabf=0.7953, Nabf=0.0247, AG=18.6215, SF=43.9741, SD=50.9956, CC=0.5662, SCD=1.3448, SSIM=0.5366, MS_SSIM=0.5878, VIF=0.3555 |

来源：

- `QXS-CDDFUSE-LWPD-REPLACEMENT-V1-VAL64-control`：`test_result/cddfuse_lwpd_replacement_v1/val64/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/control/epoch_016.pth`。
- `QXS-CDDFUSE-LWPD-REPLACEMENT-V1-VAL64-lwpd`：`test_result/cddfuse_lwpd_replacement_v1/val64/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。

## QXS-CFDR-STUDY-FROZEN-SEED42-TEST1000-EPOCH04-JOINT-REF-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-CFDR-STUDY-FROZEN-SEED42-TEST1000-EPOCH04-JOINT-REF-FMI-CF0 | 光学 Base 锚定 E2 | formal_test | test@0 | 1000 | 0.6783 | 0.8130 | 0.0196 | 0.5267 | 0.5866 | 0.3909 |
| QXS-CFDR-STUDY-FROZEN-SEED42-TEST1000-EPOCH04-JOINT-REF-FMI-CF1 | 冻结 CF0 + CF1 原位加权 | formal_test | test@0 | 1000 | 0.7193 | 0.8127 | 0.0156 | 0.5249 | 0.5861 | 0.4063 |
| QXS-CFDR-STUDY-FROZEN-SEED42-TEST1000-EPOCH04-JOINT-REF-FMI-CF2 | 冻结 CF0 + CF2 动态邻域 | formal_test | test@0 | 1000 | 0.7193 | 0.8127 | 0.0156 | 0.5248 | 0.5861 | 0.4063 |
| QXS-CFDR-STUDY-FROZEN-SEED42-TEST1000-EPOCH04-JOINT-REF-FMI-H2 | 冻结 CF0 + H-CFDR | formal_test | test@0 | 1000 | 0.7194 | 0.8127 | 0.0156 | 0.5250 | 0.5862 | 0.4064 |

来源：

- `QXS-CFDR-STUDY-FROZEN-SEED42-TEST1000-EPOCH04-JOINT-REF-FMI-CF0`：`test_result/e2_hcfdr_v1_frozen/test1000/epoch_004_joint_v1/registry_metrics.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-CFDR-STUDY-FROZEN-SEED42-TEST1000-EPOCH04-JOINT-REF-FMI-CF1`：`test_result/e2_hcfdr_v1_frozen/test1000/epoch_004_joint_v1/registry_metrics.json`；checkpoint `models/e2_cfdr_v21_frozen/seed42/to_epoch_004/CF1/epoch_004.pth`。
- `QXS-CFDR-STUDY-FROZEN-SEED42-TEST1000-EPOCH04-JOINT-REF-FMI-CF2`：`test_result/e2_hcfdr_v1_frozen/test1000/epoch_004_joint_v1/registry_metrics.json`；checkpoint `models/e2_cfdr_v21_frozen/seed42/to_epoch_004/CF2/epoch_004.pth`。
- `QXS-CFDR-STUDY-FROZEN-SEED42-TEST1000-EPOCH04-JOINT-REF-FMI-H2`：`test_result/e2_hcfdr_v1_frozen/test1000/epoch_004_joint_v1/registry_metrics.json`；checkpoint `models/e2_hcfdr_v1_frozen/seed42/to_epoch_004/H2/epoch_004.pth`。

## QXS-CFDR-V21-FROZEN-CF1-SEED42-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-CFDR-V21-FROZEN-CF1-SEED42-TRAIN8000 | 冻结 CF0 + CF1 | training_complete | train@0 | 8000 | train_loss=0.7638 |

来源：

- `QXS-CFDR-V21-FROZEN-CF1-SEED42-TRAIN8000`：`models/e2_cfdr_v21_frozen/seed42/CF1/history.csv`；checkpoint `models/e2_cfdr_v21_frozen/seed42/CF1/epoch_002.pth`。

## QXS-CFDR-V21-FROZEN-CF1-SEED42-TRAIN8000-EPOCH04

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-CFDR-V21-FROZEN-CF1-SEED42-TRAIN8000-EPOCH04 | 冻结 CF0 + CF1 | training_complete | train@0 | 8000 | train_loss=0.7553 |

来源：

- `QXS-CFDR-V21-FROZEN-CF1-SEED42-TRAIN8000-EPOCH04`：`models/e2_cfdr_v21_frozen/seed42/to_epoch_004/CF1/history.csv`；checkpoint `models/e2_cfdr_v21_frozen/seed42/to_epoch_004/CF1/epoch_004.pth`。

## QXS-CFDR-V21-FROZEN-CF2-SEED42-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-CFDR-V21-FROZEN-CF2-SEED42-TRAIN8000 | 冻结 CF0 + CF2 | training_complete | train@0 | 8000 | train_loss=0.7648 |

来源：

- `QXS-CFDR-V21-FROZEN-CF2-SEED42-TRAIN8000`：`models/e2_cfdr_v21_frozen/seed42/CF2/history.csv`；checkpoint `models/e2_cfdr_v21_frozen/seed42/CF2/epoch_002.pth`。

## QXS-CFDR-V21-FROZEN-CF2-SEED42-TRAIN8000-EPOCH04

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-CFDR-V21-FROZEN-CF2-SEED42-TRAIN8000-EPOCH04 | 冻结 CF0 + CF2 | training_complete | train@0 | 8000 | train_loss=0.7554 |

来源：

- `QXS-CFDR-V21-FROZEN-CF2-SEED42-TRAIN8000-EPOCH04`：`models/e2_cfdr_v21_frozen/seed42/to_epoch_004/CF2/history.csv`；checkpoint `models/e2_cfdr_v21_frozen/seed42/to_epoch_004/CF2/epoch_004.pth`。

## QXS-CFDR-V21-FROZEN-SEED42-VAL1000-EPOCH02-REF-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-CFDR-V21-FROZEN-SEED42-VAL1000-EPOCH02-REF-FMI-CF0 | 光学 Base 锚定 E2 | development_validation | val@0 | 1000 | 0.6888 | 0.8158 | 0.0189 | 0.5280 | 0.5858 | 0.3933 |
| QXS-CFDR-V21-FROZEN-SEED42-VAL1000-EPOCH02-REF-FMI-CF1 | 冻结 CF0 + CFDR Scalar | development_validation | val@0 | 1000 | 0.7306 | 0.8151 | 0.0145 | 0.5269 | 0.5854 | 0.4091 |
| QXS-CFDR-V21-FROZEN-SEED42-VAL1000-EPOCH02-REF-FMI-CF2 | 冻结 CF0 + CFDR V2.1 动态滤波 | development_validation | val@0 | 1000 | 0.7305 | 0.8151 | 0.0144 | 0.5269 | 0.5854 | 0.4092 |

来源：

- `QXS-CFDR-V21-FROZEN-SEED42-VAL1000-EPOCH02-REF-FMI-CF0`：`test_result/e2_cfdr_v21_frozen/val1000/epoch_002/registry_metrics.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-CFDR-V21-FROZEN-SEED42-VAL1000-EPOCH02-REF-FMI-CF1`：`test_result/e2_cfdr_v21_frozen/val1000/epoch_002/registry_metrics.json`；checkpoint `models/e2_cfdr_v21_frozen/seed42/CF1/epoch_002.pth`。
- `QXS-CFDR-V21-FROZEN-SEED42-VAL1000-EPOCH02-REF-FMI-CF2`：`test_result/e2_cfdr_v21_frozen/val1000/epoch_002/registry_metrics.json`；checkpoint `models/e2_cfdr_v21_frozen/seed42/CF2/epoch_002.pth`。

## QXS-DETAIL-DIRECTIONS-82b43edf064a

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-DETAIL-DIRECTIONS-82b43edf064a | Frozen Detail directions diagnosis | diagnostic_fixed_subset | val@0 | 4 | optical_full_reduce_channel_gain=0.6408, optical_fine_reduce_channel_gain=0.6525, sar_full_reduce_channel_gain=0.7438, sar_fine_reduce_channel_gain=0.7747, optical_full_output_gain=2.3032, optical_fine_output_gain=1.8276, sar_full_output_gain=5.1279, sar_fine_output_gain=5.1560, optical_full_output_fine_gain=1.6192, optical_fine_output_fine_gain=1.7140, sar_full_output_fine_gain=4.8015, sar_fine_output_fine_gain=4.9564 |

来源：

- `QXS-DETAIL-DIRECTIONS-82b43edf064a`：`test_result/e2_detail_direction_v1/fixed4_20261116/diagnosis.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-DETAIL-DIRECTIONS-e1a364ade02c

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-DETAIL-DIRECTIONS-e1a364ade02c | Frozen Detail directions diagnosis | diagnostic_fixed_subset | val@0 | 1 | optical_full_reduce_channel_gain=0.6423, optical_fine_reduce_channel_gain=0.6555, sar_full_reduce_channel_gain=0.7445, sar_fine_reduce_channel_gain=0.7750, optical_full_output_gain=2.0302, optical_fine_output_gain=1.7725, sar_full_output_gain=5.2905, sar_fine_output_gain=5.3185, optical_full_output_fine_gain=1.5313, optical_fine_output_fine_gain=1.6409, sar_full_output_fine_gain=4.9730, sar_fine_output_fine_gain=5.1146 |

来源：

- `QXS-DETAIL-DIRECTIONS-e1a364ade02c`：`test_result/e2_detail_direction_v1/scene4_20261116/diagnosis.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-DETAIL-ROUTES-03508ba6dfd8

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-DETAIL-ROUTES-03508ba6dfd8 | Frozen Detail routes diagnosis | diagnostic_fixed_subset | val@0 | 4 | regional_Qabf=0.7590, fixed_pair_Qabf=0.7589, rolled_Qabf=0.7588, regional_Nabf=0.0416, fixed_pair_Nabf=0.0415, rolled_Nabf=0.0412, regional_VIF=0.2928, fixed_pair_VIF=0.2939, rolled_VIF=0.2925 |

来源：

- `QXS-DETAIL-ROUTES-03508ba6dfd8`：`test_result/s2_route_intervention_v1/fixed4/diagnosis.json`；checkpoint `models/s2_expert_pilot_v2/top2_seed42/final.pth`。

## QXS-DETAIL-ROUTES-c6499c49f85a

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-DETAIL-ROUTES-c6499c49f85a | Frozen Detail routes diagnosis | diagnostic_fixed_subset | val@0 | 1 | regional_Qabf=0.7969, fixed_pair_Qabf=0.7970, rolled_Qabf=0.7969, regional_Nabf=0.0360, fixed_pair_Nabf=0.0363, rolled_Nabf=0.0357, regional_VIF=0.3029, fixed_pair_VIF=0.3079, rolled_VIF=0.3026 |

来源：

- `QXS-DETAIL-ROUTES-c6499c49f85a`：`test_result/s2_route_intervention_v1/scene17157_20261113/diagnosis.json`；checkpoint `models/s2_expert_pilot_v2/top2_seed42/final.pth`。

## QXS-DETAIL-TRANSFER-44240793b8a8

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-DETAIL-TRANSFER-44240793b8a8 | Frozen Detail transfer diagnosis | diagnostic_fixed_subset | val@0 | 4 | optical_fine_detail_same_band_gain=0.2452, optical_middle_detail_same_band_gain=0.2209, sar_fine_detail_same_band_gain=0.1404, sar_middle_detail_same_band_gain=0.1556, decoder_fine_detail_same_band_gain=1.0000, decoder_middle_detail_same_band_gain=1.0000, decoder_dc_detail_same_band_gain=1.0000, optical_fine_output_same_band_gain=0.5399, optical_middle_output_same_band_gain=0.2558, sar_fine_output_same_band_gain=0.8446, sar_middle_output_same_band_gain=0.8917, decoder_fine_output_same_band_gain=4.1408, decoder_middle_output_same_band_gain=1.9225, decoder_dc_output_same_band_gain=0.9505 |

来源：

- `QXS-DETAIL-TRANSFER-44240793b8a8`：`test_result/e2_detail_transfer_v1/fixed4/diagnosis.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-DETAIL-TRANSFER-cba6da26b2cb

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-DETAIL-TRANSFER-cba6da26b2cb | Frozen Detail transfer diagnosis | diagnostic_fixed_subset | val@0 | 1 | optical_fine_detail_same_band_gain=0.2094, optical_middle_detail_same_band_gain=0.2124, sar_fine_detail_same_band_gain=0.1499, sar_middle_detail_same_band_gain=0.1601, decoder_fine_detail_same_band_gain=1.0000, decoder_middle_detail_same_band_gain=1.0000, decoder_dc_detail_same_band_gain=1.0000, optical_fine_output_same_band_gain=0.4097, optical_middle_output_same_band_gain=0.1860, sar_fine_output_same_band_gain=0.9186, sar_middle_output_same_band_gain=0.9651, decoder_fine_output_same_band_gain=4.9101, decoder_middle_output_same_band_gain=2.2013, decoder_dc_output_same_band_gain=1.5795 |

来源：

- `QXS-DETAIL-TRANSFER-cba6da26b2cb`：`test_result/e2_detail_transfer_v1/scene4_20261113/diagnosis.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-E2-ASPR-PILOT-V1-FIXED-VAL64-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-ASPR-PILOT-V1-FIXED-VAL64-REFERENCE-FMI-e2 | E2 | diagnostic_fixed_subset | val@0 | 64 | 0.6306 | 0.7890 | 0.0319 | 0.5293 | 0.5876 | 0.3353 |
| QXS-E2-ASPR-PILOT-V1-FIXED-VAL64-REFERENCE-FMI-lowpass | E2 + optical lowpass | diagnostic_fixed_subset | val@0 | 64 | 0.5021 | 0.7406 | 0.0151 | 0.5316 | 0.6119 | 0.2442 |
| QXS-E2-ASPR-PILOT-V1-FIXED-VAL64-REFERENCE-FMI-optical | E2 + optical constraints | diagnostic_fixed_subset | val@0 | 64 | 0.4448 | 0.7215 | 0.0082 | 0.5375 | 0.6144 | 0.2541 |
| QXS-E2-ASPR-PILOT-V1-FIXED-VAL64-REFERENCE-FMI-shifted | E2 + shifted SAR protection | diagnostic_fixed_subset | val@0 | 64 | 0.4500 | 0.7251 | 0.0082 | 0.5378 | 0.6143 | 0.2554 |
| QXS-E2-ASPR-PILOT-V1-FIXED-VAL64-REFERENCE-FMI-fixed | E2 + fixed ASPR | diagnostic_fixed_subset | val@0 | 64 | 0.4500 | 0.7254 | 0.0082 | 0.5378 | 0.6144 | 0.2556 |

来源：

- `QXS-E2-ASPR-PILOT-V1-FIXED-VAL64-REFERENCE-FMI-e2`：`test_result/e2_aspr_fixed_pilot_v1/val64/fixed-val/e2/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-ASPR-PILOT-V1-FIXED-VAL64-REFERENCE-FMI-lowpass`：`test_result/e2_aspr_fixed_pilot_v1/val64/fixed-val/lowpass/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-ASPR-PILOT-V1-FIXED-VAL64-REFERENCE-FMI-optical`：`test_result/e2_aspr_fixed_pilot_v1/val64/fixed-val/optical/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-ASPR-PILOT-V1-FIXED-VAL64-REFERENCE-FMI-shifted`：`test_result/e2_aspr_fixed_pilot_v1/val64/fixed-val/shifted/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-ASPR-PILOT-V1-FIXED-VAL64-REFERENCE-FMI-fixed`：`test_result/e2_aspr_fixed_pilot_v1/val64/fixed-val/fixed/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-BLIND-LINES-3FFC8210157B

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-BLIND-LINES-3FFC8210157B | Source-only line selection and equal-budget archived image edits | diagnostic_fixed_subset | val@0 | 7 | scenes=7.0000, matched_scenes=7.0000, confirmed_sar_points=0.0000 |

来源：

- `QXS-E2-BLIND-LINES-3FFC8210157B`：`test_result/e2_blind_lines_v1/remaining7_hough/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-BLIND-LINES-554D6607E127

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-BLIND-LINES-554D6607E127 | Source-only line selection and equal-budget archived image edits | diagnostic_fixed_subset | val@0 | 1 | scenes=1.0000, matched_scenes=1.0000, confirmed_sar_points=0.0000 |

来源：

- `QXS-E2-BLIND-LINES-554D6607E127`：`test_result/e2_blind_lines_v1/smoke_546_hough/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-C-DIAG-4-741730601732

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-C-DIAG-4-741730601732 | E2 光学 Base 固定权重的区域通道关系干预 | diagnostic_single_scene | val@0 | 1 | affine_global_base_rms=0.0040, affine_local_base_rms=0.0000, affine_centered_local_base_rms=0.0000, affine_balanced_local_base_rms=0.0000, shuffle_global_base_rms=0.0001, shuffle_local_base_rms=0.0000, shuffle_centered_local_base_rms=0.0000, shuffle_balanced_local_base_rms=0.0003 |

来源：

- `QXS-E2-C-DIAG-4-741730601732`：`test_result/c_base_relation_diagnosis_v1/scene4_20261113/summary.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-E2-CFAO-OPERATOR-V1-SCENE1276

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-CFAO-OPERATOR-V1-SCENE1276 | Fourier convolution vs explicit spatial channel mixing | diagnostic_single_scene | val@0 | 1 | circular_spatial_relative_error=0.0000, circular_imaginary_relative_rms=0.0000, zero_padding_relative_difference=0.0274, zero_padding_imaginary_relative_rms=0.0286, shift1_relative_equivariance_error=0.0202, shift8_relative_equivariance_error=0.1617 |

来源：

- `QXS-E2-CFAO-OPERATOR-V1-SCENE1276`：`test_result/cfao_sampling_origin_v1/scene1276_20261117/fourier.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-CONTOUR-EVIDENCE-V1-DEVELOPMENT-VAL8

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-CONTOUR-EVIDENCE-V1-DEVELOPMENT-VAL8 | Archived STG probes, fixed val8 development | diagnostic_fixed_subset | val@0 | 8 | missing_probes=3.0000, hard_negatives=16.0000, optical_hits_at_1_false_link=3.0000, best_single_hits_at_1_false_link=2.0000, linked_hits_at_1_false_link=3.0000, linked_only_missing=0.0000, linked_only_negatives=1.0000 |

来源：

- `QXS-E2-CONTOUR-EVIDENCE-V1-DEVELOPMENT-VAL8`：`test_result/e2_contour_evidence_v1/development/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-CONTOUR-EVIDENCE-V1-HOLDOUT-VAL8

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-CONTOUR-EVIDENCE-V1-HOLDOUT-VAL8 | Disjoint QXS patch IDs, fixed val8 holdout | diagnostic_fixed_subset | val@0 | 8 | missing_probes=4.0000, hard_negatives=16.0000, optical_hits_at_1_false_link=3.0000, best_single_hits_at_1_false_link=3.0000, linked_hits_at_1_false_link=2.0000, linked_only_missing=0.0000, linked_only_negatives=3.0000 |

来源：

- `QXS-E2-CONTOUR-EVIDENCE-V1-HOLDOUT-VAL8`：`test_result/e2_contour_evidence_v1/holdout/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-CROSS-SCALE-E2-CROSS-SCALE-V1-RELATION-VAL64-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-CROSS-SCALE-E2-CROSS-SCALE-V1-RELATION-VAL64-REFERENCE-FMI-e2 | 已归档光学Base E2 | development_validation | val@0 | 64 | 0.6306 | 0.7890 | 0.0319 | 0.5293 | 0.5870 | 0.3353 |
| QXS-E2-CROSS-SCALE-E2-CROSS-SCALE-V1-RELATION-VAL64-REFERENCE-FMI-aligned | 光学Base E2，源内跨尺度条件（relation），condition=aligned | development_validation | val@0 | 64 | 0.6364 | 0.7887 | 0.0288 | 0.5284 | 0.5877 | 0.3352 |
| QXS-E2-CROSS-SCALE-E2-CROSS-SCALE-V1-RELATION-VAL64-REFERENCE-FMI-shifted | 光学Base E2，源内跨尺度条件（relation），condition=shifted | development_validation | val@0 | 64 | 0.6364 | 0.7887 | 0.0288 | 0.5284 | 0.5877 | 0.3352 |
| QXS-E2-CROSS-SCALE-E2-CROSS-SCALE-V1-RELATION-VAL64-REFERENCE-FMI-disabled | 光学Base E2，源内跨尺度条件（relation），condition=disabled | development_validation | val@0 | 64 | 0.6346 | 0.7889 | 0.0267 | 0.5288 | 0.5877 | 0.3359 |

来源：

- `QXS-E2-CROSS-SCALE-E2-CROSS-SCALE-V1-RELATION-VAL64-REFERENCE-FMI-e2`：`test_result/e2_cross_scale_pilot_v1_relation/val64/seed42/e2/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-CROSS-SCALE-E2-CROSS-SCALE-V1-RELATION-VAL64-REFERENCE-FMI-aligned`：`test_result/e2_cross_scale_pilot_v1_relation/val64/seed42/aligned/metrics.csv`；checkpoint `models/e2_cross_scale_pilot_v1_relation/seed42/epoch_016.pth`。
- `QXS-E2-CROSS-SCALE-E2-CROSS-SCALE-V1-RELATION-VAL64-REFERENCE-FMI-shifted`：`test_result/e2_cross_scale_pilot_v1_relation/val64/seed42/shifted/metrics.csv`；checkpoint `models/e2_cross_scale_pilot_v1_relation/seed42/epoch_016.pth`。
- `QXS-E2-CROSS-SCALE-E2-CROSS-SCALE-V1-RELATION-VAL64-REFERENCE-FMI-disabled`：`test_result/e2_cross_scale_pilot_v1_relation/val64/seed42/disabled/metrics.csv`；checkpoint `models/e2_cross_scale_pilot_v1_relation/seed42/epoch_016.pth`。

## QXS-E2-CROSS-SCALE-V1-RELATION-TRAIN1024

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-CROSS-SCALE-V1-RELATION-SEED42-TRAIN1024 | 光学Base E2，源内跨尺度条件（relation） | training_complete | train@0 | 1024 | train_loss=1.0782, val_loss=1.0427 |

来源：

- `E2-CROSS-SCALE-V1-RELATION-SEED42-TRAIN1024`：`models/e2_cross_scale_pilot_v1_relation/seed42/history.csv`；checkpoint `models/e2_cross_scale_pilot_v1_relation/seed42/epoch_016.pth`。

## QXS-E2-DCAF-V1-SCENE5730-CORRECTED-SAR-REF-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-DCAF-V1-SCENE5730-CORRECTED-SAR-REF-FMI-ZERO | Frozen E2, zero offset | diagnostic_single_scene | val@0 | 1 | 0.1924 | 0.1186 | 0.1634 | 0.0604 | 0.1830 | 0.0178 |
| QXS-E2-DCAF-V1-SCENE5730-CORRECTED-SAR-REF-FMI-CORRECT-PRE-HAAR | Known SAR translation before E2 | diagnostic_single_scene | val@0 | 1 | 1.0398 | 0.8738 | 0.0314 | 0.5178 | 0.5541 | 0.3974 |
| QXS-E2-DCAF-V1-SCENE5730-CORRECTED-SAR-REF-FMI-REVERSE-PRE-HAAR | Opposite SAR translation before E2 | diagnostic_single_scene | val@0 | 1 | 0.1452 | 0.1218 | 0.1618 | 0.0565 | 0.1624 | 0.0163 |
| QXS-E2-DCAF-V1-SCENE5730-CORRECTED-SAR-REF-FMI-CORRECT-POST-GATE | Known translation of SAR Detail after direction gating | diagnostic_single_scene | val@0 | 1 | 0.2744 | 0.1940 | 0.0981 | 0.2689 | 0.2796 | 0.0340 |
| QXS-E2-DCAF-V1-SCENE5730-CORRECTED-SAR-REF-FMI-SHIFT-EXISTING-OUTPUT | Translation of the archived-path E2 output | diagnostic_single_scene | val@0 | 1 | 0.8944 | 0.8741 | 0.0316 | 0.5160 | 0.5517 | 0.3992 |

来源：

- `QXS-E2-DCAF-V1-SCENE5730-CORRECTED-SAR-REF-FMI-ZERO`：`test_result/dcaf_geometry_v1/scene5730_paired_20261117/per_image.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-DCAF-V1-SCENE5730-CORRECTED-SAR-REF-FMI-CORRECT-PRE-HAAR`：`test_result/dcaf_geometry_v1/scene5730_paired_20261117/per_image.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-DCAF-V1-SCENE5730-CORRECTED-SAR-REF-FMI-REVERSE-PRE-HAAR`：`test_result/dcaf_geometry_v1/scene5730_paired_20261117/per_image.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-DCAF-V1-SCENE5730-CORRECTED-SAR-REF-FMI-CORRECT-POST-GATE`：`test_result/dcaf_geometry_v1/scene5730_paired_20261117/per_image.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-DCAF-V1-SCENE5730-CORRECTED-SAR-REF-FMI-SHIFT-EXISTING-OUTPUT`：`test_result/dcaf_geometry_v1/scene5730_paired_20261117/per_image.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-DCAF-V1-SCENE5730-RAW-SAR-REF-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-DCAF-V1-SCENE5730-RAW-SAR-REF-FMI-ZERO | Frozen E2, zero offset | diagnostic_single_scene | val@0 | 1 | 0.9019 | 0.8753 | 0.0324 | 0.5264 | 0.5665 | 0.4005 |
| QXS-E2-DCAF-V1-SCENE5730-RAW-SAR-REF-FMI-CORRECT-PRE-HAAR | Known SAR translation before E2 | diagnostic_single_scene | val@0 | 1 | 0.1381 | 0.1191 | 0.1628 | 0.0523 | 0.1713 | 0.0167 |
| QXS-E2-DCAF-V1-SCENE5730-RAW-SAR-REF-FMI-REVERSE-PRE-HAAR | Opposite SAR translation before E2 | diagnostic_single_scene | val@0 | 1 | 0.1552 | 0.1182 | 0.1628 | 0.0579 | 0.1857 | 0.0164 |
| QXS-E2-DCAF-V1-SCENE5730-RAW-SAR-REF-FMI-CORRECT-POST-GATE | Known translation of SAR Detail after direction gating | diagnostic_single_scene | val@0 | 1 | 0.3860 | 0.3077 | 0.0707 | 0.3518 | 0.5342 | 0.1386 |
| QXS-E2-DCAF-V1-SCENE5730-RAW-SAR-REF-FMI-SHIFT-EXISTING-OUTPUT | Translation of the archived-path E2 output | diagnostic_single_scene | val@0 | 1 | 0.1368 | 0.1188 | 0.1629 | 0.0499 | 0.1682 | 0.0164 |

来源：

- `QXS-E2-DCAF-V1-SCENE5730-RAW-SAR-REF-FMI-ZERO`：`test_result/dcaf_geometry_v1/scene5730_paired_20261117/per_image.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-DCAF-V1-SCENE5730-RAW-SAR-REF-FMI-CORRECT-PRE-HAAR`：`test_result/dcaf_geometry_v1/scene5730_paired_20261117/per_image.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-DCAF-V1-SCENE5730-RAW-SAR-REF-FMI-REVERSE-PRE-HAAR`：`test_result/dcaf_geometry_v1/scene5730_paired_20261117/per_image.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-DCAF-V1-SCENE5730-RAW-SAR-REF-FMI-CORRECT-POST-GATE`：`test_result/dcaf_geometry_v1/scene5730_paired_20261117/per_image.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-DCAF-V1-SCENE5730-RAW-SAR-REF-FMI-SHIFT-EXISTING-OUTPUT`：`test_result/dcaf_geometry_v1/scene5730_paired_20261117/per_image.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-DCAF-V1-VAL8-SOURCE-GEOMETRY

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCAF-V1-VAL8-SOURCE-GEOMETRY | Manual source-only landmarks with one held-out point | diagnostic_fixed_subset | val@0 | 8 | scenes_inspected=8.0000, exploratory_scenes=1.0000, held_out_distance_zero=12.1655, held_out_distance_corrected=3.1623, held_out_distance_reverse=21.2132 |

来源：

- `QXS-E2-DCAF-V1-VAL8-SOURCE-GEOMETRY`：`test_result/dcaf_geometry_v1/scene5730_paired_20261117/geometry_summary.json`。

## QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-e001-val200_E2-H_DCR-H

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-e001-val200_E2-H_DCR-H-LWPD-E2-E16 | LWPD-E2-E16 | validation_complete | val@0 | 200 | EN=7.3035, MI=4.7581, FMI=0.7461, PSNR=13.8608, Qabf=0.8248, Nabf=0.0183, AG=18.6348, SF=44.3307, SD=52.9780, CC=0.5511, SCD=1.2241, SSIM=0.5309, MS_SSIM=0.6721, VIF=0.4166 |
| QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-e001-val200_E2-H_DCR-H-E2-J | E2-J | validation_complete | val@0 | 200 | EN=7.1094, MI=2.1200, FMI=0.4181, PSNR=15.8468, Qabf=0.6512, Nabf=0.0142, AG=14.5885, SF=32.6208, SD=42.3137, CC=0.6535, SCD=1.5625, SSIM=0.5361, MS_SSIM=0.7041, VIF=0.1999 |
| QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-e001-val200_E2-H_DCR-H-DCR-J | DCR-J | validation_complete | val@0 | 200 | EN=7.1947, MI=2.1795, FMI=0.4668, PSNR=15.8888, Qabf=0.7106, Nabf=0.0071, AG=14.7102, SF=33.7313, SD=42.0320, CC=0.6567, SCD=1.5800, SSIM=0.5352, MS_SSIM=0.6992, VIF=0.2280 |
| QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-e001-val200_E2-H_DCR-H-E2-H | E2-H | validation_complete | val@0 | 200 | EN=7.2879, MI=3.4389, FMI=0.6551, PSNR=14.0254, Qabf=0.8008, Nabf=0.0272, AG=18.5231, SF=43.8366, SD=50.9292, CC=0.5564, SCD=1.1839, SSIM=0.5329, MS_SSIM=0.6813, VIF=0.3421 |
| QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-e001-val200_E2-H_DCR-H-DCR-H | DCR-H | validation_complete | val@0 | 200 | EN=6.9995, MI=3.2228, FMI=0.3309, PSNR=10.0444, Qabf=0.6941, Nabf=0.0206, AG=16.8143, SF=39.6350, SD=47.3952, CC=-0.2576, SCD=-0.6890, SSIM=-0.1070, MS_SSIM=0.6042, VIF=0.0519 |

来源：

- `QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-e001-val200_E2-H_DCR-H-LWPD-E2-E16`：`test_result/e2_dcr_h_attribution_v1/epoch_001/val200_E2-H_DCR-H/LWPD-E2-E16/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-e001-val200_E2-H_DCR-H-E2-J`：`test_result/e2_dcr_h_attribution_v1/epoch_001/val200_E2-H_DCR-H/E2-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/E2-J/epoch_001/checkpoint.pth`。
- `QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-e001-val200_E2-H_DCR-H-DCR-J`：`test_result/e2_dcr_h_attribution_v1/epoch_001/val200_E2-H_DCR-H/DCR-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_001/checkpoint.pth`。
- `QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-e001-val200_E2-H_DCR-H-E2-H`：`test_result/e2_dcr_h_attribution_v1/epoch_001/val200_E2-H_DCR-H/E2-H/metrics.csv`；checkpoint `models/e2_dcr_h_attribution_v1/seed42/E2-H/epoch_001/checkpoint.pth`。
- `QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-e001-val200_E2-H_DCR-H-DCR-H`：`test_result/e2_dcr_h_attribution_v1/epoch_001/val200_E2-H_DCR-H/DCR-H/metrics.csv`；checkpoint `models/e2_dcr_h_attribution_v1/seed42/DCR-H/epoch_001/checkpoint.pth`。

## QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-train-e001-DCR-H

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-train-e001-DCR-H | DCR-H | training_complete | train@0 | 8000 | total=1.7706, intensity=0.1992, gradient=0.1410, source_reconstruction=1.6153 |

来源：

- `QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-train-e001-DCR-H`：`models/e2_dcr_h_attribution_v1/seed42/DCR-H/epoch_001/run_metadata.json`；checkpoint `models/e2_dcr_h_attribution_v1/seed42/DCR-H/epoch_001/checkpoint.pth`。

## QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-train-e001-E2-H

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-train-e001-E2-H | E2-H | training_complete | train@0 | 8000 | total=1.7614, intensity=0.1084, gradient=0.1595, source_reconstruction=0.5805 |

来源：

- `QXS-E2-DCR-H-ATTRIBUTION-V1-SEED42-train-e001-E2-H`：`models/e2_dcr_h_attribution_v1/seed42/E2-H/epoch_001/run_metadata.json`；checkpoint `models/e2_dcr_h_attribution_v1/seed42/E2-H/epoch_001/checkpoint.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-BASELINES-val200

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-BASELINES-val200-LWPD-E2-E16 | LWPD-E2-E16 | validation_complete | val@0 | 200 | EN=7.3035, MI=4.7581, FMI=0.7461, PSNR=13.8608, Qabf=0.8248, Nabf=0.0183, AG=18.6348, SF=44.3307, SD=52.9780, CC=0.5511, SCD=1.2241, SSIM=0.5309, MS_SSIM=0.5800, VIF=0.4166 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-BASELINES-val200-V2-H-R4 | V2-H-R4 | validation_complete | val@0 | 200 | EN=7.3267, MI=4.6199, FMI=0.7558, PSNR=13.7887, Qabf=0.8246, Nabf=0.0197, AG=18.6158, SF=44.3117, SD=53.5521, CC=0.5566, SCD=1.5461, SSIM=0.5323, MS_SSIM=0.5829, VIF=0.4201 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-BASELINES-val200-LWPD-E2-E16`：`test_result/e2_dcr_v32_full_state_v2/baselines/val200/default/LWPD-E2-E16/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-BASELINES-val200-V2-H-R4`：`test_result/e2_dcr_v32_full_state_v2/baselines/val200/default/V2-H-R4/metrics.csv`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/V2-H-Continue/epoch_004.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-TRAIN-003-DCR-J

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-TRAIN-003-DCR-J | DCR-J | training_complete | train@0 | 8000 | L_total=0.0238, L_B=0.0147, L_D=0.0027, L_sat=0.0562, L_con=0.0163, L_range=0.0002, L_invalid=0.0000 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-TRAIN-003-DCR-J`：`models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_003/run_metadata.json`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_003/checkpoint.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-TRAIN-003-E2-J

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-TRAIN-003-E2-J | E2-J | training_complete | train@0 | 8000 | L_total=0.0236, L_B=0.0150, L_D=0.0039, L_sat=0.0570, L_con=0.0000, L_range=0.0000, L_invalid=0.0000 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-TRAIN-003-E2-J`：`models/e2_dcr_v32_full_state_v2/seed42/E2-J/epoch_003/run_metadata.json`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/E2-J/epoch_003/checkpoint.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-TRAIN-015-DCR-J

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-TRAIN-015-DCR-J | DCR-J | training_complete | train@0 | 8000 | L_total=0.0168, L_B=0.0093, L_D=0.0023, L_sat=0.0573, L_con=0.0036, L_range=0.0002, L_invalid=0.0000 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-TRAIN-015-DCR-J`：`models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_015/run_metadata.json`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_015/checkpoint.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-TRAIN-015-E2-J

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-TRAIN-015-E2-J | E2-J | training_complete | train@0 | 8000 | L_total=0.0175, L_B=0.0107, L_D=0.0023, L_sat=0.0537, L_con=0.0000, L_range=0.0000, L_invalid=0.0000 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-TRAIN-015-E2-J`：`models/e2_dcr_v32_full_state_v2/seed42/E2-J/epoch_015/run_metadata.json`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/E2-J/epoch_015/checkpoint.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-detail-p0-v1-epoch009

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-detail-p0-v1-epoch009-A_DCR | A_DCR | validation_complete | val@0 | 200 | EN=7.1900, MI=2.1873, FMI=0.4852, PSNR=15.8212, Qabf=0.7198, Nabf=0.0044, AG=14.5428, SF=34.5067, SD=42.9423, CC=0.6562, SCD=1.5932, SSIM=0.5470, MS_SSIM=0.6269, VIF=0.2281 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-detail-p0-v1-epoch009-B_DCR_Base_Signed_Max | B_DCR_Base_Signed_Max | validation_complete | val@0 | 200 | EN=7.3185, MI=2.1950, FMI=0.5904, PSNR=15.2336, Qabf=0.7745, Nabf=0.0309, AG=18.8349, SF=44.7849, SD=48.0209, CC=0.6301, SCD=1.5872, SSIM=0.5232, MS_SSIM=0.6085, VIF=0.2548 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-detail-p0-v1-epoch009-C_Variance_Base_DCR_Detail | C_Variance_Base_DCR_Detail | validation_complete | val@0 | 200 | EN=7.2303, MI=2.3776, FMI=0.4958, PSNR=15.8435, Qabf=0.7243, Nabf=0.0027, AG=14.3719, SF=34.2593, SD=44.6550, CC=0.6670, SCD=1.6965, SSIM=0.5448, MS_SSIM=0.6318, VIF=0.2396 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-detail-p0-v1-epoch009-A_DCR`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_base_detail_p0_v1/A_DCR/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-detail-p0-v1-epoch009-B_DCR_Base_Signed_Max`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_base_detail_p0_v1/B_DCR_Base_Signed_Max/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-detail-p0-v1-epoch009-C_Variance_Base_DCR_Detail`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_base_detail_p0_v1/C_Variance_Base_DCR_Detail/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-factors-v1-epoch009

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-factors-v1-epoch009-B0_DCR | B0_DCR | validation_complete | val@0 | 200 | EN=7.1900, MI=2.1873, FMI=0.4852, PSNR=15.8212, Qabf=0.7198, Nabf=0.0044, AG=14.5428, SF=34.5067, SD=42.9423, CC=0.6562, SCD=1.5932, SSIM=0.5470, MS_SSIM=0.6269, VIF=0.2281 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-factors-v1-epoch009-B1_Mean | B1_Mean | validation_complete | val@0 | 200 | EN=7.1891, MI=2.1871, FMI=0.4776, PSNR=15.8216, Qabf=0.7194, Nabf=0.0044, AG=14.5422, SF=34.5066, SD=42.9437, CC=0.6562, SCD=1.5933, SSIM=0.5462, MS_SSIM=0.6269, VIF=0.2281 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-factors-v1-epoch009-B2_Std | B2_Std | validation_complete | val@0 | 200 | EN=7.2345, MI=2.2067, FMI=0.4960, PSNR=15.7410, Qabf=0.7149, Nabf=0.0056, AG=14.6042, SF=34.5612, SD=44.5713, CC=0.6575, SCD=1.6318, SSIM=0.5440, MS_SSIM=0.6255, VIF=0.2260 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-factors-v1-epoch009-B3_Spatial | B3_Spatial | validation_complete | val@0 | 200 | EN=7.1876, MI=2.3490, FMI=0.4973, PSNR=15.9281, Qabf=0.7269, Nabf=0.0024, AG=14.3427, SF=34.2407, SD=42.9790, CC=0.6661, SCD=1.6570, SSIM=0.5485, MS_SSIM=0.6321, VIF=0.2389 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-factors-v1-epoch009-B4_Full_Std_Match | B4_Full_Std_Match | validation_complete | val@0 | 200 | EN=7.2303, MI=2.3776, FMI=0.4958, PSNR=15.8435, Qabf=0.7243, Nabf=0.0027, AG=14.3719, SF=34.2593, SD=44.6550, CC=0.6670, SCD=1.6965, SSIM=0.5448, MS_SSIM=0.6318, VIF=0.2396 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-factors-v1-epoch009-Reference_alpha050 | Reference_alpha050 | validation_complete | val@0 | 200 | EN=7.2068, MI=2.3086, FMI=0.4923, PSNR=15.8654, Qabf=0.7239, Nabf=0.0033, AG=14.4556, SF=34.3848, SD=43.6939, CC=0.6637, SCD=1.6553, SSIM=0.5473, MS_SSIM=0.6313, VIF=0.2360 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-factors-v1-epoch009-B0_DCR`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_base_factors_v1/B0_DCR/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-factors-v1-epoch009-B1_Mean`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_base_factors_v1/B1_Mean/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-factors-v1-epoch009-B2_Std`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_base_factors_v1/B2_Std/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-factors-v1-epoch009-B3_Spatial`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_base_factors_v1/B3_Spatial/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-factors-v1-epoch009-B4_Full_Std_Match`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_base_factors_v1/B4_Full_Std_Match/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200-base-factors-v1-epoch009-Reference_alpha050`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_base_factors_v1/Reference_alpha050/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch001

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch001-E2-J | E2-J | validation_complete | val@0 | 200 | EN=7.1094, MI=2.1200, FMI=0.4181, PSNR=15.8468, Qabf=0.6512, Nabf=0.0142, AG=14.5885, SF=32.6208, SD=42.3137, CC=0.6535, SCD=1.5625, SSIM=0.5361, MS_SSIM=0.6415, VIF=0.1999 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch001-DCR-J | DCR-J | validation_complete | val@0 | 200 | EN=7.1947, MI=2.1795, FMI=0.4668, PSNR=15.8888, Qabf=0.7106, Nabf=0.0071, AG=14.7102, SF=33.7313, SD=42.0320, CC=0.6567, SCD=1.5800, SSIM=0.5352, MS_SSIM=0.6366, VIF=0.2280 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch001-LWPD-E2-E16 | LWPD-E2-E16 | validation_complete | val@0 | 200 | EN=7.3035, MI=4.7581, FMI=0.7461, PSNR=13.8608, Qabf=0.8248, Nabf=0.0183, AG=18.6348, SF=44.3307, SD=52.9780, CC=0.5511, SCD=1.2241, SSIM=0.5309, MS_SSIM=0.5800, VIF=0.4166 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch001-V2-H-R4 | V2-H-R4 | validation_complete | val@0 | 200 | EN=7.3267, MI=4.6199, FMI=0.7558, PSNR=13.7887, Qabf=0.8246, Nabf=0.0197, AG=18.6158, SF=44.3117, SD=53.5521, CC=0.5566, SCD=1.5461, SSIM=0.5323, MS_SSIM=0.5829, VIF=0.4201 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch001-E2-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_001/val200_analytic/E2-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/E2-J/epoch_001/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch001-DCR-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_001/val200_analytic/DCR-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_001/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch001-LWPD-E2-E16`：`test_result/e2_dcr_v32_full_state_v2/epoch_001/val200_analytic/LWPD-E2-E16/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch001-V2-H-R4`：`test_result/e2_dcr_v32_full_state_v2/epoch_001/val200_analytic/V2-H-R4/metrics.csv`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/V2-H-Continue/epoch_004.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch002

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch002-E2-J | E2-J | validation_complete | val@0 | 200 | EN=7.1435, MI=2.1337, FMI=0.4372, PSNR=15.8517, Qabf=0.6733, Nabf=0.0101, AG=14.6085, SF=33.8310, SD=42.3714, CC=0.6566, SCD=1.5779, SSIM=0.5420, MS_SSIM=0.6409, VIF=0.2096 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch002-DCR-J | DCR-J | validation_complete | val@0 | 200 | EN=7.1378, MI=2.1831, FMI=0.4692, PSNR=15.9597, Qabf=0.7144, Nabf=0.0042, AG=14.2982, SF=33.7703, SD=40.9723, CC=0.6564, SCD=1.5456, SSIM=0.5466, MS_SSIM=0.6398, VIF=0.2289 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch002-LWPD-E2-E16 | LWPD-E2-E16 | validation_complete | val@0 | 200 | EN=7.3035, MI=4.7581, FMI=0.7461, PSNR=13.8608, Qabf=0.8248, Nabf=0.0183, AG=18.6348, SF=44.3307, SD=52.9780, CC=0.5511, SCD=1.2241, SSIM=0.5309, MS_SSIM=0.5800, VIF=0.4166 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch002-V2-H-R4 | V2-H-R4 | validation_complete | val@0 | 200 | EN=7.3267, MI=4.6199, FMI=0.7558, PSNR=13.7887, Qabf=0.8246, Nabf=0.0197, AG=18.6158, SF=44.3117, SD=53.5521, CC=0.5566, SCD=1.5461, SSIM=0.5323, MS_SSIM=0.5829, VIF=0.4201 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch002-E2-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_002/val200_analytic/E2-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/E2-J/epoch_002/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch002-DCR-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_002/val200_analytic/DCR-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_002/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch002-LWPD-E2-E16`：`test_result/e2_dcr_v32_full_state_v2/epoch_002/val200_analytic/LWPD-E2-E16/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch002-V2-H-R4`：`test_result/e2_dcr_v32_full_state_v2/epoch_002/val200_analytic/V2-H-R4/metrics.csv`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/V2-H-Continue/epoch_004.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch003

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch003-E2-J | E2-J | validation_complete | val@0 | 200 | EN=7.1700, MI=2.1495, FMI=0.4541, PSNR=15.8312, Qabf=0.6931, Nabf=0.0091, AG=14.7159, SF=34.3574, SD=42.9529, CC=0.6556, SCD=1.5931, SSIM=0.5431, MS_SSIM=0.6397, VIF=0.2170 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch003-DCR-J | DCR-J | validation_complete | val@0 | 200 | EN=7.1432, MI=2.2098, FMI=0.4709, PSNR=15.9556, Qabf=0.7163, Nabf=0.0040, AG=14.3229, SF=33.9293, SD=41.4242, CC=0.6571, SCD=1.5627, SSIM=0.5475, MS_SSIM=0.6410, VIF=0.2310 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch003-LWPD-E2-E16 | LWPD-E2-E16 | validation_complete | val@0 | 200 | EN=7.3035, MI=4.7581, FMI=0.7461, PSNR=13.8608, Qabf=0.8248, Nabf=0.0183, AG=18.6348, SF=44.3307, SD=52.9780, CC=0.5511, SCD=1.2241, SSIM=0.5309, MS_SSIM=0.5800, VIF=0.4166 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch003-V2-H-R4 | V2-H-R4 | validation_complete | val@0 | 200 | EN=7.3267, MI=4.6199, FMI=0.7558, PSNR=13.7887, Qabf=0.8246, Nabf=0.0197, AG=18.6158, SF=44.3117, SD=53.5521, CC=0.5566, SCD=1.5461, SSIM=0.5323, MS_SSIM=0.5829, VIF=0.4201 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch003-E2-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_003/val200_analytic/E2-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/E2-J/epoch_003/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch003-DCR-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_003/val200_analytic/DCR-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_003/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch003-LWPD-E2-E16`：`test_result/e2_dcr_v32_full_state_v2/epoch_003/val200_analytic/LWPD-E2-E16/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch003-V2-H-R4`：`test_result/e2_dcr_v32_full_state_v2/epoch_003/val200_analytic/V2-H-R4/metrics.csv`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/V2-H-Continue/epoch_004.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch006

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch006-E2-J | E2-J | validation_complete | val@0 | 200 | EN=7.1838, MI=2.1785, FMI=0.4843, PSNR=15.7877, Qabf=0.7153, Nabf=0.0068, AG=14.8791, SF=35.3061, SD=43.3904, CC=0.6548, SCD=1.6000, SSIM=0.5460, MS_SSIM=0.6391, VIF=0.2268 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch006-DCR-J | DCR-J | validation_complete | val@0 | 200 | EN=7.1734, MI=2.1826, FMI=0.4876, PSNR=15.8753, Qabf=0.7203, Nabf=0.0043, AG=14.4529, SF=34.2202, SD=42.2859, CC=0.6564, SCD=1.5772, SSIM=0.5470, MS_SSIM=0.6391, VIF=0.2302 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch006-LWPD-E2-E16 | LWPD-E2-E16 | validation_complete | val@0 | 200 | EN=7.3035, MI=4.7581, FMI=0.7461, PSNR=13.8608, Qabf=0.8248, Nabf=0.0183, AG=18.6348, SF=44.3307, SD=52.9780, CC=0.5511, SCD=1.2241, SSIM=0.5309, MS_SSIM=0.5800, VIF=0.4166 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch006-V2-H-R4 | V2-H-R4 | validation_complete | val@0 | 200 | EN=7.3267, MI=4.6199, FMI=0.7558, PSNR=13.7887, Qabf=0.8246, Nabf=0.0197, AG=18.6158, SF=44.3117, SD=53.5521, CC=0.5566, SCD=1.5461, SSIM=0.5323, MS_SSIM=0.5829, VIF=0.4201 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch006-E2-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_006/val200_analytic/E2-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/E2-J/epoch_006/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch006-DCR-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_006/val200_analytic/DCR-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_006/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch006-LWPD-E2-E16`：`test_result/e2_dcr_v32_full_state_v2/epoch_006/val200_analytic/LWPD-E2-E16/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch006-V2-H-R4`：`test_result/e2_dcr_v32_full_state_v2/epoch_006/val200_analytic/V2-H-R4/metrics.csv`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/V2-H-Continue/epoch_004.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch009

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch009-E2-J | E2-J | validation_complete | val@0 | 200 | EN=7.1890, MI=2.1875, FMI=0.4939, PSNR=15.8105, Qabf=0.7174, Nabf=0.0057, AG=14.7605, SF=34.9941, SD=43.1323, CC=0.6555, SCD=1.5974, SSIM=0.5465, MS_SSIM=0.6397, VIF=0.2290 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch009-DCR-J | DCR-J | validation_complete | val@0 | 200 | EN=7.1900, MI=2.1873, FMI=0.4852, PSNR=15.8212, Qabf=0.7198, Nabf=0.0044, AG=14.5428, SF=34.5067, SD=42.9423, CC=0.6562, SCD=1.5932, SSIM=0.5470, MS_SSIM=0.6402, VIF=0.2281 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch009-LWPD-E2-E16 | LWPD-E2-E16 | validation_complete | val@0 | 200 | EN=7.3035, MI=4.7581, FMI=0.7461, PSNR=13.8608, Qabf=0.8248, Nabf=0.0183, AG=18.6348, SF=44.3307, SD=52.9780, CC=0.5511, SCD=1.2241, SSIM=0.5309, MS_SSIM=0.5800, VIF=0.4166 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch009-V2-H-R4 | V2-H-R4 | validation_complete | val@0 | 200 | EN=7.3267, MI=4.6199, FMI=0.7558, PSNR=13.7887, Qabf=0.8246, Nabf=0.0197, AG=18.6158, SF=44.3117, SD=53.5521, CC=0.5566, SCD=1.5461, SSIM=0.5323, MS_SSIM=0.5829, VIF=0.4201 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch009-E2-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_analytic/E2-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/E2-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch009-DCR-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_analytic/DCR-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch009-LWPD-E2-E16`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_analytic/LWPD-E2-E16/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch009-V2-H-R4`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_analytic/V2-H-R4/metrics.csv`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/V2-H-Continue/epoch_004.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch012

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch012-E2-J | E2-J | validation_complete | val@0 | 200 | EN=7.1717, MI=2.1910, FMI=0.4886, PSNR=15.8629, Qabf=0.7165, Nabf=0.0045, AG=14.5529, SF=34.6537, SD=42.4770, CC=0.6565, SCD=1.5839, SSIM=0.5467, MS_SSIM=0.6404, VIF=0.2302 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch012-DCR-J | DCR-J | validation_complete | val@0 | 200 | EN=7.1670, MI=2.1652, FMI=0.4821, PSNR=15.8774, Qabf=0.7174, Nabf=0.0038, AG=14.3898, SF=34.2041, SD=42.0200, CC=0.6562, SCD=1.5657, SSIM=0.5469, MS_SSIM=0.6407, VIF=0.2274 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch012-LWPD-E2-E16 | LWPD-E2-E16 | validation_complete | val@0 | 200 | EN=7.3035, MI=4.7581, FMI=0.7461, PSNR=13.8608, Qabf=0.8248, Nabf=0.0183, AG=18.6348, SF=44.3307, SD=52.9780, CC=0.5511, SCD=1.2241, SSIM=0.5309, MS_SSIM=0.5800, VIF=0.4166 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch012-V2-H-R4 | V2-H-R4 | validation_complete | val@0 | 200 | EN=7.3267, MI=4.6199, FMI=0.7558, PSNR=13.7887, Qabf=0.8246, Nabf=0.0197, AG=18.6158, SF=44.3117, SD=53.5521, CC=0.5566, SCD=1.5461, SSIM=0.5323, MS_SSIM=0.5829, VIF=0.4201 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch012-E2-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_012/val200_analytic/E2-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/E2-J/epoch_012/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch012-DCR-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_012/val200_analytic/DCR-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_012/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch012-LWPD-E2-E16`：`test_result/e2_dcr_v32_full_state_v2/epoch_012/val200_analytic/LWPD-E2-E16/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch012-V2-H-R4`：`test_result/e2_dcr_v32_full_state_v2/epoch_012/val200_analytic/V2-H-R4/metrics.csv`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/V2-H-Continue/epoch_004.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch015

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch015-E2-J | E2-J | validation_complete | val@0 | 200 | EN=7.1796, MI=2.1846, FMI=0.4948, PSNR=15.8370, Qabf=0.7195, Nabf=0.0050, AG=14.7284, SF=35.1023, SD=42.6884, CC=0.6556, SCD=1.5840, SSIM=0.5471, MS_SSIM=0.6400, VIF=0.2303 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch015-DCR-J | DCR-J | validation_complete | val@0 | 200 | EN=7.1763, MI=2.1616, FMI=0.4844, PSNR=15.8663, Qabf=0.7197, Nabf=0.0041, AG=14.4856, SF=34.4405, SD=42.2002, CC=0.6561, SCD=1.5701, SSIM=0.5466, MS_SSIM=0.6402, VIF=0.2281 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch015-LWPD-E2-E16 | LWPD-E2-E16 | validation_complete | val@0 | 200 | EN=7.3035, MI=4.7581, FMI=0.7461, PSNR=13.8608, Qabf=0.8248, Nabf=0.0183, AG=18.6348, SF=44.3307, SD=52.9780, CC=0.5511, SCD=1.2241, SSIM=0.5309, MS_SSIM=0.5800, VIF=0.4166 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch015-V2-H-R4 | V2-H-R4 | validation_complete | val@0 | 200 | EN=7.3267, MI=4.6199, FMI=0.7558, PSNR=13.7887, Qabf=0.8246, Nabf=0.0197, AG=18.6158, SF=44.3117, SD=53.5521, CC=0.5566, SCD=1.5461, SSIM=0.5323, MS_SSIM=0.5829, VIF=0.4201 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch015-E2-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_015/val200_analytic/E2-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/E2-J/epoch_015/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch015-DCR-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_015/val200_analytic/DCR-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_015/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch015-LWPD-E2-E16`：`test_result/e2_dcr_v32_full_state_v2/epoch_015/val200_analytic/LWPD-E2-E16/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_analytic-epoch015-V2-H-R4`：`test_result/e2_dcr_v32_full_state_v2/epoch_015/val200_analytic/V2-H-R4/metrics.csv`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/V2-H-Continue/epoch_004.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_base_alpha_v1-epoch009

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_base_alpha_v1-epoch009-A0_alpha000 | A0_alpha000 | validation_complete | val@0 | 200 | EN=7.1900, MI=2.1873, FMI=0.4852, PSNR=15.8212, Qabf=0.7198, Nabf=0.0044, AG=14.5428, SF=34.5067, SD=42.9423, CC=0.6562, SCD=1.5932, SSIM=0.5470, MS_SSIM=0.6269, VIF=0.2281 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_base_alpha_v1-epoch009-A1_alpha025 | A1_alpha025 | validation_complete | val@0 | 200 | EN=7.1970, MI=2.2519, FMI=0.4994, PSNR=15.8516, Qabf=0.7223, Nabf=0.0038, AG=14.4987, SF=34.4465, SD=43.2901, CC=0.6605, SCD=1.6267, SSIM=0.5475, MS_SSIM=0.6296, VIF=0.2325 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_base_alpha_v1-epoch009-A2_alpha050 | A2_alpha050 | validation_complete | val@0 | 200 | EN=7.2068, MI=2.3086, FMI=0.4923, PSNR=15.8654, Qabf=0.7239, Nabf=0.0033, AG=14.4556, SF=34.3848, SD=43.6939, CC=0.6637, SCD=1.6553, SSIM=0.5473, MS_SSIM=0.6313, VIF=0.2360 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_base_alpha_v1-epoch009-A3_alpha075 | A3_alpha075 | validation_complete | val@0 | 200 | EN=7.2179, MI=2.3522, FMI=0.4821, PSNR=15.8625, Qabf=0.7246, Nabf=0.0030, AG=14.4133, SF=34.3223, SD=44.1513, CC=0.6658, SCD=1.6787, SSIM=0.5464, MS_SSIM=0.6320, VIF=0.2385 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_base_alpha_v1-epoch009-A4_alpha100 | A4_alpha100 | validation_complete | val@0 | 200 | EN=7.2303, MI=2.3776, FMI=0.4958, PSNR=15.8435, Qabf=0.7243, Nabf=0.0027, AG=14.3719, SF=34.2593, SD=44.6550, CC=0.6670, SCD=1.6965, SSIM=0.5448, MS_SSIM=0.6318, VIF=0.2396 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_base_alpha_v1-epoch009-A0_alpha000`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_base_alpha_v1/A0_alpha000/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_base_alpha_v1-epoch009-A1_alpha025`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_base_alpha_v1/A1_alpha025/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_base_alpha_v1-epoch009-A2_alpha050`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_base_alpha_v1/A2_alpha050/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_base_alpha_v1-epoch009-A3_alpha075`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_base_alpha_v1/A3_alpha075/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val200_base_alpha_v1-epoch009-A4_alpha100`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val200_base_alpha_v1/A4_alpha100/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800-heldout-epoch009

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800-heldout-epoch009-LWPD-E2-E16 | LWPD-E2-E16 | validation_complete | val@0 | 800 | EN=7.3082, MI=4.5650, FMI=0.7010, PSNR=13.7709, Qabf=0.8134, Nabf=0.0199, AG=18.5780, SF=44.1400, SD=52.2092, CC=0.5634, SCD=1.2631, SSIM=0.5281, MS_SSIM=0.5884, VIF=0.3970 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800-heldout-epoch009-V2-H-R4 | V2-H-R4 | validation_complete | val@0 | 800 | EN=7.3290, MI=4.4493, FMI=0.7025, PSNR=13.6881, Qabf=0.8132, Nabf=0.0216, AG=18.5534, SF=44.1425, SD=52.8154, CC=0.5687, SCD=1.5561, SSIM=0.5296, MS_SSIM=0.5913, VIF=0.4015 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800-heldout-epoch009-E2-J | E2-J | validation_complete | val@0 | 800 | EN=7.1774, MI=2.1813, FMI=0.4833, PSNR=15.6841, Qabf=0.7052, Nabf=0.0056, AG=14.6755, SF=34.7567, SD=43.3328, CC=0.6627, SCD=1.6160, SSIM=0.5451, MS_SSIM=0.6468, VIF=0.2259 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800-heldout-epoch009-DCR-J | DCR-J | validation_complete | val@0 | 800 | EN=7.1794, MI=2.1769, FMI=0.4908, PSNR=15.6913, Qabf=0.7075, Nabf=0.0043, AG=14.4744, SF=34.2775, SD=43.1469, CC=0.6634, SCD=1.6108, SSIM=0.5457, MS_SSIM=0.6471, VIF=0.2246 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800-heldout-epoch009-LWPD-E2-E16`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val800_holdout/LWPD-E2-E16/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800-heldout-epoch009-V2-H-R4`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val800_holdout/V2-H-R4/metrics.csv`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/V2-H-Continue/epoch_004.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800-heldout-epoch009-E2-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val800_holdout/E2-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/E2-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800-heldout-epoch009-DCR-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val800_holdout/DCR-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_base_alpha_v1-epoch009

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_base_alpha_v1-epoch009-A0_alpha000 | A0_alpha000 | validation_complete | val@0 | 800 | EN=7.1794, MI=2.1769, FMI=0.4908, PSNR=15.6913, Qabf=0.7075, Nabf=0.0043, AG=14.4744, SF=34.2775, SD=43.1469, CC=0.6634, SCD=1.6108, SSIM=0.5457, MS_SSIM=0.6471, VIF=0.2246 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_base_alpha_v1-epoch009-A2_alpha050 | A2_alpha050 | validation_complete | val@0 | 800 | EN=7.1946, MI=2.2947, FMI=0.4912, PSNR=15.7323, Qabf=0.7112, Nabf=0.0032, AG=14.3895, SF=34.1569, SD=43.8937, CC=0.6711, SCD=1.6719, SSIM=0.5459, MS_SSIM=0.6520, VIF=0.2320 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_base_alpha_v1-epoch009-E2-J | E2-J | validation_complete | val@0 | 800 | EN=7.1774, MI=2.1813, FMI=0.4833, PSNR=15.6841, Qabf=0.7052, Nabf=0.0056, AG=14.6755, SF=34.7567, SD=43.3328, CC=0.6627, SCD=1.6160, SSIM=0.5451, MS_SSIM=0.6468, VIF=0.2259 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_base_alpha_v1-epoch009-LWPD-E2-E16 | LWPD-E2-E16 | validation_complete | val@0 | 800 | EN=7.3082, MI=4.5650, FMI=0.7010, PSNR=13.7709, Qabf=0.8134, Nabf=0.0199, AG=18.5780, SF=44.1400, SD=52.2092, CC=0.5634, SCD=1.2631, SSIM=0.5281, MS_SSIM=0.5884, VIF=0.3970 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_base_alpha_v1-epoch009-V2-H-R4 | V2-H-R4 | validation_complete | val@0 | 800 | EN=7.3290, MI=4.4493, FMI=0.7025, PSNR=13.6881, Qabf=0.8132, Nabf=0.0216, AG=18.5534, SF=44.1425, SD=52.8154, CC=0.5687, SCD=1.5561, SSIM=0.5296, MS_SSIM=0.5913, VIF=0.4015 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_base_alpha_v1-epoch009-A0_alpha000`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val800_base_alpha_v1/A0_alpha000/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_base_alpha_v1-epoch009-A2_alpha050`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val800_base_alpha_v1/A2_alpha050/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_base_alpha_v1-epoch009-E2-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val800_base_alpha_v1/E2-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/E2-J/epoch_009/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_base_alpha_v1-epoch009-LWPD-E2-E16`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val800_base_alpha_v1/LWPD-E2-E16/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_base_alpha_v1-epoch009-V2-H-R4`：`test_result/e2_dcr_v32_full_state_v2/epoch_009/val800_base_alpha_v1/V2-H-R4/metrics.csv`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/V2-H-Continue/epoch_004.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_e2_dcr_cross_v1-epoch015

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_e2_dcr_cross_v1-epoch015-A0_E2_Base_E2_Detail | A0_E2_Base_E2_Detail | validation_complete | val@0 | 800 | EN=7.3082, MI=4.5650, FMI=0.7010, PSNR=13.7709, Qabf=0.8134, Nabf=0.0199, AG=18.5780, SF=44.1400, SD=52.2092, CC=0.5634, SCD=1.2631, SSIM=0.5281, MS_SSIM=0.5884, VIF=0.3970 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_e2_dcr_cross_v1-epoch015-A1_DCR_Base_E2_Detail | A1_DCR_Base_E2_Detail | validation_complete | val@0 | 800 | EN=7.2846, MI=2.2253, FMI=0.6291, PSNR=15.1496, Qabf=0.7942, Nabf=0.0247, AG=18.4064, SF=43.7464, SD=47.2828, CC=0.6275, SCD=1.5421, SSIM=0.5150, MS_SSIM=0.6193, VIF=0.2656 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_e2_dcr_cross_v1-epoch015-A2_E2_Base_DCR_Detail | A2_E2_Base_DCR_Detail | validation_complete | val@0 | 800 | EN=7.2516, MI=2.7054, FMI=0.5142, PSNR=14.3476, Qabf=0.7274, Nabf=0.0026, AG=14.4277, SF=34.2909, SD=46.8789, CC=0.5895, SCD=1.3761, SSIM=0.5505, MS_SSIM=0.6158, VIF=0.2526 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_e2_dcr_cross_v1-epoch015-A3_DCR_Base_DCR_Detail | A3_DCR_Base_DCR_Detail | validation_complete | val@0 | 800 | EN=7.1655, MI=2.1523, FMI=0.4911, PSNR=15.7367, Qabf=0.7075, Nabf=0.0040, AG=14.4052, SF=34.1983, SD=42.3922, CC=0.6631, SCD=1.5864, SSIM=0.5450, MS_SSIM=0.6469, VIF=0.2248 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_e2_dcr_cross_v1-epoch015-A0_E2_Base_E2_Detail`：`test_result/e2_dcr_v32_full_state_v2/epoch_015/val800_e2_dcr_cross_v1/A0_E2_Base_E2_Detail/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_e2_dcr_cross_v1-epoch015-A1_DCR_Base_E2_Detail`：`test_result/e2_dcr_v32_full_state_v2/epoch_015/val800_e2_dcr_cross_v1/A1_DCR_Base_E2_Detail/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_015/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_e2_dcr_cross_v1-epoch015-A2_E2_Base_DCR_Detail`：`test_result/e2_dcr_v32_full_state_v2/epoch_015/val800_e2_dcr_cross_v1/A2_E2_Base_DCR_Detail/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_015/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_e2_dcr_cross_v1-epoch015-A3_DCR_Base_DCR_Detail`：`test_result/e2_dcr_v32_full_state_v2/epoch_015/val800_e2_dcr_cross_v1/A3_DCR_Base_DCR_Detail/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_015/checkpoint.pth`。

## QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_final_v1-epoch015

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_final_v1-epoch015-LWPD-E2-E16 | LWPD-E2-E16 | validation_complete | val@0 | 800 | EN=7.3082, MI=4.5650, FMI=0.7010, PSNR=13.7709, Qabf=0.8134, Nabf=0.0199, AG=18.5780, SF=44.1400, SD=52.2092, CC=0.5634, SCD=1.2631, SSIM=0.5281, MS_SSIM=0.5884, VIF=0.3970 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_final_v1-epoch015-E2-J | E2-J | validation_complete | val@0 | 800 | EN=7.1688, MI=2.1773, FMI=0.4866, PSNR=15.7095, Qabf=0.7073, Nabf=0.0050, AG=14.6454, SF=34.8723, SD=42.8907, CC=0.6626, SCD=1.6017, SSIM=0.5455, MS_SSIM=0.6468, VIF=0.2270 |
| QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_final_v1-epoch015-DCR-J | DCR-J | validation_complete | val@0 | 800 | EN=7.1655, MI=2.1523, FMI=0.4911, PSNR=15.7367, Qabf=0.7075, Nabf=0.0040, AG=14.4052, SF=34.1983, SD=42.3922, CC=0.6631, SCD=1.5864, SSIM=0.5450, MS_SSIM=0.6469, VIF=0.2248 |

来源：

- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_final_v1-epoch015-LWPD-E2-E16`：`test_result/e2_dcr_v32_full_state_v2/epoch_015/val800_final_v1/LWPD-E2-E16/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_final_v1-epoch015-E2-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_015/val800_final_v1/E2-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/E2-J/epoch_015/checkpoint.pth`。
- `QXS-E2-DCR-V32-FULL-STATE-V2-SEED42-val800_final_v1-epoch015-DCR-J`：`test_result/e2_dcr_v32_full_state_v2/epoch_015/val800_final_v1/DCR-J/metrics.csv`；checkpoint `models/e2_dcr_v32_full_state_v2/seed42/DCR-J/epoch_015/checkpoint.pth`。

## QXS-E2-DCR-V32-SEED42-TRAIN-003-DCR-J

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-SEED42-TRAIN-003-DCR-J | DCR-J | training_complete | train@0 | 8000 | L_total=0.0784, L_B=0.0363, L_D=0.0182, L_sat=0.0024, L_con=0.0507, L_range=0.0022, L_invalid=0.0060 |

来源：

- `QXS-E2-DCR-V32-SEED42-TRAIN-003-DCR-J`：`models/e2_dcr_v32/seed42/DCR-J/epoch_003/run_metadata.json`；checkpoint `models/e2_dcr_v32/seed42/DCR-J/epoch_003/checkpoint.pth`。

## QXS-E2-DCR-V32-SEED42-TRAIN-003-E2-J

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-SEED42-TRAIN-003-E2-J | E2-J | training_complete | train@0 | 8000 | L_total=0.0488, L_B=0.0277, L_D=0.0127, L_sat=0.0017, L_con=0.0000, L_range=0.0000, L_invalid=0.0003 |

来源：

- `QXS-E2-DCR-V32-SEED42-TRAIN-003-E2-J`：`models/e2_dcr_v32/seed42/E2-J/epoch_003/run_metadata.json`；checkpoint `models/e2_dcr_v32/seed42/E2-J/epoch_003/checkpoint.pth`。

## QXS-E2-DCR-V32-SEED42-val200-epoch003

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DCR-V32-SEED42-val200-epoch003-E2-J | E2-J | validation_complete | val@0 | 200 | EN=7.4443, MI=2.3456, FMI=0.4326, PSNR=14.9524, Qabf=0.6491, Nabf=0.0244, AG=15.6636, SF=36.0633, SD=52.1879, CC=0.6730, SCD=1.8466, SSIM=0.5342, MS_SSIM=0.6180, VIF=0.2131 |
| QXS-E2-DCR-V32-SEED42-val200-epoch003-DCR-J | DCR-J | validation_complete | val@0 | 200 | EN=7.3680, MI=2.2013, FMI=0.4173, PSNR=15.0151, Qabf=0.6600, Nabf=0.0229, AG=15.0157, SF=32.5224, SD=51.7371, CC=0.6739, SCD=1.8161, SSIM=0.5109, MS_SSIM=0.6133, VIF=0.1991 |

来源：

- `QXS-E2-DCR-V32-SEED42-val200-epoch003-E2-J`：`test_result/e2_dcr_v32/epoch_003/val200/E2-J/metrics.csv`；checkpoint `models/e2_dcr_v32/seed42/E2-J/epoch_003/checkpoint.pth`。
- `QXS-E2-DCR-V32-SEED42-val200-epoch003-DCR-J`：`test_result/e2_dcr_v32/epoch_003/val200/DCR-J/metrics.csv`；checkpoint `models/e2_dcr_v32/seed42/DCR-J/epoch_003/checkpoint.pth`。

## QXS-E2-DISJOINT-SUPERVISION-DE053C8FC721

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DISJOINT-SUPERVISION-DE053C8FC721 | Local supervision with independent read footprints and disjoint edits | diagnostic_fixed_subset | val@0 | 3 | selected_probes=3.0000, primary_matched=3.0000, restored_wins=2.0000, sar_matched=2.0000, sar_retention_wins=2.0000, real_confirmed_sar_points=0.0000 |

来源：

- `QXS-E2-DISJOINT-SUPERVISION-DE053C8FC721`：`test_result/e2_disjoint_supervision_v1/independent3/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-DISJOINT-SUPERVISION-E4BFB6C0BD04

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DISJOINT-SUPERVISION-E4BFB6C0BD04 | Local supervision with independent read footprints and disjoint edits | diagnostic_fixed_subset | val@0 | 1 | selected_probes=1.0000, primary_matched=1.0000, restored_wins=1.0000, sar_matched=1.0000, sar_retention_wins=1.0000, real_confirmed_sar_points=0.0000 |

来源：

- `QXS-E2-DISJOINT-SUPERVISION-E4BFB6C0BD04`：`test_result/e2_disjoint_supervision_v1/smoke_1276_B/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-DRF-FIXED-SPLIT-V1-VAL8-REF-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-DRF-FIXED-SPLIT-V1-VAL8-REF-FMI-E2 | Frozen optical Base E2 | diagnostic_fixed_subset | val@0 | 8 | 0.6537 | 0.7863 | 0.0332 | 0.5262 | 0.5673 | 0.3338 |
| QXS-E2-DRF-FIXED-SPLIT-V1-VAL8-REF-FMI-UNIFORM | Equal-RMS uniform SAR Detail attenuation | diagnostic_fixed_subset | val@0 | 8 | 0.6395 | 0.7860 | 0.0210 | 0.5281 | 0.5672 | 0.3327 |
| QXS-E2-DRF-FIXED-SPLIT-V1-VAL8-REF-FMI-OPTICAL-BASE-VARIANCE | Equal-RMS fixed optical Base variance split | diagnostic_fixed_subset | val@0 | 8 | 0.6441 | 0.7848 | 0.0283 | 0.5278 | 0.5672 | 0.3284 |
| QXS-E2-DRF-FIXED-SPLIT-V1-VAL8-REF-FMI-DETAIL-COHERENCE | Equal-RMS SAR Detail directional coherence split | diagnostic_fixed_subset | val@0 | 8 | 0.6388 | 0.7860 | 0.0211 | 0.5281 | 0.5671 | 0.3321 |
| QXS-E2-DRF-FIXED-SPLIT-V1-VAL8-REF-FMI-DETAIL-AND-FUSED-BASE | Equal-RMS SAR Detail coherence and fused Base split | diagnostic_fixed_subset | val@0 | 8 | 0.6426 | 0.7858 | 0.0216 | 0.5282 | 0.5672 | 0.3315 |

来源：

- `QXS-E2-DRF-FIXED-SPLIT-V1-VAL8-REF-FMI-E2`：`test_result/drf_fixed_split_v1/val8_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-DRF-FIXED-SPLIT-V1-VAL8-REF-FMI-UNIFORM`：`test_result/drf_fixed_split_v1/val8_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-DRF-FIXED-SPLIT-V1-VAL8-REF-FMI-OPTICAL-BASE-VARIANCE`：`test_result/drf_fixed_split_v1/val8_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-DRF-FIXED-SPLIT-V1-VAL8-REF-FMI-DETAIL-COHERENCE`：`test_result/drf_fixed_split_v1/val8_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-DRF-FIXED-SPLIT-V1-VAL8-REF-FMI-DETAIL-AND-FUSED-BASE`：`test_result/drf_fixed_split_v1/val8_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-DRF-MANUAL-BACKGROUND-V1-VAL8-REF-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-DRF-MANUAL-BACKGROUND-V1-VAL8-REF-FMI-E2 | Archived frozen optical Base E2 | diagnostic_fixed_subset | val@0 | 8 | 0.6537 | 0.7863 | 0.0332 | 0.5262 | 0.5673 | 0.3338 |
| QXS-E2-DRF-MANUAL-BACKGROUND-V1-VAL8-REF-FMI-UNIFORM | Archived 10 percent uniform SAR Detail attenuation | diagnostic_fixed_subset | val@0 | 8 | 0.6395 | 0.7860 | 0.0210 | 0.5281 | 0.5672 | 0.3327 |
| QXS-E2-DRF-MANUAL-BACKGROUND-V1-VAL8-REF-FMI-MANUAL-BACKGROUND | Equal-RMS source-annotated background-only SAR Detail attenuation | diagnostic_fixed_subset | val@0 | 8 | 0.6376 | 0.7842 | 0.0320 | 0.5265 | 0.5671 | 0.3277 |

来源：

- `QXS-E2-DRF-MANUAL-BACKGROUND-V1-VAL8-REF-FMI-E2`：`test_result/drf_manual_mask_v1/val8_paired_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-DRF-MANUAL-BACKGROUND-V1-VAL8-REF-FMI-UNIFORM`：`test_result/drf_manual_mask_v1/val8_paired_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-DRF-MANUAL-BACKGROUND-V1-VAL8-REF-FMI-MANUAL-BACKGROUND`：`test_result/drf_manual_mask_v1/val8_paired_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-DRPR-V21-SEED42-TRAIN-DRPR-G100

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DRPR-V21-SEED42-TRAIN-DRPR-G100 | DRPR-G100 | training_complete | train@0 | 8000 | train_loss=0.7625, train_intensity=0.1013, train_gradient=0.0661, samples=8000.0000, updates=1000.0000 |

来源：

- `QXS-E2-DRPR-V21-SEED42-TRAIN-DRPR-G100`：`models/e2_drpr_v21/seed42/DRPR-G100/run_metadata.json`；checkpoint `models/e2_drpr_v21/seed42/DRPR-G100/epoch_001.pth`。

## QXS-E2-DRPR-V21-SEED42-TRAIN-DRPR-G50

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-DRPR-V21-SEED42-TRAIN-DRPR-G50 | DRPR-G50 | training_complete | train@0 | 8000 | train_loss=0.4301, train_intensity=0.0946, train_gradient=0.0671, samples=8000.0000, updates=1000.0000 |

来源：

- `QXS-E2-DRPR-V21-SEED42-TRAIN-DRPR-G50`：`models/e2_drpr_v21/seed42/DRPR-G50/run_metadata.json`；checkpoint `models/e2_drpr_v21/seed42/DRPR-G50/epoch_001.pth`。

## QXS-E2-DRPR-V21-SEED42-VAL200_CONTROLS

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-DRPR-V21-SEED42-VAL200_CONTROLS-LWPD-E2-E16 | LWPD-E2-E16 | development_validation | val@0 | 200 | 0.7463 | 0.8248 | 0.0183 | 0.5308 | 0.5814 | 0.4167 |
| QXS-E2-DRPR-V21-SEED42-VAL200_CONTROLS-E2-FT | E2-FT | development_validation | val@0 | 200 | 0.7432 | 0.8253 | 0.0309 | 0.5302 | 0.5802 | 0.4177 |
| QXS-E2-DRPR-V21-SEED42-VAL200_CONTROLS-E2-G50 | E2-G50 | development_validation | val@0 | 200 | 0.7292 | 0.8249 | 0.0320 | 0.5288 | 0.5797 | 0.4136 |
| QXS-E2-DRPR-V21-SEED42-VAL200_CONTROLS-E2-G20 | E2-G20 | development_validation | val@0 | 200 | 0.6531 | 0.8220 | 0.0271 | 0.5196 | 0.5824 | 0.3764 |
| QXS-E2-DRPR-V21-SEED42-VAL200_CONTROLS-R6 | R6 | development_validation | val@0 | 200 | 0.6520 | 0.8228 | 0.0072 | 0.5371 | 0.5947 | 0.3867 |

来源：

- `QXS-E2-DRPR-V21-SEED42-VAL200_CONTROLS-LWPD-E2-E16`：`test_result/e2_drpr_v21/val200_controls/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-DRPR-V21-SEED42-VAL200_CONTROLS-E2-FT`：`test_result/e2_drpr_v21/val200_controls/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-FT/epoch_001.pth`。
- `QXS-E2-DRPR-V21-SEED42-VAL200_CONTROLS-E2-G50`：`test_result/e2_drpr_v21/val200_controls/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G50/epoch_001.pth`。
- `QXS-E2-DRPR-V21-SEED42-VAL200_CONTROLS-E2-G20`：`test_result/e2_drpr_v21/val200_controls/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G20/epoch_001.pth`。
- `QXS-E2-DRPR-V21-SEED42-VAL200_CONTROLS-R6`：`test_result/e2_drpr_v21/val200_controls/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。

## QXS-E2-DRPR-V21-SEED42-VAL200_SCREEN_V2

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-DRPR-V21-SEED42-VAL200_SCREEN_V2-LWPD-E2-E16 | LWPD-E2-E16 | development_validation | val@0 | 200 | 0.7463 | 0.8248 | 0.0183 | 0.5308 | 0.5814 | 0.4167 |
| QXS-E2-DRPR-V21-SEED42-VAL200_SCREEN_V2-E2-FT | E2-FT | development_validation | val@0 | 200 | 0.7432 | 0.8253 | 0.0309 | 0.5302 | 0.5802 | 0.4177 |
| QXS-E2-DRPR-V21-SEED42-VAL200_SCREEN_V2-E2-G50 | E2-G50 | development_validation | val@0 | 200 | 0.7292 | 0.8249 | 0.0320 | 0.5288 | 0.5797 | 0.4136 |
| QXS-E2-DRPR-V21-SEED42-VAL200_SCREEN_V2-E2-G20 | E2-G20 | development_validation | val@0 | 200 | 0.6531 | 0.8220 | 0.0271 | 0.5196 | 0.5824 | 0.3764 |
| QXS-E2-DRPR-V21-SEED42-VAL200_SCREEN_V2-R6 | R6 | development_validation | val@0 | 200 | 0.6520 | 0.8228 | 0.0072 | 0.5371 | 0.5947 | 0.3867 |
| QXS-E2-DRPR-V21-SEED42-VAL200_SCREEN_V2-DRPR-G100 | DRPR-G100 | development_validation | val@0 | 200 | 0.7464 | 0.8250 | 0.0253 | 0.5307 | 0.5786 | 0.4183 |
| QXS-E2-DRPR-V21-SEED42-VAL200_SCREEN_V2-DRPR-G50 | DRPR-G50 | development_validation | val@0 | 200 | 0.7278 | 0.8250 | 0.0257 | 0.5282 | 0.5780 | 0.4137 |

来源：

- `QXS-E2-DRPR-V21-SEED42-VAL200_SCREEN_V2-LWPD-E2-E16`：`test_result/e2_drpr_v21/val200_screen_v2/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-DRPR-V21-SEED42-VAL200_SCREEN_V2-E2-FT`：`test_result/e2_drpr_v21/val200_screen_v2/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-FT/epoch_001.pth`。
- `QXS-E2-DRPR-V21-SEED42-VAL200_SCREEN_V2-E2-G50`：`test_result/e2_drpr_v21/val200_screen_v2/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G50/epoch_001.pth`。
- `QXS-E2-DRPR-V21-SEED42-VAL200_SCREEN_V2-E2-G20`：`test_result/e2_drpr_v21/val200_screen_v2/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G20/epoch_001.pth`。
- `QXS-E2-DRPR-V21-SEED42-VAL200_SCREEN_V2-R6`：`test_result/e2_drpr_v21/val200_screen_v2/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-DRPR-V21-SEED42-VAL200_SCREEN_V2-DRPR-G100`：`test_result/e2_drpr_v21/val200_screen_v2/registry_metrics.json`；checkpoint `models/e2_drpr_v21/seed42/DRPR-G100/epoch_001.pth`。
- `QXS-E2-DRPR-V21-SEED42-VAL200_SCREEN_V2-DRPR-G50`：`test_result/e2_drpr_v21/val200_screen_v2/registry_metrics.json`；checkpoint `models/e2_drpr_v21/seed42/DRPR-G50/epoch_001.pth`。

## QXS-E2-E16-BASE-FACTORS-V1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-E16-BASE-FACTORS-V1-B0_E2 | B0_E2 | validation_complete | val@0 | 200 | EN=7.3042, MI=4.7577, FMI=0.7463, PSNR=13.8608, Qabf=0.8248, Nabf=0.0183, AG=18.6349, SF=44.3297, SD=52.9734, CC=0.5511, SCD=1.2237, SSIM=0.5308, MS_SSIM=0.5802, VIF=0.4167 |
| QXS-E2-E16-BASE-FACTORS-V1-B1_Mean | B1_Mean | validation_complete | val@0 | 200 | EN=7.2159, MI=4.7248, FMI=0.6829, PSNR=14.5851, Qabf=0.8220, Nabf=0.0166, AG=18.4520, SF=43.8840, SD=52.1922, CC=0.5506, SCD=1.1960, SSIM=0.5143, MS_SSIM=0.5800, VIF=0.4035 |
| QXS-E2-E16-BASE-FACTORS-V1-B2_Std | B2_Std | validation_complete | val@0 | 200 | EN=7.2739, MI=3.5748, FMI=0.7272, PSNR=14.1100, Qabf=0.8220, Nabf=0.0190, AG=18.5398, SF=44.1631, SD=49.4750, CC=0.5486, SCD=1.1224, SSIM=0.5276, MS_SSIM=0.5800, VIF=0.3673 |
| QXS-E2-E16-BASE-FACTORS-V1-B3_Spatial | B3_Spatial | validation_complete | val@0 | 200 | EN=7.3990, MI=2.5299, FMI=0.6735, PSNR=14.3010, Qabf=0.8092, Nabf=0.0228, AG=18.4159, SF=43.8120, SD=52.1645, CC=0.6363, SCD=1.7666, SSIM=0.5216, MS_SSIM=0.6115, VIF=0.2963 |
| QXS-E2-E16-BASE-FACTORS-V1-B4_Full_Std_Match | B4_Full_Std_Match | validation_complete | val@0 | 200 | EN=7.3273, MI=2.4179, FMI=0.6480, PSNR=15.2588, Qabf=0.8087, Nabf=0.0216, AG=18.3623, SF=43.7362, SD=48.8930, CC=0.6300, SCD=1.6319, SSIM=0.5143, MS_SSIM=0.6127, VIF=0.2826 |

来源：

- `QXS-E2-E16-BASE-FACTORS-V1-B0_E2`：`test_result/e2_e16_base_factors_v1/B0_E2/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-E16-BASE-FACTORS-V1-B1_Mean`：`test_result/e2_e16_base_factors_v1/B1_Mean/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-E16-BASE-FACTORS-V1-B2_Std`：`test_result/e2_e16_base_factors_v1/B2_Std/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-E16-BASE-FACTORS-V1-B3_Spatial`：`test_result/e2_e16_base_factors_v1/B3_Spatial/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-E16-BASE-FACTORS-V1-B4_Full_Std_Match`：`test_result/e2_e16_base_factors_v1/B4_Full_Std_Match/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。

## QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-Original_alpha1 | Original_alpha1 | diagnostic_fixed_subset | val@0 | 10 | 0.3205 | 0.7119 | 0.0422 | 0.5261 | 0.5971 | 0.2720 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B1_GDFN_alpha000 | B1_GDFN_alpha000 | diagnostic_fixed_subset | val@0 | 10 | 0.3475 | 0.5949 | 0.0145 | 0.5405 | 0.6351 | 0.1988 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B1_GDFN_alpha025 | B1_GDFN_alpha025 | diagnostic_fixed_subset | val@0 | 10 | 0.3269 | 0.6533 | 0.0265 | 0.5442 | 0.6230 | 0.2218 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B1_GDFN_alpha050 | B1_GDFN_alpha050 | diagnostic_fixed_subset | val@0 | 10 | 0.3257 | 0.6861 | 0.0334 | 0.5394 | 0.6122 | 0.2445 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B1_GDFN_alpha075 | B1_GDFN_alpha075 | diagnostic_fixed_subset | val@0 | 10 | 0.3387 | 0.7036 | 0.0364 | 0.5325 | 0.6046 | 0.2618 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B3_MDTA_alpha000 | B3_MDTA_alpha000 | diagnostic_fixed_subset | val@0 | 10 | 0.2716 | 0.6659 | 0.0286 | 0.4976 | 0.5631 | 0.2551 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B3_MDTA_alpha025 | B3_MDTA_alpha025 | diagnostic_fixed_subset | val@0 | 10 | 0.2591 | 0.6830 | 0.0306 | 0.5082 | 0.5750 | 0.2628 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B3_MDTA_alpha050 | B3_MDTA_alpha050 | diagnostic_fixed_subset | val@0 | 10 | 0.3018 | 0.6964 | 0.0335 | 0.5165 | 0.5844 | 0.2687 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B3_MDTA_alpha075 | B3_MDTA_alpha075 | diagnostic_fixed_subset | val@0 | 10 | 0.3042 | 0.7060 | 0.0375 | 0.5225 | 0.5916 | 0.2722 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B4_MDTA_alpha000 | B4_MDTA_alpha000 | diagnostic_fixed_subset | val@0 | 10 | 0.2665 | 0.6687 | 0.0066 | 0.4970 | 0.6038 | 0.2295 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B4_MDTA_alpha025 | B4_MDTA_alpha025 | diagnostic_fixed_subset | val@0 | 10 | 0.2695 | 0.6883 | 0.0074 | 0.5068 | 0.6067 | 0.2440 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B4_MDTA_alpha050 | B4_MDTA_alpha050 | diagnostic_fixed_subset | val@0 | 10 | 0.3411 | 0.7020 | 0.0101 | 0.5154 | 0.6063 | 0.2574 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B4_MDTA_alpha075 | B4_MDTA_alpha075 | diagnostic_fixed_subset | val@0 | 10 | 0.3156 | 0.7096 | 0.0171 | 0.5220 | 0.6029 | 0.2675 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B1_GDFN_B3_MDTA_alpha000 | B1_GDFN_B3_MDTA_alpha000 | diagnostic_fixed_subset | val@0 | 10 | 0.3032 | 0.5927 | 0.0164 | 0.5427 | 0.6188 | 0.2117 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B1_GDFN_B3_MDTA_alpha025 | B1_GDFN_B3_MDTA_alpha025 | diagnostic_fixed_subset | val@0 | 10 | 0.3217 | 0.6399 | 0.0273 | 0.5377 | 0.6046 | 0.2249 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B1_GDFN_B3_MDTA_alpha050 | B1_GDFN_B3_MDTA_alpha050 | diagnostic_fixed_subset | val@0 | 10 | 0.2965 | 0.6754 | 0.0321 | 0.5335 | 0.6003 | 0.2476 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B1_GDFN_B3_MDTA_alpha075 | B1_GDFN_B3_MDTA_alpha075 | diagnostic_fixed_subset | val@0 | 10 | 0.3751 | 0.6983 | 0.0347 | 0.5298 | 0.5993 | 0.2633 |

来源：

- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-Original_alpha1`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/Original_alpha1/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B1_GDFN_alpha000`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/B1_GDFN_alpha000/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B1_GDFN_alpha025`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/B1_GDFN_alpha025/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B1_GDFN_alpha050`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/B1_GDFN_alpha050/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B1_GDFN_alpha075`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/B1_GDFN_alpha075/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B3_MDTA_alpha000`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/B3_MDTA_alpha000/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B3_MDTA_alpha025`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/B3_MDTA_alpha025/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B3_MDTA_alpha050`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/B3_MDTA_alpha050/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B3_MDTA_alpha075`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/B3_MDTA_alpha075/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B4_MDTA_alpha000`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/B4_MDTA_alpha000/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B4_MDTA_alpha025`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/B4_MDTA_alpha025/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B4_MDTA_alpha050`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/B4_MDTA_alpha050/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B4_MDTA_alpha075`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/B4_MDTA_alpha075/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B1_GDFN_B3_MDTA_alpha000`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/B1_GDFN_B3_MDTA_alpha000/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B1_GDFN_B3_MDTA_alpha025`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/B1_GDFN_B3_MDTA_alpha025/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B1_GDFN_B3_MDTA_alpha050`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/B1_GDFN_B3_MDTA_alpha050/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-optical_similarity_dominant-B1_GDFN_B3_MDTA_alpha075`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/optical_similarity_dominant/B1_GDFN_B3_MDTA_alpha075/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-Original_alpha1 | Original_alpha1 | diagnostic_fixed_subset | val@0 | 22 | 0.8828 | 0.8768 | 0.0048 | 0.5306 | 0.5524 | 0.4704 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B1_GDFN_alpha000 | B1_GDFN_alpha000 | diagnostic_fixed_subset | val@0 | 22 | 0.5050 | 0.8183 | 0.0034 | 0.5168 | 0.5713 | 0.2964 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B1_GDFN_alpha025 | B1_GDFN_alpha025 | diagnostic_fixed_subset | val@0 | 22 | 0.6511 | 0.8548 | 0.0032 | 0.5268 | 0.5681 | 0.3433 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B1_GDFN_alpha050 | B1_GDFN_alpha050 | diagnostic_fixed_subset | val@0 | 22 | 0.7204 | 0.8701 | 0.0029 | 0.5318 | 0.5636 | 0.3937 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B1_GDFN_alpha075 | B1_GDFN_alpha075 | diagnostic_fixed_subset | val@0 | 22 | 0.8128 | 0.8756 | 0.0022 | 0.5329 | 0.5578 | 0.4447 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B3_MDTA_alpha000 | B3_MDTA_alpha000 | diagnostic_fixed_subset | val@0 | 22 | 0.5522 | 0.8549 | 0.0041 | 0.4905 | 0.5628 | 0.3232 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B3_MDTA_alpha025 | B3_MDTA_alpha025 | diagnostic_fixed_subset | val@0 | 22 | 0.6267 | 0.8683 | 0.0049 | 0.5042 | 0.5635 | 0.3615 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B3_MDTA_alpha050 | B3_MDTA_alpha050 | diagnostic_fixed_subset | val@0 | 22 | 0.7340 | 0.8751 | 0.0056 | 0.5164 | 0.5613 | 0.4033 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B3_MDTA_alpha075 | B3_MDTA_alpha075 | diagnostic_fixed_subset | val@0 | 22 | 0.8415 | 0.8775 | 0.0056 | 0.5261 | 0.5574 | 0.4456 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B4_MDTA_alpha000 | B4_MDTA_alpha000 | diagnostic_fixed_subset | val@0 | 22 | 0.5748 | 0.8581 | 0.0033 | 0.5029 | 0.5468 | 0.3541 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B4_MDTA_alpha025 | B4_MDTA_alpha025 | diagnostic_fixed_subset | val@0 | 22 | 0.6824 | 0.8707 | 0.0040 | 0.5127 | 0.5506 | 0.3889 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B4_MDTA_alpha050 | B4_MDTA_alpha050 | diagnostic_fixed_subset | val@0 | 22 | 0.7102 | 0.8763 | 0.0045 | 0.5212 | 0.5523 | 0.4244 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B4_MDTA_alpha075 | B4_MDTA_alpha075 | diagnostic_fixed_subset | val@0 | 22 | 0.8659 | 0.8778 | 0.0045 | 0.5275 | 0.5527 | 0.4559 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B1_GDFN_B3_MDTA_alpha000 | B1_GDFN_B3_MDTA_alpha000 | diagnostic_fixed_subset | val@0 | 22 | 0.2792 | 0.6898 | 0.0009 | 0.4692 | 0.5808 | 0.2658 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B1_GDFN_B3_MDTA_alpha025 | B1_GDFN_B3_MDTA_alpha025 | diagnostic_fixed_subset | val@0 | 22 | 0.3994 | 0.8196 | 0.0012 | 0.4900 | 0.5792 | 0.3114 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B1_GDFN_B3_MDTA_alpha050 | B1_GDFN_B3_MDTA_alpha050 | diagnostic_fixed_subset | val@0 | 22 | 0.5835 | 0.8644 | 0.0020 | 0.5109 | 0.5732 | 0.3653 |
| QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B1_GDFN_B3_MDTA_alpha075 | B1_GDFN_B3_MDTA_alpha075 | diagnostic_fixed_subset | val@0 | 22 | 0.7977 | 0.8766 | 0.0026 | 0.5270 | 0.5630 | 0.4299 |

来源：

- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-Original_alpha1`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/Original_alpha1/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B1_GDFN_alpha000`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/B1_GDFN_alpha000/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B1_GDFN_alpha025`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/B1_GDFN_alpha025/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B1_GDFN_alpha050`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/B1_GDFN_alpha050/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B1_GDFN_alpha075`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/B1_GDFN_alpha075/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B3_MDTA_alpha000`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/B3_MDTA_alpha000/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B3_MDTA_alpha025`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/B3_MDTA_alpha025/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B3_MDTA_alpha050`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/B3_MDTA_alpha050/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B3_MDTA_alpha075`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/B3_MDTA_alpha075/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B4_MDTA_alpha000`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/B4_MDTA_alpha000/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B4_MDTA_alpha025`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/B4_MDTA_alpha025/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B4_MDTA_alpha050`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/B4_MDTA_alpha050/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B4_MDTA_alpha075`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/B4_MDTA_alpha075/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B1_GDFN_B3_MDTA_alpha000`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/B1_GDFN_B3_MDTA_alpha000/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B1_GDFN_B3_MDTA_alpha025`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/B1_GDFN_B3_MDTA_alpha025/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B1_GDFN_B3_MDTA_alpha050`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/B1_GDFN_B3_MDTA_alpha050/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2-sar_similarity_dominant-B1_GDFN_B3_MDTA_alpha075`：`test_result/e2_frozen_mechanisms_v2/decoder_val32/sar_similarity_dominant/B1_GDFN_B3_MDTA_alpha075/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-E2-FROZEN-MECHANISMS-V1-audit_val32

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-FROZEN-MECHANISMS-V1-audit_val32-Optical-Base-E2-E16 | Optical-Base-E2-E16 | validation_complete | val@0 | 32 | EN=7.3599, MI=4.6074, FMI=0.7071, PSNR=13.5404, Qabf=0.8253, Nabf=0.0165, AG=18.5125, SF=43.8408, SD=53.0034, CC=0.5550, SCD=1.2137, SSIM=0.5292, MS_SSIM=0.5687, VIF=0.4084 |

来源：

- `QXS-E2-FROZEN-MECHANISMS-V1-audit_val32-Optical-Base-E2-E16`：`test_result/e2_frozen_mechanisms_v1/audit_val32/Optical-Base-E2-E16/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-E2-GATE-SCALE-FIXED4-20261113

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GATE-SCALE-FIXED4-20261113 | e2_gate_and_orthogonal_scale_v1 | diagnostic_fixed_subset | val@0 | 4 | optical_gate_energy_survival=0.4161, sar_gate_energy_survival=0.8152, fused_detail_dc_fraction=0.8897 |

来源：

- `QXS-E2-GATE-SCALE-FIXED4-20261113`：`test_result/e2_gate_scale_v1/fixed4_20261113/diagnosis.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-E2-GENERAL-LOSS-SMOKE-s-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-GENERAL-LOSS-V1-S-SEED42-SMOKE | E2 loss s: grad=10.0, structure=0.5 | engineering_smoke | val@0 | 1 | loss=12.5559, structure=0.8389 |

来源：

- `E2-GENERAL-LOSS-V1-S-SEED42-SMOKE`：`models/e2_general_loss_smoke_v1/s_seed42/dry_run_diagnostics.json`；checkpoint `models/direct_fusion_qxs/qxs_direct_seed42_v1/r3/lowest_val_loss_diagnostic.pth`。

## QXS-E2-GENERAL-LOSS-TRAIN8000-b-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-GENERAL-LOSS-V1-B-SEED42-TRAIN8000 | E2 loss b: grad=10.0, structure=0.0 | training_complete | train@0 | 8000 | train_loss=0.7420, val_loss=0.7462 |

来源：

- `E2-GENERAL-LOSS-V1-B-SEED42-TRAIN8000`：`models/e2_general_loss_v1/b_seed42/history.csv`；checkpoint `models/e2_general_loss_v1/b_seed42/epoch_016.pth`。

## QXS-E2-GENERAL-LOSS-TRAIN8000-g1-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-G1-V1-G1-SEED42-TRAIN8000 | E2-G1 PA directional gradient (10), reconstruction (0.1) | training_complete | train@0 | 8000 | train_loss=0.0698, val_loss=0.0694 |

来源：

- `E2-G1-V1-G1-SEED42-TRAIN8000`：`models/e2_g1_v1/g1_seed42/history.csv`；checkpoint `models/e2_g1_v1/g1_seed42/epoch_016.pth`。

## QXS-E2-GENERAL-LOSS-TRAIN8000-s-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-GENERAL-LOSS-V1-S-SEED42-TRAIN8000 | E2 loss s: grad=10.0, structure=0.5 | training_complete | train@0 | 8000 | train_loss=0.9798, val_loss=0.9652 |

来源：

- `E2-GENERAL-LOSS-V1-S-SEED42-TRAIN8000`：`models/e2_general_loss_v1/s_seed42/history.csv`；checkpoint `models/e2_general_loss_v1/s_seed42/epoch_016.pth`。

## QXS-E2-GRADIENT-COORDINATION-V2-cceb3e0d4d0e

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-COORDINATION-V2-cceb3e0d4d0e-FrozenE2 | FrozenE2 | validation_complete | val@0 | 200 | EN=7.3289, MI=4.6065, FMI=0.7237, PSNR=13.8349, Qabf=0.8257, Nabf=0.0166, AG=18.5029, SF=43.9897, SD=52.6415, CC=0.5523, SCD=1.2330, SSIM=0.5302, MS_SSIM=0.5809, VIF=0.4080 |
| QXS-E2-GRADIENT-COORDINATION-V2-cceb3e0d4d0e-Max | Max | validation_complete | val@0 | 200 | EN=7.3406, MI=4.6963, FMI=0.7283, PSNR=13.7300, Qabf=0.8261, Nabf=0.0358, AG=18.8707, SF=44.8387, SD=53.6132, CC=0.5503, SCD=1.2007, SSIM=0.5292, MS_SSIM=0.5781, VIF=0.4102 |
| QXS-E2-GRADIENT-COORDINATION-V2-cceb3e0d4d0e-BoundedSAR | BoundedSAR | validation_complete | val@0 | 200 | EN=7.3301, MI=4.7012, FMI=0.6949, PSNR=13.7865, Qabf=0.8261, Nabf=0.0176, AG=18.4823, SF=43.9465, SD=52.7900, CC=0.5515, SCD=1.2231, SSIM=0.5307, MS_SSIM=0.5802, VIF=0.4126 |
| QXS-E2-GRADIENT-COORDINATION-V2-cceb3e0d4d0e-Coordinated | Coordinated | validation_complete | val@0 | 200 | EN=7.3225, MI=4.7100, FMI=0.7090, PSNR=13.8315, Qabf=0.8246, Nabf=0.0149, AG=18.3585, SF=43.7106, SD=52.7246, CC=0.5521, SCD=1.2508, SSIM=0.5329, MS_SSIM=0.5811, VIF=0.4138 |

来源：

- `QXS-E2-GRADIENT-COORDINATION-V2-cceb3e0d4d0e-FrozenE2`：`test_result/e2_gradient_coordination_v2/val200/FrozenE2/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-GRADIENT-COORDINATION-V2-cceb3e0d4d0e-Max`：`test_result/e2_gradient_coordination_v2/val200/Max/metrics.csv`；checkpoint `test_result/e2_gradient_ownership_v1/training/Max/checkpoint.pth`。
- `QXS-E2-GRADIENT-COORDINATION-V2-cceb3e0d4d0e-BoundedSAR`：`test_result/e2_gradient_coordination_v2/val200/BoundedSAR/metrics.csv`；checkpoint `test_result/e2_gradient_ownership_v1/training/BoundedSAR/checkpoint.pth`。
- `QXS-E2-GRADIENT-COORDINATION-V2-cceb3e0d4d0e-Coordinated`：`test_result/e2_gradient_coordination_v2/val200/Coordinated/metrics.csv`；checkpoint `test_result/e2_gradient_coordination_v2/training/checkpoint.pth`。

## QXS-E2-GRADIENT-COORDINATION-V2-cceb3e0d4d0e-TRAIN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-COORDINATION-V2-cceb3e0d4d0e-TRAIN | Coordinated | training_complete | train@0 | 1024 | loss=2.1263 |

来源：

- `QXS-E2-GRADIENT-COORDINATION-V2-cceb3e0d4d0e-TRAIN`：`test_result/e2_gradient_coordination_v2/training/run_metadata.json`；checkpoint `test_result/e2_gradient_coordination_v2/training/checkpoint.pth`。

## QXS-E2-GRADIENT-COORDINATION-V3-66cfe295adba

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-COORDINATION-V3-66cfe295adba-FrozenE2 | FrozenE2 | validation_complete | val@0 | 200 | EN=7.3289, MI=4.6065, FMI=0.7237, PSNR=13.8349, Qabf=0.8257, Nabf=0.0166, AG=18.5029, SF=43.9897, SD=52.6415, CC=0.5523, SCD=1.2330, SSIM=0.5302, MS_SSIM=0.5817, VIF=0.4080 |
| QXS-E2-GRADIENT-COORDINATION-V3-66cfe295adba-Max | Max | validation_complete | val@0 | 200 | EN=7.3406, MI=4.6963, FMI=0.7283, PSNR=13.7300, Qabf=0.8261, Nabf=0.0358, AG=18.8707, SF=44.8387, SD=53.6132, CC=0.5503, SCD=1.2007, SSIM=0.5292, MS_SSIM=0.5789, VIF=0.4102 |
| QXS-E2-GRADIENT-COORDINATION-V3-66cfe295adba-V2 | V2 | validation_complete | val@0 | 200 | EN=7.3225, MI=4.7100, FMI=0.7090, PSNR=13.8315, Qabf=0.8246, Nabf=0.0149, AG=18.3585, SF=43.7106, SD=52.7246, CC=0.5521, SCD=1.2508, SSIM=0.5329, MS_SSIM=0.5819, VIF=0.4138 |
| QXS-E2-GRADIENT-COORDINATION-V3-66cfe295adba-V3 | V3 | validation_complete | val@0 | 200 | EN=7.3266, MI=4.6954, FMI=0.6920, PSNR=13.7698, Qabf=0.8251, Nabf=0.0288, AG=18.6577, SF=44.4015, SD=53.2328, CC=0.5487, SCD=1.1388, SSIM=0.5303, MS_SSIM=0.5792, VIF=0.4107 |

来源：

- `QXS-E2-GRADIENT-COORDINATION-V3-66cfe295adba-FrozenE2`：`test_result/e2_gradient_coordination_v3/val200/FrozenE2/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-GRADIENT-COORDINATION-V3-66cfe295adba-Max`：`test_result/e2_gradient_coordination_v3/val200/Max/metrics.csv`；checkpoint `test_result/e2_gradient_ownership_v1/training/Max/checkpoint.pth`。
- `QXS-E2-GRADIENT-COORDINATION-V3-66cfe295adba-V2`：`test_result/e2_gradient_coordination_v3/val200/V2/metrics.csv`；checkpoint `test_result/e2_gradient_coordination_v2/training/checkpoint.pth`。
- `QXS-E2-GRADIENT-COORDINATION-V3-66cfe295adba-V3`：`test_result/e2_gradient_coordination_v3/val200/V3/metrics.csv`；checkpoint `test_result/e2_gradient_coordination_v3/training/checkpoint.pth`。

## QXS-E2-GRADIENT-COORDINATION-V3-66cfe295adba-TRAIN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-COORDINATION-V3-66cfe295adba-TRAIN | V3 | training_complete | train@0 | 1024 | loss=2.1253, global_clipped_update_fraction=1.0000 |

来源：

- `QXS-E2-GRADIENT-COORDINATION-V3-66cfe295adba-TRAIN`：`test_result/e2_gradient_coordination_v3/training/run_metadata.json`；checkpoint `test_result/e2_gradient_coordination_v3/training/checkpoint.pth`。

## QXS-E2-GRADIENT-COORDINATION-V3-AUDIT32-e58ebdaed22d

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-COORDINATION-V3-AUDIT32-e58ebdaed22d | V3 | diagnostic_fixed_subset | val@0 | 32 | shared_fusion=32.0000, decoder=32.0000 |

来源：

- `QXS-E2-GRADIENT-COORDINATION-V3-AUDIT32-e58ebdaed22d`：`test_result/e2_gradient_coordination_v3/audit32/decision.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-FrozenE2 | FrozenE2 | validation_complete | val@0 | 200 | EN=7.3289, MI=4.6065, FMI=0.7237, PSNR=13.8349, Qabf=0.8257, Nabf=0.0166, AG=18.5029, SF=43.9897, SD=52.6415, CC=0.5523, SCD=1.2330, SSIM=0.5302, MS_SSIM=0.5814, VIF=0.4080 |
| QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-Max | Max | validation_complete | val@0 | 200 | EN=7.3406, MI=4.6963, FMI=0.7283, PSNR=13.7300, Qabf=0.8261, Nabf=0.0358, AG=18.8707, SF=44.8387, SD=53.6132, CC=0.5503, SCD=1.2007, SSIM=0.5292, MS_SSIM=0.5785, VIF=0.4102 |
| QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-Balanced | Balanced | validation_complete | val@0 | 200 | EN=7.0530, MI=4.2189, FMI=0.3207, PSNR=13.6348, Qabf=0.5788, Nabf=0.0065, AG=11.5558, SF=30.5544, SD=41.9946, CC=0.5964, SCD=1.3124, SSIM=0.5237, MS_SSIM=0.5918, VIF=0.3167 |
| QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-BoundedSAR | BoundedSAR | validation_complete | val@0 | 200 | EN=7.3301, MI=4.7012, FMI=0.6949, PSNR=13.7865, Qabf=0.8261, Nabf=0.0176, AG=18.4823, SF=43.9465, SD=52.7900, CC=0.5515, SCD=1.2231, SSIM=0.5307, MS_SSIM=0.5808, VIF=0.4126 |

来源：

- `QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-FrozenE2`：`test_result/e2_gradient_ownership_v1/val200/FrozenE2/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-Max`：`test_result/e2_gradient_ownership_v1/val200/Max/metrics.csv`；checkpoint `test_result/e2_gradient_ownership_v1/training/Max/checkpoint.pth`。
- `QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-Balanced`：`test_result/e2_gradient_ownership_v1/val200/Balanced/metrics.csv`；checkpoint `test_result/e2_gradient_ownership_v1/training/Balanced/checkpoint.pth`。
- `QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-BoundedSAR`：`test_result/e2_gradient_ownership_v1/val200/BoundedSAR/metrics.csv`；checkpoint `test_result/e2_gradient_ownership_v1/training/BoundedSAR/checkpoint.pth`。

## QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-TRAIN-Balanced

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-TRAIN-Balanced | Balanced | training_complete | train@0 | 1024 | loss=3.7182, intensity=0.0286, gradient=0.3688, reconstruction=0.0165, sar_gradient_ownership=0.5000 |

来源：

- `QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-TRAIN-Balanced`：`test_result/e2_gradient_ownership_v1/training/Balanced/run_metadata.json`；checkpoint `test_result/e2_gradient_ownership_v1/training/Balanced/checkpoint.pth`。

## QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-TRAIN-BoundedSAR

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-TRAIN-BoundedSAR | BoundedSAR | training_complete | train@0 | 1024 | loss=2.1153, intensity=0.0881, gradient=0.2026, reconstruction=0.0118, sar_gradient_ownership=0.5604 |

来源：

- `QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-TRAIN-BoundedSAR`：`test_result/e2_gradient_ownership_v1/training/BoundedSAR/run_metadata.json`；checkpoint `test_result/e2_gradient_ownership_v1/training/BoundedSAR/checkpoint.pth`。

## QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-TRAIN-Max

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-TRAIN-Max | Max | training_complete | train@0 | 1024 | loss=0.8053, intensity=0.0983, gradient=0.0706, reconstruction=0.0117, sar_gradient_ownership=0.7471 |

来源：

- `QXS-E2-GRADIENT-OWNERSHIP-PILOT-V1-bded37edaa2b-TRAIN-Max`：`test_result/e2_gradient_ownership_v1/training/Max/run_metadata.json`；checkpoint `test_result/e2_gradient_ownership_v1/training/Max/checkpoint.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-G0_vs_G1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-G0_vs_G1-G0 | G0 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3744, MI=4.4860, FMI=0.7431, PSNR=13.4395, Qabf=0.8239, Nabf=0.0280, AG=18.8787, SF=44.5867, SD=54.4198, CC=0.5597, SCD=1.5089, SSIM=0.5287, MS_SSIM=0.5702, VIF=0.4118 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-G0_vs_G1-G1 | G1 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3738, MI=4.4414, FMI=0.7394, PSNR=13.4405, Qabf=0.8239, Nabf=0.0284, AG=18.8770, SF=44.5849, SD=54.4162, CC=0.5597, SCD=1.5061, SSIM=0.5287, MS_SSIM=0.5703, VIF=0.4101 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-G0_vs_G1-G0`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-G0_vs_G1-G1`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-G0_vs_G2

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-G0_vs_G2-G0 | G0 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3744, MI=4.4860, FMI=0.7431, PSNR=13.4395, Qabf=0.8239, Nabf=0.0280, AG=18.8787, SF=44.5867, SD=54.4198, CC=0.5597, SCD=1.5089, SSIM=0.5287, MS_SSIM=0.5702, VIF=0.4118 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-G0_vs_G2-G2 | G2 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3749, MI=4.4068, FMI=0.7328, PSNR=13.4431, Qabf=0.8238, Nabf=0.0290, AG=18.8779, SF=44.5714, SD=54.4070, CC=0.5599, SCD=1.5079, SSIM=0.5287, MS_SSIM=0.5705, VIF=0.4085 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-G0_vs_G2-G0`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-G0_vs_G2-G2`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-G0_vs_G3

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-G0_vs_G3-G0 | G0 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3744, MI=4.4860, FMI=0.7431, PSNR=13.4395, Qabf=0.8239, Nabf=0.0280, AG=18.8787, SF=44.5867, SD=54.4198, CC=0.5597, SCD=1.5089, SSIM=0.5287, MS_SSIM=0.5702, VIF=0.4118 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-G0_vs_G3-G3 | G3 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3741, MI=4.4098, FMI=0.7342, PSNR=13.4490, Qabf=0.8239, Nabf=0.0238, AG=18.8156, SF=44.4749, SD=54.3482, CC=0.5599, SCD=1.5095, SSIM=0.5290, MS_SSIM=0.5706, VIF=0.4084 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-G0_vs_G3-G0`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-G0_vs_G3-G3`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-L1_match_G1_vs_G1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-L1_match_G1_vs_G1-L1_match_G1 | L1_match_G1 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3742, MI=4.4853, FMI=0.7429, PSNR=13.4397, Qabf=0.8239, Nabf=0.0280, AG=18.8784, SF=44.5860, SD=54.4195, CC=0.5597, SCD=1.5095, SSIM=0.5287, MS_SSIM=0.5702, VIF=0.4118 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-L1_match_G1_vs_G1-G1 | G1 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3738, MI=4.4414, FMI=0.7394, PSNR=13.4405, Qabf=0.8239, Nabf=0.0284, AG=18.8770, SF=44.5849, SD=54.4162, CC=0.5597, SCD=1.5061, SSIM=0.5287, MS_SSIM=0.5703, VIF=0.4101 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-L1_match_G1_vs_G1-L1_match_G1`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-L1_match_G1_vs_G1-G1`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-L1_match_G2_vs_G2

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-L1_match_G2_vs_G2-L1_match_G2 | L1_match_G2 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3740, MI=4.4847, FMI=0.7426, PSNR=13.4399, Qabf=0.8239, Nabf=0.0279, AG=18.8779, SF=44.5850, SD=54.4189, CC=0.5597, SCD=1.5102, SSIM=0.5287, MS_SSIM=0.5702, VIF=0.4118 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-L1_match_G2_vs_G2-G2 | G2 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3749, MI=4.4068, FMI=0.7328, PSNR=13.4431, Qabf=0.8238, Nabf=0.0290, AG=18.8779, SF=44.5714, SD=54.4070, CC=0.5599, SCD=1.5079, SSIM=0.5287, MS_SSIM=0.5705, VIF=0.4085 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-L1_match_G2_vs_G2-L1_match_G2`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-L1_match_G2_vs_G2-G2`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-L1_match_G3_vs_G3

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-L1_match_G3_vs_G3-L1_match_G3 | L1_match_G3 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3740, MI=4.4848, FMI=0.7431, PSNR=13.4399, Qabf=0.8239, Nabf=0.0280, AG=18.8779, SF=44.5854, SD=54.4192, CC=0.5597, SCD=1.5106, SSIM=0.5287, MS_SSIM=0.5703, VIF=0.4118 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-L1_match_G3_vs_G3-G3 | G3 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3741, MI=4.4098, FMI=0.7342, PSNR=13.4490, Qabf=0.8239, Nabf=0.0238, AG=18.8156, SF=44.4749, SD=54.3482, CC=0.5599, SCD=1.5095, SSIM=0.5290, MS_SSIM=0.5706, VIF=0.4084 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-L1_match_G3_vs_G3-L1_match_G3`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-L1_match_G3_vs_G3-G3`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G0

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G0-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G0-G0 | G0 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3744, MI=4.4860, FMI=0.7431, PSNR=13.4395, Qabf=0.8239, Nabf=0.0280, AG=18.8787, SF=44.5867, SD=54.4198, CC=0.5597, SCD=1.5089, SSIM=0.5287, MS_SSIM=0.5702, VIF=0.4118 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G0-V2-H`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G0-G0`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G1-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G1-G1 | G1 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3738, MI=4.4414, FMI=0.7394, PSNR=13.4405, Qabf=0.8239, Nabf=0.0284, AG=18.8770, SF=44.5849, SD=54.4162, CC=0.5597, SCD=1.5061, SSIM=0.5287, MS_SSIM=0.5703, VIF=0.4101 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G1-V2-H`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G1-G1`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G2

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G2-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G2-G2 | G2 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3749, MI=4.4068, FMI=0.7328, PSNR=13.4431, Qabf=0.8238, Nabf=0.0290, AG=18.8779, SF=44.5714, SD=54.4070, CC=0.5599, SCD=1.5079, SSIM=0.5287, MS_SSIM=0.5705, VIF=0.4085 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G2-V2-H`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G2-G2`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G3

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G3-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G3-G3 | G3 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3741, MI=4.4098, FMI=0.7342, PSNR=13.4490, Qabf=0.8239, Nabf=0.0238, AG=18.8156, SF=44.4749, SD=54.3482, CC=0.5599, SCD=1.5095, SSIM=0.5290, MS_SSIM=0.5706, VIF=0.4084 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G3-V2-H`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_G3-G3`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_L1_match_G1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_L1_match_G1-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_L1_match_G1-L1_match_G1 | L1_match_G1 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3742, MI=4.4853, FMI=0.7429, PSNR=13.4397, Qabf=0.8239, Nabf=0.0280, AG=18.8784, SF=44.5860, SD=54.4195, CC=0.5597, SCD=1.5095, SSIM=0.5287, MS_SSIM=0.5702, VIF=0.4118 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_L1_match_G1-V2-H`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_L1_match_G1-L1_match_G1`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_L1_match_G2

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_L1_match_G2-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_L1_match_G2-L1_match_G2 | L1_match_G2 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3740, MI=4.4847, FMI=0.7426, PSNR=13.4399, Qabf=0.8239, Nabf=0.0279, AG=18.8779, SF=44.5850, SD=54.4189, CC=0.5597, SCD=1.5102, SSIM=0.5287, MS_SSIM=0.5702, VIF=0.4118 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_L1_match_G2-V2-H`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_L1_match_G2-L1_match_G2`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_L1_match_G3

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_L1_match_G3-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_L1_match_G3-L1_match_G3 | L1_match_G3 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3740, MI=4.4848, FMI=0.7431, PSNR=13.4399, Qabf=0.8239, Nabf=0.0280, AG=18.8779, SF=44.5854, SD=54.4192, CC=0.5597, SCD=1.5106, SSIM=0.5287, MS_SSIM=0.5703, VIF=0.4118 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_L1_match_G3-V2-H`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.005-V2-H_vs_L1_match_G3-L1_match_G3`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-G0_vs_G1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-G0_vs_G1-G0 | G0 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3872, MI=4.1714, FMI=0.7016, PSNR=13.4393, Qabf=0.8209, Nabf=0.0295, AG=19.0170, SF=44.8107, SD=54.4264, CC=0.5599, SCD=1.4154, SSIM=0.5256, MS_SSIM=0.5704, VIF=0.3921 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-G0_vs_G1-G1 | G1 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3867, MI=4.1187, FMI=0.6980, PSNR=13.4408, Qabf=0.8210, Nabf=0.0293, AG=19.0130, SF=44.8143, SD=54.4264, CC=0.5601, SCD=1.4208, SSIM=0.5255, MS_SSIM=0.5706, VIF=0.3900 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-G0_vs_G1-G0`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-G0_vs_G1-G1`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-G0_vs_G2

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-G0_vs_G2-G0 | G0 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3872, MI=4.1714, FMI=0.7016, PSNR=13.4393, Qabf=0.8209, Nabf=0.0295, AG=19.0170, SF=44.8107, SD=54.4264, CC=0.5599, SCD=1.4154, SSIM=0.5256, MS_SSIM=0.5704, VIF=0.3921 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-G0_vs_G2-G2 | G2 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3873, MI=4.0807, FMI=0.6922, PSNR=13.4450, Qabf=0.8210, Nabf=0.0298, AG=19.0119, SF=44.7991, SD=54.4151, CC=0.5603, SCD=1.4277, SSIM=0.5256, MS_SSIM=0.5708, VIF=0.3881 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-G0_vs_G2-G0`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-G0_vs_G2-G2`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-G0_vs_G3

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-G0_vs_G3-G0 | G0 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3872, MI=4.1714, FMI=0.7016, PSNR=13.4393, Qabf=0.8209, Nabf=0.0295, AG=19.0170, SF=44.8107, SD=54.4264, CC=0.5599, SCD=1.4154, SSIM=0.5256, MS_SSIM=0.5704, VIF=0.3921 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-G0_vs_G3-G3 | G3 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3863, MI=4.0835, FMI=0.6921, PSNR=13.4527, Qabf=0.8211, Nabf=0.0243, AG=18.9341, SF=44.6790, SD=54.3390, CC=0.5604, SCD=1.4286, SSIM=0.5260, MS_SSIM=0.5710, VIF=0.3881 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-G0_vs_G3-G0`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-G0_vs_G3-G3`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-L1_match_G1_vs_G1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-L1_match_G1_vs_G1-L1_match_G1 | L1_match_G1 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3867, MI=4.1699, FMI=0.7018, PSNR=13.4398, Qabf=0.8209, Nabf=0.0294, AG=19.0163, SF=44.8100, SD=54.4255, CC=0.5599, SCD=1.4168, SSIM=0.5256, MS_SSIM=0.5704, VIF=0.3922 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-L1_match_G1_vs_G1-G1 | G1 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3867, MI=4.1187, FMI=0.6980, PSNR=13.4408, Qabf=0.8210, Nabf=0.0293, AG=19.0130, SF=44.8143, SD=54.4264, CC=0.5601, SCD=1.4208, SSIM=0.5255, MS_SSIM=0.5706, VIF=0.3900 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-L1_match_G1_vs_G1-L1_match_G1`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-L1_match_G1_vs_G1-G1`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-L1_match_G2_vs_G2

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-L1_match_G2_vs_G2-L1_match_G2 | L1_match_G2 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3863, MI=4.1704, FMI=0.7014, PSNR=13.4403, Qabf=0.8209, Nabf=0.0294, AG=19.0154, SF=44.8086, SD=54.4236, CC=0.5600, SCD=1.4176, SSIM=0.5256, MS_SSIM=0.5705, VIF=0.3922 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-L1_match_G2_vs_G2-G2 | G2 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3873, MI=4.0807, FMI=0.6922, PSNR=13.4450, Qabf=0.8210, Nabf=0.0298, AG=19.0119, SF=44.7991, SD=54.4151, CC=0.5603, SCD=1.4277, SSIM=0.5256, MS_SSIM=0.5708, VIF=0.3881 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-L1_match_G2_vs_G2-L1_match_G2`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-L1_match_G2_vs_G2-G2`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-L1_match_G3_vs_G3

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-L1_match_G3_vs_G3-L1_match_G3 | L1_match_G3 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3861, MI=4.1698, FMI=0.7018, PSNR=13.4405, Qabf=0.8209, Nabf=0.0294, AG=19.0152, SF=44.8079, SD=54.4233, CC=0.5600, SCD=1.4184, SSIM=0.5256, MS_SSIM=0.5705, VIF=0.3922 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-L1_match_G3_vs_G3-G3 | G3 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3863, MI=4.0835, FMI=0.6921, PSNR=13.4527, Qabf=0.8211, Nabf=0.0243, AG=18.9341, SF=44.6790, SD=54.3390, CC=0.5604, SCD=1.4286, SSIM=0.5260, MS_SSIM=0.5710, VIF=0.3881 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-L1_match_G3_vs_G3-L1_match_G3`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-L1_match_G3_vs_G3-G3`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G0

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G0-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G0-G0 | G0 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3872, MI=4.1714, FMI=0.7016, PSNR=13.4393, Qabf=0.8209, Nabf=0.0295, AG=19.0170, SF=44.8107, SD=54.4264, CC=0.5599, SCD=1.4154, SSIM=0.5256, MS_SSIM=0.5704, VIF=0.3921 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G0-V2-H`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G0-G0`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G1-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G1-G1 | G1 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3867, MI=4.1187, FMI=0.6980, PSNR=13.4408, Qabf=0.8210, Nabf=0.0293, AG=19.0130, SF=44.8143, SD=54.4264, CC=0.5601, SCD=1.4208, SSIM=0.5255, MS_SSIM=0.5706, VIF=0.3900 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G1-V2-H`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G1-G1`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G2

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G2-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G2-G2 | G2 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3873, MI=4.0807, FMI=0.6922, PSNR=13.4450, Qabf=0.8210, Nabf=0.0298, AG=19.0119, SF=44.7991, SD=54.4151, CC=0.5603, SCD=1.4277, SSIM=0.5256, MS_SSIM=0.5708, VIF=0.3881 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G2-V2-H`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G2-G2`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G3

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G3-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G3-G3 | G3 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3863, MI=4.0835, FMI=0.6921, PSNR=13.4527, Qabf=0.8211, Nabf=0.0243, AG=18.9341, SF=44.6790, SD=54.3390, CC=0.5604, SCD=1.4286, SSIM=0.5260, MS_SSIM=0.5710, VIF=0.3881 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G3-V2-H`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_G3-G3`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_L1_match_G1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_L1_match_G1-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_L1_match_G1-L1_match_G1 | L1_match_G1 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3867, MI=4.1699, FMI=0.7018, PSNR=13.4398, Qabf=0.8209, Nabf=0.0294, AG=19.0163, SF=44.8100, SD=54.4255, CC=0.5599, SCD=1.4168, SSIM=0.5256, MS_SSIM=0.5704, VIF=0.3922 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_L1_match_G1-V2-H`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_L1_match_G1-L1_match_G1`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_L1_match_G2

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_L1_match_G2-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_L1_match_G2-L1_match_G2 | L1_match_G2 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3863, MI=4.1704, FMI=0.7014, PSNR=13.4403, Qabf=0.8209, Nabf=0.0294, AG=19.0154, SF=44.8086, SD=54.4236, CC=0.5600, SCD=1.4176, SSIM=0.5256, MS_SSIM=0.5705, VIF=0.3922 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_L1_match_G2-V2-H`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_L1_match_G2-L1_match_G2`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_L1_match_G3

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_L1_match_G3-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_L1_match_G3-L1_match_G3 | L1_match_G3 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3861, MI=4.1698, FMI=0.7018, PSNR=13.4405, Qabf=0.8209, Nabf=0.0294, AG=19.0152, SF=44.8079, SD=54.4233, CC=0.5600, SCD=1.4184, SSIM=0.5256, MS_SSIM=0.5705, VIF=0.3922 |

来源：

- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_L1_match_G3-V2-H`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-GRADIENT-TOLERANCE-3167A6B1A78A-rms_0.010-V2-H_vs_L1_match_G3-L1_match_G3`：`test_result/e2_gradient_tolerance_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-LWPD-E2-E16 | LWPD-E2-E16 | development_validation | val@200 | 200 | 0.9321 | 0.8835 | 0.0108 | 0.5299 | 0.5608 | 0.4832 |
| QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-E2-FT | E2-FT | development_validation | val@200 | 200 | 0.9224 | 0.8837 | 0.0249 | 0.5292 | 0.5596 | 0.4828 |
| QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-E2-G50 | E2-G50 | development_validation | val@200 | 200 | 0.9258 | 0.8842 | 0.0257 | 0.5281 | 0.5606 | 0.4774 |
| QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-E2-G20 | E2-G20 | development_validation | val@200 | 200 | 0.8319 | 0.8829 | 0.0195 | 0.5178 | 0.5668 | 0.4325 |
| QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R1 | R1 | development_validation | val@200 | 200 | 0.2641 | 0.1296 | 0.0000 | 0.5292 | 0.5583 | 0.5042 |
| QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R2 | R2 | development_validation | val@200 | 200 | 1.0251 | 0.8824 | 0.0000 | 0.5292 | 0.5583 | 0.5078 |
| QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R3 | R3 | development_validation | val@200 | 200 | 0.6074 | 0.8553 | 0.0000 | 0.5353 | 0.5995 | 0.3661 |
| QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R4 | R4 | development_validation | val@200 | 200 | 0.3543 | 0.4626 | 0.0000 | 0.5186 | 0.6213 | 0.2490 |
| QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R5 | R5 | development_validation | val@200 | 200 | 0.2020 | 0.1146 | 0.0000 | 0.5178 | 0.6296 | 0.1937 |
| QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R6 | R6 | development_validation | val@200 | 200 | 0.7873 | 0.8828 | 0.0002 | 0.5347 | 0.5788 | 0.4400 |
| QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R7 | R7 | development_validation | val@200 | 200 | 0.6554 | 0.8718 | 0.0001 | 0.5350 | 0.5938 | 0.3847 |
| QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R8 | R8 | development_validation | val@200 | 200 | 0.5343 | 0.8274 | 0.0001 | 0.5316 | 0.6057 | 0.3330 |
| QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R9 | R9 | development_validation | val@200 | 200 | 0.4525 | 0.6954 | 0.0001 | 0.5254 | 0.6146 | 0.2867 |
| QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R10 | R10 | development_validation | val@200 | 200 | 0.2744 | 0.2356 | 0.0000 | 0.5119 | 0.6257 | 0.2138 |

来源：

- `QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-LWPD-E2-E16`：`test_result/e2_iccr_screen_v1/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-E2-FT`：`test_result/e2_iccr_screen_v1/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-FT/epoch_001.pth`。
- `QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-E2-G50`：`test_result/e2_iccr_screen_v1/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G50/epoch_001.pth`。
- `QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-E2-G20`：`test_result/e2_iccr_screen_v1/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G20/epoch_001.pth`。
- `QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R1`：`test_result/e2_iccr_screen_v1/val200/offset200/registry_metrics.json`。
- `QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R2`：`test_result/e2_iccr_screen_v1/val200/offset200/registry_metrics.json`。
- `QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R3`：`test_result/e2_iccr_screen_v1/val200/offset200/registry_metrics.json`。
- `QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R4`：`test_result/e2_iccr_screen_v1/val200/offset200/registry_metrics.json`。
- `QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R5`：`test_result/e2_iccr_screen_v1/val200/offset200/registry_metrics.json`。
- `QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R6`：`test_result/e2_iccr_screen_v1/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R7`：`test_result/e2_iccr_screen_v1/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R8`：`test_result/e2_iccr_screen_v1/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R9`：`test_result/e2_iccr_screen_v1/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200-R10`：`test_result/e2_iccr_screen_v1/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。

## QXS-E2-INFORMATION-PATH-FIXED4-20261113

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-INFORMATION-PATH-FIXED4-20261113 | frozen_e2_information_path_v1 | diagnostic_fixed_subset | val@0 | 4 | mean_SSIM_O=0.2604, mean_SSIM_S=0.7998 |

来源：

- `QXS-E2-INFORMATION-PATH-FIXED4-20261113`：`test_result/e2_information_path_v1/fixed4_20261113/diagnosis.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.005-G0_vs_LAGF-A

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-G0_vs_LAGF-A-G0 | G0 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3678, MI=4.5060, FMI=0.7124, PSNR=13.4477, Qabf=0.8244, Nabf=0.0280, AG=18.7890, SF=44.4725, SD=54.3841, CC=0.5593, SCD=1.4919, SSIM=0.5294, MS_SSIM=0.5694, VIF=0.4159 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-G0_vs_LAGF-A-LAGF-A | LAGF-A | diagnostic_fixed_subset | val@0 | 32 | EN=7.3786, MI=4.3689, FMI=0.7177, PSNR=13.4439, Qabf=0.8239, Nabf=0.0323, AG=18.8408, SF=44.5301, SD=54.5083, CC=0.5606, SCD=1.5355, SSIM=0.5292, MS_SSIM=0.5702, VIF=0.4119 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-G0_vs_LAGF-A-G0`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-G0_vs_LAGF-A-LAGF-A`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.005-G0_vs_LAGF-B

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-G0_vs_LAGF-B-G0 | G0 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3678, MI=4.5060, FMI=0.7124, PSNR=13.4477, Qabf=0.8244, Nabf=0.0280, AG=18.7890, SF=44.4725, SD=54.3841, CC=0.5593, SCD=1.4919, SSIM=0.5294, MS_SSIM=0.5694, VIF=0.4159 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-G0_vs_LAGF-B-LAGF-B | LAGF-B | diagnostic_fixed_subset | val@0 | 32 | EN=7.3649, MI=4.4768, FMI=0.7253, PSNR=13.4465, Qabf=0.8240, Nabf=0.0277, AG=18.7780, SF=44.4629, SD=54.3371, CC=0.5593, SCD=1.4910, SSIM=0.5294, MS_SSIM=0.5696, VIF=0.4147 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-G0_vs_LAGF-B-G0`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-G0_vs_LAGF-B-LAGF-B`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.005-L1-match-A_vs_LAGF-A

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-L1-match-A_vs_LAGF-A-L1-match-A | L1-match-A | diagnostic_fixed_subset | val@0 | 32 | EN=7.3722, MI=4.4981, FMI=0.7210, PSNR=13.4429, Qabf=0.8244, Nabf=0.0282, AG=18.7917, SF=44.4747, SD=54.3995, CC=0.5590, SCD=1.4710, SSIM=0.5293, MS_SSIM=0.5689, VIF=0.4157 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-L1-match-A_vs_LAGF-A-LAGF-A | LAGF-A | diagnostic_fixed_subset | val@0 | 32 | EN=7.3786, MI=4.3689, FMI=0.7177, PSNR=13.4439, Qabf=0.8239, Nabf=0.0323, AG=18.8408, SF=44.5301, SD=54.5083, CC=0.5606, SCD=1.5355, SSIM=0.5292, MS_SSIM=0.5702, VIF=0.4119 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-L1-match-A_vs_LAGF-A-L1-match-A`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-L1-match-A_vs_LAGF-A-LAGF-A`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.005-L1-match-B_vs_LAGF-B

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-L1-match-B_vs_LAGF-B-L1-match-B | L1-match-B | diagnostic_fixed_subset | val@0 | 32 | EN=7.3705, MI=4.5010, FMI=0.7204, PSNR=13.4447, Qabf=0.8244, Nabf=0.0281, AG=18.7907, SF=44.4737, SD=54.3956, CC=0.5591, SCD=1.4795, SSIM=0.5293, MS_SSIM=0.5692, VIF=0.4158 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-L1-match-B_vs_LAGF-B-LAGF-B | LAGF-B | diagnostic_fixed_subset | val@0 | 32 | EN=7.3649, MI=4.4768, FMI=0.7253, PSNR=13.4465, Qabf=0.8240, Nabf=0.0277, AG=18.7780, SF=44.4629, SD=54.3371, CC=0.5593, SCD=1.4910, SSIM=0.5294, MS_SSIM=0.5696, VIF=0.4147 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-L1-match-B_vs_LAGF-B-L1-match-B`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-L1-match-B_vs_LAGF-B-LAGF-B`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.005-LAGF-A_vs_LAGF-B

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-LAGF-A_vs_LAGF-B-LAGF-A | LAGF-A | diagnostic_fixed_subset | val@0 | 32 | EN=7.3786, MI=4.3689, FMI=0.7177, PSNR=13.4439, Qabf=0.8239, Nabf=0.0323, AG=18.8408, SF=44.5301, SD=54.5083, CC=0.5606, SCD=1.5355, SSIM=0.5292, MS_SSIM=0.5702, VIF=0.4119 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-LAGF-A_vs_LAGF-B-LAGF-B | LAGF-B | diagnostic_fixed_subset | val@0 | 32 | EN=7.3649, MI=4.4768, FMI=0.7253, PSNR=13.4465, Qabf=0.8240, Nabf=0.0277, AG=18.7780, SF=44.4629, SD=54.3371, CC=0.5593, SCD=1.4910, SSIM=0.5294, MS_SSIM=0.5696, VIF=0.4147 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-LAGF-A_vs_LAGF-B-LAGF-A`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-LAGF-A_vs_LAGF-B-LAGF-B`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_G0

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_G0-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_G0-G0 | G0 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3678, MI=4.5060, FMI=0.7124, PSNR=13.4477, Qabf=0.8244, Nabf=0.0280, AG=18.7890, SF=44.4725, SD=54.3841, CC=0.5593, SCD=1.4919, SSIM=0.5294, MS_SSIM=0.5694, VIF=0.4159 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_G0-V2-H`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_G0-G0`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_L1-match-A

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_L1-match-A-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_L1-match-A-L1-match-A | L1-match-A | diagnostic_fixed_subset | val@0 | 32 | EN=7.3722, MI=4.4981, FMI=0.7210, PSNR=13.4429, Qabf=0.8244, Nabf=0.0282, AG=18.7917, SF=44.4747, SD=54.3995, CC=0.5590, SCD=1.4710, SSIM=0.5293, MS_SSIM=0.5689, VIF=0.4157 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_L1-match-A-V2-H`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_L1-match-A-L1-match-A`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_L1-match-B

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_L1-match-B-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_L1-match-B-L1-match-B | L1-match-B | diagnostic_fixed_subset | val@0 | 32 | EN=7.3705, MI=4.5010, FMI=0.7204, PSNR=13.4447, Qabf=0.8244, Nabf=0.0281, AG=18.7907, SF=44.4737, SD=54.3956, CC=0.5591, SCD=1.4795, SSIM=0.5293, MS_SSIM=0.5692, VIF=0.4158 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_L1-match-B-V2-H`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_L1-match-B-L1-match-B`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_LAGF-A

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_LAGF-A-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_LAGF-A-LAGF-A | LAGF-A | diagnostic_fixed_subset | val@0 | 32 | EN=7.3786, MI=4.3689, FMI=0.7177, PSNR=13.4439, Qabf=0.8239, Nabf=0.0323, AG=18.8408, SF=44.5301, SD=54.5083, CC=0.5606, SCD=1.5355, SSIM=0.5292, MS_SSIM=0.5702, VIF=0.4119 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_LAGF-A-V2-H`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_LAGF-A-LAGF-A`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_LAGF-B

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_LAGF-B-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_LAGF-B-LAGF-B | LAGF-B | diagnostic_fixed_subset | val@0 | 32 | EN=7.3649, MI=4.4768, FMI=0.7253, PSNR=13.4465, Qabf=0.8240, Nabf=0.0277, AG=18.7780, SF=44.4629, SD=54.3371, CC=0.5593, SCD=1.4910, SSIM=0.5294, MS_SSIM=0.5696, VIF=0.4147 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_LAGF-B-V2-H`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.005-V2-H_vs_LAGF-B-LAGF-B`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.010-G0_vs_LAGF-A

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-G0_vs_LAGF-A-G0 | G0 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3684, MI=4.2851, FMI=0.7021, PSNR=13.4607, Qabf=0.8244, Nabf=0.0280, AG=18.7965, SF=44.4578, SD=54.3115, CC=0.5597, SCD=1.4400, SSIM=0.5284, MS_SSIM=0.5688, VIF=0.4103 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-G0_vs_LAGF-A-LAGF-A | LAGF-A | diagnostic_fixed_subset | val@0 | 32 | EN=7.3914, MI=4.0841, FMI=0.7182, PSNR=13.4611, Qabf=0.8230, Nabf=0.0336, AG=18.8880, SF=44.5608, SD=54.5207, CC=0.5627, SCD=1.5219, SSIM=0.5278, MS_SSIM=0.5705, VIF=0.4024 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-G0_vs_LAGF-A-G0`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-G0_vs_LAGF-A-LAGF-A`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.010-G0_vs_LAGF-B

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-G0_vs_LAGF-B-G0 | G0 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3684, MI=4.2851, FMI=0.7021, PSNR=13.4607, Qabf=0.8244, Nabf=0.0280, AG=18.7965, SF=44.4578, SD=54.3115, CC=0.5597, SCD=1.4400, SSIM=0.5284, MS_SSIM=0.5688, VIF=0.4103 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-G0_vs_LAGF-B-LAGF-B | LAGF-B | diagnostic_fixed_subset | val@0 | 32 | EN=7.3635, MI=4.2341, FMI=0.7020, PSNR=13.4582, Qabf=0.8236, Nabf=0.0274, AG=18.7788, SF=44.4427, SD=54.2298, CC=0.5596, SCD=1.4323, SSIM=0.5283, MS_SSIM=0.5692, VIF=0.4077 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-G0_vs_LAGF-B-G0`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-G0_vs_LAGF-B-LAGF-B`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.010-L1-match-A_vs_LAGF-A

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-L1-match-A_vs_LAGF-A-L1-match-A | L1-match-A | diagnostic_fixed_subset | val@0 | 32 | EN=7.3776, MI=4.2439, FMI=0.7189, PSNR=13.4530, Qabf=0.8243, Nabf=0.0284, AG=18.8035, SF=44.4628, SD=54.3517, CC=0.5592, SCD=1.3995, SSIM=0.5281, MS_SSIM=0.5677, VIF=0.4087 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-L1-match-A_vs_LAGF-A-LAGF-A | LAGF-A | diagnostic_fixed_subset | val@0 | 32 | EN=7.3914, MI=4.0841, FMI=0.7182, PSNR=13.4611, Qabf=0.8230, Nabf=0.0336, AG=18.8880, SF=44.5608, SD=54.5207, CC=0.5627, SCD=1.5219, SSIM=0.5278, MS_SSIM=0.5705, VIF=0.4024 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-L1-match-A_vs_LAGF-A-L1-match-A`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-L1-match-A_vs_LAGF-A-LAGF-A`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.010-L1-match-B_vs_LAGF-B

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-L1-match-B_vs_LAGF-B-L1-match-B | L1-match-B | diagnostic_fixed_subset | val@0 | 32 | EN=7.3741, MI=4.2632, FMI=0.7101, PSNR=13.4558, Qabf=0.8243, Nabf=0.0282, AG=18.8005, SF=44.4600, SD=54.3385, CC=0.5594, SCD=1.4143, SSIM=0.5282, MS_SSIM=0.5682, VIF=0.4094 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-L1-match-B_vs_LAGF-B-LAGF-B | LAGF-B | diagnostic_fixed_subset | val@0 | 32 | EN=7.3635, MI=4.2341, FMI=0.7020, PSNR=13.4582, Qabf=0.8236, Nabf=0.0274, AG=18.7788, SF=44.4427, SD=54.2298, CC=0.5596, SCD=1.4323, SSIM=0.5283, MS_SSIM=0.5692, VIF=0.4077 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-L1-match-B_vs_LAGF-B-L1-match-B`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-L1-match-B_vs_LAGF-B-LAGF-B`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.010-LAGF-A_vs_LAGF-B

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-LAGF-A_vs_LAGF-B-LAGF-A | LAGF-A | diagnostic_fixed_subset | val@0 | 32 | EN=7.3914, MI=4.0841, FMI=0.7182, PSNR=13.4611, Qabf=0.8230, Nabf=0.0336, AG=18.8880, SF=44.5608, SD=54.5207, CC=0.5627, SCD=1.5219, SSIM=0.5278, MS_SSIM=0.5705, VIF=0.4024 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-LAGF-A_vs_LAGF-B-LAGF-B | LAGF-B | diagnostic_fixed_subset | val@0 | 32 | EN=7.3635, MI=4.2341, FMI=0.7020, PSNR=13.4582, Qabf=0.8236, Nabf=0.0274, AG=18.7788, SF=44.4427, SD=54.2298, CC=0.5596, SCD=1.4323, SSIM=0.5283, MS_SSIM=0.5692, VIF=0.4077 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-LAGF-A_vs_LAGF-B-LAGF-A`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-LAGF-A_vs_LAGF-B-LAGF-B`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_G0

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_G0-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_G0-G0 | G0 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3684, MI=4.2851, FMI=0.7021, PSNR=13.4607, Qabf=0.8244, Nabf=0.0280, AG=18.7965, SF=44.4578, SD=54.3115, CC=0.5597, SCD=1.4400, SSIM=0.5284, MS_SSIM=0.5688, VIF=0.4103 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_G0-V2-H`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_G0-G0`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_L1-match-A

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_L1-match-A-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_L1-match-A-L1-match-A | L1-match-A | diagnostic_fixed_subset | val@0 | 32 | EN=7.3776, MI=4.2439, FMI=0.7189, PSNR=13.4530, Qabf=0.8243, Nabf=0.0284, AG=18.8035, SF=44.4628, SD=54.3517, CC=0.5592, SCD=1.3995, SSIM=0.5281, MS_SSIM=0.5677, VIF=0.4087 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_L1-match-A-V2-H`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_L1-match-A-L1-match-A`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_L1-match-B

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_L1-match-B-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_L1-match-B-L1-match-B | L1-match-B | diagnostic_fixed_subset | val@0 | 32 | EN=7.3741, MI=4.2632, FMI=0.7101, PSNR=13.4558, Qabf=0.8243, Nabf=0.0282, AG=18.8005, SF=44.4600, SD=54.3385, CC=0.5594, SCD=1.4143, SSIM=0.5282, MS_SSIM=0.5682, VIF=0.4094 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_L1-match-B-V2-H`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_L1-match-B-L1-match-B`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_LAGF-A

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_LAGF-A-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_LAGF-A-LAGF-A | LAGF-A | diagnostic_fixed_subset | val@0 | 32 | EN=7.3914, MI=4.0841, FMI=0.7182, PSNR=13.4611, Qabf=0.8230, Nabf=0.0336, AG=18.8880, SF=44.5608, SD=54.5207, CC=0.5627, SCD=1.5219, SSIM=0.5278, MS_SSIM=0.5705, VIF=0.4024 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_LAGF-A-V2-H`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_LAGF-A-LAGF-A`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_LAGF-B

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_LAGF-B-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_LAGF-B-LAGF-B | LAGF-B | diagnostic_fixed_subset | val@0 | 32 | EN=7.3635, MI=4.2341, FMI=0.7020, PSNR=13.4582, Qabf=0.8236, Nabf=0.0274, AG=18.7788, SF=44.4427, SD=54.2298, CC=0.5596, SCD=1.4323, SSIM=0.5283, MS_SSIM=0.5692, VIF=0.4077 |

来源：

- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_LAGF-B-V2-H`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-LAGF-0B6DC483772C-rms_0.010-V2-H_vs_LAGF-B-LAGF-B`：`test_result/e2_lagf_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-LOCAL-CORRECTION-BRIGHTNESS-CONTROL-V1-SCENE4880-B

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LOCAL-CORRECTION-BRIGHTNESS-CONTROL-V1-SCENE4880-B | Candidate envelope vs matched constant signed brightness step | diagnostic_single_scene | val@17 | 1 | target_initial_hits=0.0000, target_candidate_envelope_hits=16.0000, target_constant_step_hits=17.0000, parallel_negative_initial_hits=8.0000, parallel_negative_candidate_envelope_hits=22.0000, parallel_negative_constant_step_hits=22.0000 |

来源：

- `QXS-E2-LOCAL-CORRECTION-BRIGHTNESS-CONTROL-V1-SCENE4880-B`：`test_result/e2_correction_brightness_control_v1/scene4880_B/summary.json`；checkpoint `models/e2_local_correction_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-LOCAL-CORRECTION-CANDIDATES-V1-SCENE4880-B

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LOCAL-CORRECTION-CANDIDATES-V1-SCENE4880-B | Frozen local correction candidate readout and convex envelope | diagnostic_single_scene | val@17 | 1 | samples=22.0000, envelope_possible=18.0000, envelope_longest=13.0000, archived_png_mismatches=0.0000 |

来源：

- `QXS-E2-LOCAL-CORRECTION-CANDIDATES-V1-SCENE4880-B`：`test_result/e2_correction_candidate_diagnosis_v1/scene4880_B/summary.json`；checkpoint `models/e2_local_correction_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-LOCAL-CORRECTION-PILOT-V1-TRAIN1024

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-LOCAL-CORRECTION-PILOT-V1-SEED42-TRAIN1024 | 光学 Base E2＋初融图引导的源别局部修正 | training_complete | train@0 | 1024 | train_loss=1.0804, val_loss=1.0993 |

来源：

- `E2-LOCAL-CORRECTION-PILOT-V1-SEED42-TRAIN1024`：`models/e2_local_correction_pilot_v1/seed42/history.csv`；checkpoint `models/e2_local_correction_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-LOCAL-CORRECTION-PILOT-V2-TRAIN1024

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-LOCAL-CORRECTION-PILOT-V2-SEED42-TRAIN1024 | E2＋源别候选直接监督 V2 | training_complete | train@0 | 1024 | train_loss=1.0717, val_loss=1.0573 |

来源：

- `E2-LOCAL-CORRECTION-PILOT-V2-SEED42-TRAIN1024`：`models/e2_local_correction_pilot_v2/seed42/history.csv`；checkpoint `models/e2_local_correction_pilot_v2/seed42/epoch_016.pth`。

## QXS-E2-LOCAL-CORRECTION-PILOT-V3-TRAIN1024

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-LOCAL-CORRECTION-PILOT-V3-SEED42-TRAIN1024 | E2＋两读出共享的局部冲突 Sobel 监督 | training_complete | train@0 | 1024 | train_loss=0.7999, val_loss=0.7732 |

来源：

- `E2-LOCAL-CORRECTION-PILOT-V3-SEED42-TRAIN1024`：`models/e2_local_correction_pilot_v3/seed42/history.csv`；checkpoint `models/e2_local_correction_pilot_v3/seed42/epoch_016.pth`。

## QXS-E2-LOCAL-CORRECTION-V1-VAL64-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-LOCAL-CORRECTION-V1-VAL64-REFERENCE-FMI-e2 | Scratch optical Base anchored LWPD E2, matched original-loss pilot | development_validation | val@0 | 64 | 0.6306 | 0.7890 | 0.0319 | 0.5293 | 0.5870 | 0.3353 |
| QXS-E2-LOCAL-CORRECTION-V1-VAL64-REFERENCE-FMI-candidate | 光学 Base E2＋初融图引导的源别局部修正 | development_validation | val@0 | 64 | 0.6521 | 0.7844 | 0.0369 | 0.5287 | 0.5885 | 0.3316 |

来源：

- `QXS-E2-LOCAL-CORRECTION-V1-VAL64-REFERENCE-FMI-e2`：`test_result/e2_local_correction_pilot_v1/val64/seed42/e2/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-LOCAL-CORRECTION-V1-VAL64-REFERENCE-FMI-candidate`：`test_result/e2_local_correction_pilot_v1/val64/seed42/candidate/metrics.csv`；checkpoint `models/e2_local_correction_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-LOCAL-CORRECTION-V2-TRANSITION-4880B-V1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LOCAL-CORRECTION-V2-TRANSITION-4880B-V1 | Frozen E2 correction V2 epoch-end transition and opposite signed-step losses | diagnostic_single_scene | val@17 | 1 | sampled_epochs=5.0000, coarse_first_negative_epoch=6.0000, final_first_negative_epoch=7.0000, support_pixels=1003.0000 |

来源：

- `QXS-E2-LOCAL-CORRECTION-V2-TRANSITION-4880B-V1`：`test_result/e2_local_correction_v2_polarity_transition/scene4880_B_v1/summary.json`；checkpoint `models/e2_local_correction_pilot_v2/seed42/epoch_006.pth`。

## QXS-E2-LOCAL-CORRECTION-V2-VAL64-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-LOCAL-CORRECTION-V2-VAL64-REFERENCE-FMI-e2 | Scratch optical Base anchored LWPD E2, matched original-loss pilot | development_validation | val@0 | 64 | 0.6306 | 0.7890 | 0.0319 | 0.5293 | 0.5894 | 0.3353 |
| QXS-E2-LOCAL-CORRECTION-V2-VAL64-REFERENCE-FMI-candidate | E2＋源别候选直接监督 V2 | development_validation | val@0 | 64 | 0.6308 | 0.7891 | 0.0316 | 0.5305 | 0.5912 | 0.3351 |

来源：

- `QXS-E2-LOCAL-CORRECTION-V2-VAL64-REFERENCE-FMI-e2`：`test_result/e2_local_correction_pilot_v2/val64/seed42/e2/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-LOCAL-CORRECTION-V2-VAL64-REFERENCE-FMI-candidate`：`test_result/e2_local_correction_pilot_v2/val64/seed42/candidate/metrics.csv`；checkpoint `models/e2_local_correction_pilot_v2/seed42/epoch_016.pth`。

## QXS-E2-LOCAL-CORRECTION-V3-FROZEN-SCREEN-4880-B

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LOCAL-CORRECTION-V3-FROZEN-SCREEN-4880-B | Fixed V3 source conflict mask on frozen V2 epoch-end outputs | diagnostic_single_scene | val@17 | 1 | epochs=4.0000, optical_preferred=0.0000, global_conflict_fraction=0.3024, target_mask_fraction=0.6760, pressure_coverage_epoch5=0.7666 |

来源：

- `QXS-E2-LOCAL-CORRECTION-V3-FROZEN-SCREEN-4880-B`：`test_result/e2_local_correction_v3_screen_v1/scene4880_B/summary.json`；checkpoint `models/e2_local_correction_pilot_v2/seed42/epoch_005.pth`。

## QXS-E2-LOCAL-CORRECTION-V3-VAL64-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-LOCAL-CORRECTION-V3-VAL64-REFERENCE-FMI-e2 | Scratch optical Base anchored LWPD E2, matched original-loss pilot | development_validation | val@0 | 64 | 0.6306 | 0.7890 | 0.0319 | 0.5293 | 0.5870 | 0.3353 |
| QXS-E2-LOCAL-CORRECTION-V3-VAL64-REFERENCE-FMI-candidate | E2＋两读出共享的局部冲突 Sobel 监督 | development_validation | val@0 | 64 | 0.6270 | 0.7820 | 0.0341 | 0.5310 | 0.5911 | 0.3286 |

来源：

- `QXS-E2-LOCAL-CORRECTION-V3-VAL64-REFERENCE-FMI-e2`：`test_result/e2_local_correction_pilot_v3/val64/seed42/e2/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-LOCAL-CORRECTION-V3-VAL64-REFERENCE-FMI-candidate`：`test_result/e2_local_correction_pilot_v3/val64/seed42/candidate/metrics.csv`；checkpoint `models/e2_local_correction_pilot_v3/seed42/epoch_016.pth`。

## QXS-E2-LOCAL-CORRECTION-V3-VAL936-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-LOCAL-CORRECTION-V3-VAL936-REFERENCE-FMI-e2 | Scratch optical Base anchored LWPD E2, matched original-loss pilot | development_validation | val@0 | 936 | 0.6139 | 0.7867 | 0.0321 | 0.5284 | 0.5945 | 0.3339 |
| QXS-E2-LOCAL-CORRECTION-V3-VAL936-REFERENCE-FMI-candidate | E2＋两读出共享的局部冲突 Sobel 监督 | development_validation | val@0 | 936 | 0.6217 | 0.7794 | 0.0341 | 0.5303 | 0.5995 | 0.3272 |

来源：

- `QXS-E2-LOCAL-CORRECTION-V3-VAL936-REFERENCE-FMI-e2`：`test_result/e2_local_correction_pilot_v3/val936/seed42/e2/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-LOCAL-CORRECTION-V3-VAL936-REFERENCE-FMI-candidate`：`test_result/e2_local_correction_pilot_v3/val936/seed42/candidate/metrics.csv`；checkpoint `models/e2_local_correction_pilot_v3/seed42/epoch_016.pth`。

## QXS-E2-LOCAL-CORRESPONDENCE-FULL-V1-SEED42-VAL1000-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-LOCAL-CORRESPONDENCE-FULL-V1-SEED42-VAL1000-REFERENCE-FMI-e2 | E2 光学 Base（已有） | development_validation | val@0 | 1000 | 0.6888 | 0.8158 | 0.0189 | 0.5280 | 0.5864 | 0.3933 |
| QXS-E2-LOCAL-CORRESPONDENCE-FULL-V1-SEED42-VAL1000-REFERENCE-FMI-candidate | 光学 Base E2＋可拒配的局部 Detail 交换 | development_validation | val@0 | 1000 | 0.6922 | 0.8169 | 0.0257 | 0.5275 | 0.5862 | 0.3924 |

来源：

- `QXS-E2-LOCAL-CORRESPONDENCE-FULL-V1-SEED42-VAL1000-REFERENCE-FMI-e2`：`test_result/e2_local_correspondence_full_v1/val1000/seed42/e2/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-LOCAL-CORRESPONDENCE-FULL-V1-SEED42-VAL1000-REFERENCE-FMI-candidate`：`test_result/e2_local_correspondence_full_v1/val1000/seed42/candidate/metrics.csv`；checkpoint `models/e2_local_correspondence_full_v1/seed42/epoch_016.pth`。

## QXS-E2-LOCAL-CORRESPONDENCE-FULL-V1-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-LOCAL-CORRESPONDENCE-FULL-V1-SEED42-TRAIN8000 | 光学 Base E2＋可拒配的局部 Detail 交换 | training_complete | train@0 | 8000 | train_loss=0.7509, val_loss=0.7386 |

来源：

- `E2-LOCAL-CORRESPONDENCE-FULL-V1-SEED42-TRAIN8000`：`models/e2_local_correspondence_full_v1/seed42/history.csv`；checkpoint `models/e2_local_correspondence_full_v1/seed42/epoch_016.pth`。

## QXS-E2-LOCAL-CORRESPONDENCE-PILOT-V1-VAL936-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-LOCAL-CORRESPONDENCE-PILOT-V1-VAL936-REFERENCE-FMI-e2 | Archived optical Base E2 pilot | development_validation | val@0 | 936 | 0.6139 | 0.7867 | 0.0321 | 0.5284 | 0.5957 | 0.3339 |
| QXS-E2-LOCAL-CORRESPONDENCE-PILOT-V1-VAL936-REFERENCE-FMI-candidate | E2 with local Detail correspondence exchange | development_validation | val@0 | 936 | 0.6363 | 0.7903 | 0.0278 | 0.5317 | 0.5938 | 0.3404 |

来源：

- `QXS-E2-LOCAL-CORRESPONDENCE-PILOT-V1-VAL936-REFERENCE-FMI-e2`：`test_result/e2_local_correspondence_val936_v1/seed42/comparison_vs_e2/e2/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-LOCAL-CORRESPONDENCE-PILOT-V1-VAL936-REFERENCE-FMI-candidate`：`test_result/e2_local_correspondence_val936_v1/seed42/comparison_vs_e2/candidate/metrics.csv`；checkpoint `models/e2_scratch_local_correspondence_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-LOCAL-CORRESPONDENCE-V1-SEED42-VAL64-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-LOCAL-CORRESPONDENCE-V1-SEED42-VAL64-REFERENCE-FMI-candidate | 光学 Base E2 + 可拒配的局部 Detail 交换 | development_validation | val@0 | 64 | 0.6631 | 0.7928 | 0.0281 | 0.5321 | 0.5881 | 0.3419 |

来源：

- `QXS-E2-LOCAL-CORRESPONDENCE-V1-SEED42-VAL64-REFERENCE-FMI-candidate`：`test_result/e2_scratch_local_correspondence_pilot_v1/val64/seed42/candidate/metrics.csv`；checkpoint `models/e2_scratch_local_correspondence_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-LOCAL-SUPERVISION-024B14312056

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LOCAL-SUPERVISION-024B14312056 | Equal-budget ranking under local replacement supervision | diagnostic_fixed_subset | val@0 | 3 | probes=3.0000, primary_matched=3.0000, restored_wins=3.0000, sar_matched=3.0000, sar_retention_wins=3.0000 |

来源：

- `QXS-E2-LOCAL-SUPERVISION-024B14312056`：`test_result/e2_local_supervision_v1/missing/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-LOCAL-SUPERVISION-D46503C73C01

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-LOCAL-SUPERVISION-D46503C73C01 | Equal-budget ranking under local replacement supervision | diagnostic_fixed_subset | val@0 | 1 | probes=1.0000, primary_matched=1.0000, restored_wins=1.0000, sar_matched=1.0000, sar_retention_wins=1.0000 |

来源：

- `QXS-E2-LOCAL-SUPERVISION-D46503C73C01`：`test_result/e2_local_supervision_v1/smoke_4880_B/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-MATCHED-NO-PAC-V1-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-MATCHED-NO-PAC-V1-SEED42-TRAIN8000 | E2 matched continuation; PAC frozen with exactly zero output | training_complete | train@0 | 8000 | train_loss=0.7070, val_loss=0.6974 |

来源：

- `E2-MATCHED-NO-PAC-V1-SEED42-TRAIN8000`：`models/e2_matched_no_pac_v1/seed42/history.csv`；checkpoint `models/e2_matched_no_pac_v1/seed42/epoch_012.pth`。

## QXS-E2-MAX-SAR-NORM-CAP-V1-509da116159f

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-MAX-SAR-NORM-CAP-V1-509da116159f-FrozenE2 | FrozenE2 | validation_complete | val@0 | 200 | EN=7.3289, MI=4.6065, FMI=0.7237, PSNR=13.8349, Qabf=0.8257, Nabf=0.0166, AG=18.5029, SF=43.9897, SD=52.6415, CC=0.5523, SCD=1.2330, SSIM=0.5302, MS_SSIM=0.5805, VIF=0.4080 |
| QXS-E2-MAX-SAR-NORM-CAP-V1-509da116159f-Max | Max | validation_complete | val@0 | 200 | EN=7.3406, MI=4.6963, FMI=0.7283, PSNR=13.7300, Qabf=0.8261, Nabf=0.0358, AG=18.8707, SF=44.8387, SD=53.6132, CC=0.5503, SCD=1.2007, SSIM=0.5292, MS_SSIM=0.5778, VIF=0.4102 |
| QXS-E2-MAX-SAR-NORM-CAP-V1-509da116159f-Max-SARCap | Max-SARCap | validation_complete | val@0 | 200 | EN=7.3387, MI=4.5805, FMI=0.7095, PSNR=13.8058, Qabf=0.8257, Nabf=0.0343, AG=18.8838, SF=44.7565, SD=53.2690, CC=0.5522, SCD=1.2167, SSIM=0.5263, MS_SSIM=0.5795, VIF=0.4059 |

来源：

- `QXS-E2-MAX-SAR-NORM-CAP-V1-509da116159f-FrozenE2`：`test_result/e2_max_sar_norm_cap_v1/val200/FrozenE2/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-MAX-SAR-NORM-CAP-V1-509da116159f-Max`：`test_result/e2_max_sar_norm_cap_v1/val200/Max/metrics.csv`；checkpoint `test_result/e2_gradient_ownership_v1/training/Max/checkpoint.pth`。
- `QXS-E2-MAX-SAR-NORM-CAP-V1-509da116159f-Max-SARCap`：`test_result/e2_max_sar_norm_cap_v1/val200/Max-SARCap/metrics.csv`；checkpoint `test_result/e2_max_sar_norm_cap_v1/training/checkpoint.pth`。

## QXS-E2-MAX-SAR-NORM-CAP-V1-509da116159f-TRAIN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-MAX-SAR-NORM-CAP-V1-509da116159f-TRAIN | Max-SARCap | training_complete | train@0 | 1024 | loss=0.8098, global_clipped_update_fraction=1.0000, shared_fusion_cap_fraction=0.0078, decoder_cap_fraction=0.0078 |

来源：

- `QXS-E2-MAX-SAR-NORM-CAP-V1-509da116159f-TRAIN`：`test_result/e2_max_sar_norm_cap_v1/training/run_metadata.json`；checkpoint `test_result/e2_max_sar_norm_cap_v1/training/checkpoint.pth`。

## QXS-E2-MAX-SAR-NORM-CAP-V1-CALIBRATION-e479cd01f3de

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-MAX-SAR-NORM-CAP-V1-CALIBRATION-e479cd01f3de | Max-SARCap | diagnostic_fixed_subset | train@0 | 32 | shared_fusion=19.4199, decoder=13.7825 |

来源：

- `QXS-E2-MAX-SAR-NORM-CAP-V1-CALIBRATION-e479cd01f3de`：`test_result/e2_max_sar_norm_cap_v1/calibration/thresholds.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-LWPD-E2-E16 | LWPD-E2-E16 | development_validation | val@0 | 200 | 0.7463 | 0.8248 | 0.0183 | 0.5308 | 0.5814 | 0.4167 |
| QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-E2-FT | E2-FT | development_validation | val@0 | 200 | 0.7432 | 0.8253 | 0.0309 | 0.5302 | 0.5802 | 0.4177 |
| QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-E2-G50 | E2-G50 | development_validation | val@0 | 200 | 0.7292 | 0.8249 | 0.0320 | 0.5288 | 0.5797 | 0.4136 |
| QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-E2-G20 | E2-G20 | development_validation | val@0 | 200 | 0.6531 | 0.8220 | 0.0271 | 0.5196 | 0.5824 | 0.3764 |
| QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-R6 | R6 | development_validation | val@0 | 200 | 0.6520 | 0.8228 | 0.0072 | 0.5371 | 0.5947 | 0.3867 |
| QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-E2-FT@E002 | E2-FT@E002 | development_validation | val@0 | 200 | 0.7325 | 0.8258 | 0.0249 | 0.5303 | 0.5800 | 0.4193 |
| QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-E2-Rel | E2-Rel | development_validation | val@0 | 200 | 0.7556 | 0.8232 | 0.0287 | 0.5312 | 0.5868 | 0.4145 |
| QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-E2-G50@E002 | E2-G50@E002 | development_validation | val@0 | 200 | 0.7230 | 0.8252 | 0.0225 | 0.5285 | 0.5802 | 0.4126 |
| QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-E2-BalRel | E2-BalRel | development_validation | val@0 | 200 | 0.7404 | 0.8222 | 0.0296 | 0.5310 | 0.5878 | 0.4108 |

来源：

- `QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-LWPD-E2-E16`：`test_result/e2_mcrl_v1/epoch_002/val200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-E2-FT`：`test_result/e2_mcrl_v1/epoch_002/val200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-FT/epoch_001.pth`。
- `QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-E2-G50`：`test_result/e2_mcrl_v1/epoch_002/val200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G50/epoch_001.pth`。
- `QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-E2-G20`：`test_result/e2_mcrl_v1/epoch_002/val200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G20/epoch_001.pth`。
- `QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-R6`：`test_result/e2_mcrl_v1/epoch_002/val200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-E2-FT@E002`：`test_result/e2_mcrl_v1/epoch_002/val200/registry_metrics.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-FT/round_002/epoch_002.pth`。
- `QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-E2-Rel`：`test_result/e2_mcrl_v1/epoch_002/val200/registry_metrics.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-Rel/round_002/epoch_002.pth`。
- `QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-E2-G50@E002`：`test_result/e2_mcrl_v1/epoch_002/val200/registry_metrics.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-G50/round_002/epoch_002.pth`。
- `QXS-E2-MCRL-V1-SEED42-EPOCH_002-VAL200-E2-BalRel`：`test_result/e2_mcrl_v1/epoch_002/val200/registry_metrics.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-BalRel/round_002/epoch_002.pth`。

## QXS-E2-MCRL-V1-SEED42-TRAIN-E001-E2-BalRel

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-MCRL-V1-SEED42-TRAIN-E001-E2-BalRel | E2-BalRel | training_complete | train@0 | 8000 | L_total=0.4667, L_I=0.0981, L_G=0.0679, L_regional=0.1421, L_global=0.1372, L_rel=0.1397, samples=8000.0000, updates=1000.0000, cumulative_updates=1000.0000 |

来源：

- `QXS-E2-MCRL-V1-SEED42-TRAIN-E001-E2-BalRel`：`models/e2_mcrl_v1/seed42/E2-BalRel/run_metadata.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-BalRel/epoch_001.pth`。

## QXS-E2-MCRL-V1-SEED42-TRAIN-E001-E2-Rel

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-MCRL-V1-SEED42-TRAIN-E001-E2-Rel | E2-Rel | training_complete | train@0 | 8000 | L_total=0.8025, L_I=0.1039, L_G=0.0665, L_regional=0.1638, L_global=0.1556, L_rel=0.1597, samples=8000.0000, updates=1000.0000, cumulative_updates=1000.0000 |

来源：

- `QXS-E2-MCRL-V1-SEED42-TRAIN-E001-E2-Rel`：`models/e2_mcrl_v1/seed42/E2-Rel/run_metadata.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-Rel/epoch_001.pth`。

## QXS-E2-MCRL-V1-SEED42-TRAIN-E002-E2-BalRel

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-MCRL-V1-SEED42-TRAIN-E002-E2-BalRel | E2-BalRel | training_complete | train@0 | 8000 | L_total=0.4615, L_I=0.0977, L_G=0.0672, L_regional=0.1356, L_global=0.1302, L_rel=0.1329, samples=8000.0000, updates=1000.0000, cumulative_updates=2000.0000 |

来源：

- `QXS-E2-MCRL-V1-SEED42-TRAIN-E002-E2-BalRel`：`models/e2_mcrl_v1/seed42/E2-BalRel/round_002/run_metadata.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-BalRel/round_002/epoch_002.pth`。

## QXS-E2-MCRL-V1-SEED42-TRAIN-E002-E2-FT

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-MCRL-V1-SEED42-TRAIN-E002-E2-FT | E2-FT | training_complete | train@0 | 8000 | L_total=0.7540, L_I=0.1013, L_G=0.0653, L_regional=0.3623, L_global=0.4016, L_rel=0.3820, samples=8000.0000, updates=1000.0000, cumulative_updates=2000.0000 |

来源：

- `QXS-E2-MCRL-V1-SEED42-TRAIN-E002-E2-FT`：`models/e2_mcrl_v1/seed42/E2-FT/round_002/run_metadata.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-FT/round_002/epoch_002.pth`。

## QXS-E2-MCRL-V1-SEED42-TRAIN-E002-E2-G50

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-MCRL-V1-SEED42-TRAIN-E002-E2-G50 | E2-G50 | training_complete | train@0 | 8000 | L_total=0.4247, L_I=0.0932, L_G=0.0663, L_regional=0.3512, L_global=0.3891, L_rel=0.3701, samples=8000.0000, updates=1000.0000, cumulative_updates=2000.0000 |

来源：

- `QXS-E2-MCRL-V1-SEED42-TRAIN-E002-E2-G50`：`models/e2_mcrl_v1/seed42/E2-G50/round_002/run_metadata.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-G50/round_002/epoch_002.pth`。

## QXS-E2-MCRL-V1-SEED42-TRAIN-E002-E2-Rel

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-MCRL-V1-SEED42-TRAIN-E002-E2-Rel | E2-Rel | training_complete | train@0 | 8000 | L_total=0.7950, L_I=0.1043, L_G=0.0659, L_regional=0.1570, L_global=0.1477, L_rel=0.1523, samples=8000.0000, updates=1000.0000, cumulative_updates=2000.0000 |

来源：

- `QXS-E2-MCRL-V1-SEED42-TRAIN-E002-E2-Rel`：`models/e2_mcrl_v1/seed42/E2-Rel/round_002/run_metadata.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-Rel/round_002/epoch_002.pth`。

## QXS-E2-MCRL-V1-SEED42-VAL200

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-MCRL-V1-SEED42-VAL200-LWPD-E2-E16 | LWPD-E2-E16 | development_validation | val@0 | 200 | 0.7463 | 0.8248 | 0.0183 | 0.5308 | 0.5814 | 0.4167 |
| QXS-E2-MCRL-V1-SEED42-VAL200-E2-FT | E2-FT | development_validation | val@0 | 200 | 0.7432 | 0.8253 | 0.0309 | 0.5302 | 0.5802 | 0.4177 |
| QXS-E2-MCRL-V1-SEED42-VAL200-E2-G50 | E2-G50 | development_validation | val@0 | 200 | 0.7292 | 0.8249 | 0.0320 | 0.5288 | 0.5797 | 0.4136 |
| QXS-E2-MCRL-V1-SEED42-VAL200-E2-G20 | E2-G20 | development_validation | val@0 | 200 | 0.6531 | 0.8220 | 0.0271 | 0.5196 | 0.5824 | 0.3764 |
| QXS-E2-MCRL-V1-SEED42-VAL200-R6 | R6 | development_validation | val@0 | 200 | 0.6520 | 0.8228 | 0.0072 | 0.5371 | 0.5947 | 0.3867 |
| QXS-E2-MCRL-V1-SEED42-VAL200-E2-Rel | E2-Rel | development_validation | val@0 | 200 | 0.7511 | 0.8234 | 0.0242 | 0.5313 | 0.5865 | 0.4146 |
| QXS-E2-MCRL-V1-SEED42-VAL200-E2-BalRel | E2-BalRel | development_validation | val@0 | 200 | 0.7388 | 0.8225 | 0.0255 | 0.5311 | 0.5878 | 0.4110 |

来源：

- `QXS-E2-MCRL-V1-SEED42-VAL200-LWPD-E2-E16`：`test_result/e2_mcrl_v1/val200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-MCRL-V1-SEED42-VAL200-E2-FT`：`test_result/e2_mcrl_v1/val200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-FT/epoch_001.pth`。
- `QXS-E2-MCRL-V1-SEED42-VAL200-E2-G50`：`test_result/e2_mcrl_v1/val200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G50/epoch_001.pth`。
- `QXS-E2-MCRL-V1-SEED42-VAL200-E2-G20`：`test_result/e2_mcrl_v1/val200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G20/epoch_001.pth`。
- `QXS-E2-MCRL-V1-SEED42-VAL200-R6`：`test_result/e2_mcrl_v1/val200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-MCRL-V1-SEED42-VAL200-E2-Rel`：`test_result/e2_mcrl_v1/val200/registry_metrics.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-Rel/epoch_001.pth`。
- `QXS-E2-MCRL-V1-SEED42-VAL200-E2-BalRel`：`test_result/e2_mcrl_v1/val200/registry_metrics.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-BalRel/epoch_001.pth`。

## QXS-E2-MCRL-V1-SEED42-VAL200_E2-BALREL

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-MCRL-V1-SEED42-VAL200_E2-BALREL-LWPD-E2-E16 | LWPD-E2-E16 | development_validation | val@0 | 200 | 0.7463 | 0.8248 | 0.0183 | 0.5308 | 0.5814 | 0.4167 |
| QXS-E2-MCRL-V1-SEED42-VAL200_E2-BALREL-E2-FT | E2-FT | development_validation | val@0 | 200 | 0.7432 | 0.8253 | 0.0309 | 0.5302 | 0.5802 | 0.4177 |
| QXS-E2-MCRL-V1-SEED42-VAL200_E2-BALREL-E2-G50 | E2-G50 | development_validation | val@0 | 200 | 0.7292 | 0.8249 | 0.0320 | 0.5288 | 0.5797 | 0.4136 |
| QXS-E2-MCRL-V1-SEED42-VAL200_E2-BALREL-E2-G20 | E2-G20 | development_validation | val@0 | 200 | 0.6531 | 0.8220 | 0.0271 | 0.5196 | 0.5824 | 0.3764 |
| QXS-E2-MCRL-V1-SEED42-VAL200_E2-BALREL-R6 | R6 | development_validation | val@0 | 200 | 0.6520 | 0.8228 | 0.0072 | 0.5371 | 0.5947 | 0.3867 |
| QXS-E2-MCRL-V1-SEED42-VAL200_E2-BALREL-E2-BalRel | E2-BalRel | development_validation | val@0 | 200 | 0.7388 | 0.8225 | 0.0255 | 0.5311 | 0.5878 | 0.4110 |

来源：

- `QXS-E2-MCRL-V1-SEED42-VAL200_E2-BALREL-LWPD-E2-E16`：`test_result/e2_mcrl_v1/val200_E2-BalRel/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-MCRL-V1-SEED42-VAL200_E2-BALREL-E2-FT`：`test_result/e2_mcrl_v1/val200_E2-BalRel/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-FT/epoch_001.pth`。
- `QXS-E2-MCRL-V1-SEED42-VAL200_E2-BALREL-E2-G50`：`test_result/e2_mcrl_v1/val200_E2-BalRel/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G50/epoch_001.pth`。
- `QXS-E2-MCRL-V1-SEED42-VAL200_E2-BALREL-E2-G20`：`test_result/e2_mcrl_v1/val200_E2-BalRel/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G20/epoch_001.pth`。
- `QXS-E2-MCRL-V1-SEED42-VAL200_E2-BALREL-R6`：`test_result/e2_mcrl_v1/val200_E2-BalRel/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-MCRL-V1-SEED42-VAL200_E2-BALREL-E2-BalRel`：`test_result/e2_mcrl_v1/val200_E2-BalRel/registry_metrics.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-BalRel/epoch_001.pth`。

## QXS-E2-MCRL-V2-SEED42-P0-DIAGNOSTICS

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-MCRL-V2-SEED42-P0-DIAGNOSTICS-LWPD-E2-E16 | LWPD-E2-E16 | diagnostic_fixed_subset | val@0 | 200 | upper_fraction=0.1668, lower_fraction=0.0693, upper_mean_excess=0.0035, lower_mean_excess=0.0004, near_upper_fraction=0.2003, output_mean=0.3718, output_sd=0.2077, output_saturation=0.0004, valid_fraction=0.9997 |
| QXS-E2-MCRL-V2-SEED42-P0-DIAGNOSTICS-E2-FT | E2-FT | diagnostic_fixed_subset | val@0 | 200 | upper_fraction=0.2540, lower_fraction=0.0319, upper_mean_excess=0.0048, lower_mean_excess=0.0003, near_upper_fraction=0.1889, output_mean=0.3763, output_sd=0.2097, output_saturation=0.0005, valid_fraction=0.9997 |
| QXS-E2-MCRL-V2-SEED42-P0-DIAGNOSTICS-E2-FT-R2 | E2-FT-R2 | diagnostic_fixed_subset | val@0 | 200 | upper_fraction=0.2392, lower_fraction=0.0392, upper_mean_excess=0.0045, lower_mean_excess=0.0003, near_upper_fraction=0.2104, output_mean=0.3770, output_sd=0.2088, output_saturation=0.0005, valid_fraction=0.9997 |
| QXS-E2-MCRL-V2-SEED42-P0-DIAGNOSTICS-V1-Rel-R1 | V1-Rel-R1 | diagnostic_fixed_subset | val@0 | 200 | upper_fraction=0.1958, lower_fraction=0.0789, upper_mean_excess=0.0044, lower_mean_excess=0.0005, near_upper_fraction=0.2096, output_mean=0.3742, output_sd=0.2116, output_saturation=0.0007, valid_fraction=0.9997 |
| QXS-E2-MCRL-V2-SEED42-P0-DIAGNOSTICS-V1-Rel-R2 | V1-Rel-R2 | diagnostic_fixed_subset | val@0 | 200 | upper_fraction=0.1301, lower_fraction=0.1838, upper_mean_excess=0.0038, lower_mean_excess=0.0014, near_upper_fraction=0.1710, output_mean=0.3699, output_sd=0.2122, output_saturation=0.0007, valid_fraction=0.9997 |

来源：

- `QXS-E2-MCRL-V2-SEED42-P0-DIAGNOSTICS-LWPD-E2-E16`：`test_result/e2_mcrl_v2/p0_diagnostics/summary.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-MCRL-V2-SEED42-P0-DIAGNOSTICS-E2-FT`：`test_result/e2_mcrl_v2/p0_diagnostics/summary.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-FT/epoch_001.pth`。
- `QXS-E2-MCRL-V2-SEED42-P0-DIAGNOSTICS-E2-FT-R2`：`test_result/e2_mcrl_v2/p0_diagnostics/summary.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-FT/round_002/epoch_002.pth`。
- `QXS-E2-MCRL-V2-SEED42-P0-DIAGNOSTICS-V1-Rel-R1`：`test_result/e2_mcrl_v2/p0_diagnostics/summary.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-Rel/epoch_001.pth`。
- `QXS-E2-MCRL-V2-SEED42-P0-DIAGNOSTICS-V1-Rel-R2`：`test_result/e2_mcrl_v2/p0_diagnostics/summary.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-Rel/round_002/epoch_002.pth`。

## QXS-E2-MCRL-V2-SEED42-TRAIN-E001-V2-H

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-MCRL-V2-SEED42-TRAIN-E001-V2-H | V2-H | training_complete | train@0 | 8000 | L_total=0.7722, L_I=0.1030, L_G=0.0662, L_rel_v1=0.1899, L_sat=0.0363, L_direct=0.2034, L_sat_regional=0.0467, L_sat_global=0.0260, L_direct_regional=0.2026, L_direct_global=0.2043, samples=8000.0000, updates=1000.0000, cumulative_updates=1000.0000 |

来源：

- `QXS-E2-MCRL-V2-SEED42-TRAIN-E001-V2-H`：`models/e2_mcrl_v2/seed42/V2-H/run_metadata.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-MCRL-V2-SEED42-TRAIN-E001-V2-HD

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-MCRL-V2-SEED42-TRAIN-E001-V2-HD | V2-HD | training_complete | train@0 | 8000 | L_total=0.9313, L_I=0.1051, L_G=0.0667, L_rel_v1=0.1678, L_sat=0.0277, L_direct=0.1908, L_sat_regional=0.0358, L_sat_global=0.0196, L_direct_regional=0.1927, L_direct_global=0.1889, samples=8000.0000, updates=1000.0000, cumulative_updates=1000.0000 |

来源：

- `QXS-E2-MCRL-V2-SEED42-TRAIN-E001-V2-HD`：`models/e2_mcrl_v2/seed42/V2-HD/run_metadata.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-HD/epoch_001.pth`。

## QXS-E2-MCRL-V2-SEED42-VAL200

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-MCRL-V2-SEED42-VAL200-LWPD-E2-E16 | LWPD-E2-E16 | development_validation | val@0 | 200 | 0.7463 | 0.8248 | 0.0183 | 0.5308 | 0.5814 | 0.4167 |
| QXS-E2-MCRL-V2-SEED42-VAL200-E2-FT | E2-FT | development_validation | val@0 | 200 | 0.7432 | 0.8253 | 0.0309 | 0.5302 | 0.5802 | 0.4177 |
| QXS-E2-MCRL-V2-SEED42-VAL200-E2-G50 | E2-G50 | development_validation | val@0 | 200 | 0.7292 | 0.8249 | 0.0320 | 0.5288 | 0.5797 | 0.4136 |
| QXS-E2-MCRL-V2-SEED42-VAL200-E2-G20 | E2-G20 | development_validation | val@0 | 200 | 0.6531 | 0.8220 | 0.0271 | 0.5196 | 0.5824 | 0.3764 |
| QXS-E2-MCRL-V2-SEED42-VAL200-R6 | R6 | development_validation | val@0 | 200 | 0.6520 | 0.8228 | 0.0072 | 0.5371 | 0.5947 | 0.3867 |
| QXS-E2-MCRL-V2-SEED42-VAL200-V1-Rel-R1 | V1-Rel-R1 | development_validation | val@0 | 200 | 0.7511 | 0.8234 | 0.0242 | 0.5313 | 0.5865 | 0.4146 |
| QXS-E2-MCRL-V2-SEED42-VAL200-V1-Rel-R2 | V1-Rel-R2 | development_validation | val@0 | 200 | 0.7556 | 0.8232 | 0.0287 | 0.5312 | 0.5868 | 0.4145 |
| QXS-E2-MCRL-V2-SEED42-VAL200-V2-H | V2-H | development_validation | val@0 | 200 | 0.7548 | 0.8239 | 0.0287 | 0.5310 | 0.5838 | 0.4163 |
| QXS-E2-MCRL-V2-SEED42-VAL200-V2-HD | V2-HD | development_validation | val@0 | 200 | 0.7355 | 0.8245 | 0.0242 | 0.5302 | 0.5892 | 0.4097 |

来源：

- `QXS-E2-MCRL-V2-SEED42-VAL200-LWPD-E2-E16`：`test_result/e2_mcrl_v2/val200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-MCRL-V2-SEED42-VAL200-E2-FT`：`test_result/e2_mcrl_v2/val200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-FT/epoch_001.pth`。
- `QXS-E2-MCRL-V2-SEED42-VAL200-E2-G50`：`test_result/e2_mcrl_v2/val200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G50/epoch_001.pth`。
- `QXS-E2-MCRL-V2-SEED42-VAL200-E2-G20`：`test_result/e2_mcrl_v2/val200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G20/epoch_001.pth`。
- `QXS-E2-MCRL-V2-SEED42-VAL200-R6`：`test_result/e2_mcrl_v2/val200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-MCRL-V2-SEED42-VAL200-V1-Rel-R1`：`test_result/e2_mcrl_v2/val200/registry_metrics.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-Rel/epoch_001.pth`。
- `QXS-E2-MCRL-V2-SEED42-VAL200-V1-Rel-R2`：`test_result/e2_mcrl_v2/val200/registry_metrics.json`；checkpoint `models/e2_mcrl_v1/seed42/E2-Rel/round_002/epoch_002.pth`。
- `QXS-E2-MCRL-V2-SEED42-VAL200-V2-H`：`test_result/e2_mcrl_v2/val200/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-MCRL-V2-SEED42-VAL200-V2-HD`：`test_result/e2_mcrl_v2/val200/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-HD/epoch_001.pth`。

## QXS-E2-MCRL-V31-SEED42-P0-PROBE

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-MCRL-V31-SEED42-P0-PROBE-P0-Base | P0-Base | diagnostic_fixed_subset | val@0 | 200 | 0.7548 | 0.8239 | 0.0287 | 0.5310 | 0.5815 | 0.4163 |
| QXS-E2-MCRL-V31-SEED42-P0-PROBE-P0-Amp | P0-Amp | diagnostic_fixed_subset | val@0 | 200 | 0.7242 | 0.8177 | 0.0305 | 0.5314 | 0.5987 | 0.3486 |
| QXS-E2-MCRL-V31-SEED42-P0-PROBE-P0-Rad | P0-Rad | diagnostic_fixed_subset | val@0 | 200 | 0.6272 | 0.7985 | 0.0233 | 0.5241 | 0.5858 | 0.3050 |
| QXS-E2-MCRL-V31-SEED42-P0-PROBE-P0-AR | P0-AR | diagnostic_fixed_subset | val@0 | 200 | 0.6535 | 0.8068 | 0.0240 | 0.5306 | 0.5987 | 0.3143 |

来源：

- `QXS-E2-MCRL-V31-SEED42-P0-PROBE-P0-Base`：`test_result/e2_mcrl_v31/p0_probe/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-MCRL-V31-SEED42-P0-PROBE-P0-Amp`：`test_result/e2_mcrl_v31/p0_probe/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-MCRL-V31-SEED42-P0-PROBE-P0-Rad`：`test_result/e2_mcrl_v31/p0_probe/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-MCRL-V31-SEED42-P0-PROBE-P0-AR`：`test_result/e2_mcrl_v31/p0_probe/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-MRCF-V11-SEED42-SMOKE

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-MRCF-V11-SEED42-SMOKE | MRCF-V1.1 | smoke_passed | train | 1 | fp32_max_abs_B_f=0.0000, fp32_max_abs_D_f=0.0000, fp32_max_abs_F=0.0000, bf16_max_abs_F=0.0156, parameters=1143185.0000 |

来源：

- `QXS-E2-MRCF-V11-SEED42-SMOKE`：`test_result/e2_mrcf_v11/smoke/run_metadata.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。

## QXS-E2-NO-PAC-STAGE-VAL100-V1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| E2-MATCHED-NO-PAC-STAGE-V1-E02 | E2 no-PAC stage diagnostic, epoch 2 | diagnostic_fixed_subset | val@450 | 100 | 0.9569 | 0.8161 | 0.0529 | 0.5332 | 0.5485 | 0.4879 |
| E2-MATCHED-NO-PAC-STAGE-V1-E05 | E2 no-PAC stage diagnostic, epoch 5 | diagnostic_fixed_subset | val@450 | 100 | 0.9528 | 0.8163 | 0.0611 | 0.5325 | 0.5481 | 0.4879 |
| E2-MATCHED-NO-PAC-STAGE-V1-E06 | E2 no-PAC stage diagnostic, epoch 6 | diagnostic_fixed_subset | val@450 | 100 | 0.9696 | 0.8163 | 0.0645 | 0.5331 | 0.5481 | 0.4893 |

来源：

- `E2-MATCHED-NO-PAC-STAGE-V1-E02`：`test_result/e2_matched_no_pac_stage_v1/epoch_002/metrics.csv`；checkpoint `models/e2_matched_no_pac_v1/seed42/epoch_002.pth`。
- `E2-MATCHED-NO-PAC-STAGE-V1-E05`：`test_result/e2_matched_no_pac_stage_v1/epoch_005/metrics.csv`；checkpoint `models/e2_matched_no_pac_v1/seed42/epoch_005.pth`。
- `E2-MATCHED-NO-PAC-STAGE-V1-E06`：`test_result/e2_matched_no_pac_stage_v1/epoch_006/metrics.csv`；checkpoint `models/e2_matched_no_pac_v1/seed42/epoch_006.pth`。

## QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS0P2PCT-VAL8-REF-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS0P2PCT-VAL8-REF-FMI-E2 | Frozen optical Base E2 | diagnostic_fixed_subset | val@0 | 8 | 0.6537 | 0.7863 | 0.0332 | 0.5262 | 0.5673 | 0.3338 |
| QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS0P2PCT-VAL8-REF-FMI-ORIGINAL | Original fusion loss direction | diagnostic_fixed_subset | val@0 | 8 | 0.6540 | 0.7876 | 0.0323 | 0.5263 | 0.5673 | 0.3361 |
| QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS0P2PCT-VAL8-REF-FMI-ALIGNED | Original plus aligned optical structure direction | diagnostic_fixed_subset | val@0 | 8 | 0.6541 | 0.7872 | 0.0328 | 0.5263 | 0.5673 | 0.3354 |
| QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS0P2PCT-VAL8-REF-FMI-SHIFTED | Original plus spatially shifted optical structure direction | diagnostic_fixed_subset | val@0 | 8 | 0.6566 | 0.7872 | 0.0329 | 0.5262 | 0.5672 | 0.3352 |

来源：

- `QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS0P2PCT-VAL8-REF-FMI-E2`：`test_result/okd_frozen_gradient_v1/val8_small_step_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS0P2PCT-VAL8-REF-FMI-ORIGINAL`：`test_result/okd_frozen_gradient_v1/val8_small_step_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS0P2PCT-VAL8-REF-FMI-ALIGNED`：`test_result/okd_frozen_gradient_v1/val8_small_step_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS0P2PCT-VAL8-REF-FMI-SHIFTED`：`test_result/okd_frozen_gradient_v1/val8_small_step_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS2PCT-VAL8-REF-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS2PCT-VAL8-REF-FMI-E2 | Frozen optical Base E2 | diagnostic_fixed_subset | val@0 | 8 | 0.6537 | 0.7863 | 0.0332 | 0.5262 | 0.5673 | 0.3338 |
| QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS2PCT-VAL8-REF-FMI-ORIGINAL | Original fusion loss direction | diagnostic_fixed_subset | val@0 | 8 | 0.6312 | 0.7875 | 0.0268 | 0.5233 | 0.5667 | 0.3203 |
| QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS2PCT-VAL8-REF-FMI-ALIGNED | Original plus aligned optical structure direction | diagnostic_fixed_subset | val@0 | 8 | 0.6320 | 0.7858 | 0.0296 | 0.5236 | 0.5659 | 0.3186 |
| QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS2PCT-VAL8-REF-FMI-SHIFTED | Original plus spatially shifted optical structure direction | diagnostic_fixed_subset | val@0 | 8 | 0.6357 | 0.7847 | 0.0299 | 0.5218 | 0.5654 | 0.3156 |

来源：

- `QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS2PCT-VAL8-REF-FMI-E2`：`test_result/okd_frozen_gradient_v1/val8_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS2PCT-VAL8-REF-FMI-ORIGINAL`：`test_result/okd_frozen_gradient_v1/val8_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS2PCT-VAL8-REF-FMI-ALIGNED`：`test_result/okd_frozen_gradient_v1/val8_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-OKD-FROZEN-GRADIENT-V1-RMS2PCT-VAL8-REF-FMI-SHIFTED`：`test_result/okd_frozen_gradient_v1/val8_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-OPPOSITE-POLARITY-0DB578A17267

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-OPPOSITE-POLARITY-0DB578A17267 | Source-only correspondence screening before opposite-polarity selection | diagnostic_fixed_subset | val@0 | 3 | probes=3.0000, matched=3.0000, shared_opposite=0.0000, abstained=3.0000 |

来源：

- `QXS-E2-OPPOSITE-POLARITY-0DB578A17267`：`test_result/e2_opposite_polarity_v1/opposite3/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-OPPOSITE-POLARITY-DF91B8A9744E

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-OPPOSITE-POLARITY-DF91B8A9744E | Source-only correspondence screening before opposite-polarity selection | diagnostic_fixed_subset | val@0 | 1 | probes=1.0000, matched=1.0000, shared_opposite=0.0000, abstained=1.0000 |

来源：

- `QXS-E2-OPPOSITE-POLARITY-DF91B8A9744E`：`test_result/e2_opposite_polarity_v1/smoke_3513_A/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-PAC-ALIGNED-HAAR-CANCELLATION-V1-SCENE4

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-PAC-ALIGNED-HAAR-CANCELLATION-V1-SCENE4 | Frozen legacy PAC input cancellation | diagnostic_single_scene | val@0 | 1 | optical_rms=0.0148, sar_rms=0.0855, optical_pooled_rms=0.0000, sar_pooled_rms=0.0000, delta_relative_difference_with_zero=0.0000 |

来源：

- `QXS-E2-PAC-ALIGNED-HAAR-CANCELLATION-V1-SCENE4`：`test_result/pac_input_cancellation_v1/single_scene_20261117/summary.json`；checkpoint `models/e2_scratch_base_anchor_pac_v1/seed42/epoch_016.pth`。

## QXS-E2-PAC-MAMBA-V1-SMOKE

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-PAC-MAMBA-V1-SEED42-SMOKE | E2 + PAC-Mamba; unchanged intensity + 10*gradient + 0.1*reconstruction | engineering_smoke | val@0 | 1 | loss=0.8553 |

来源：

- `E2-PAC-MAMBA-V1-SEED42-SMOKE`：`models/e2_pac_mamba_smoke_v1/seed42/dry_run_diagnostics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。

## QXS-E2-PAC-MAMBA-V1-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-PAC-MAMBA-V1-SEED42-TRAIN8000 | E2 + PAC-Mamba; unchanged intensity + 10*gradient + 0.1*reconstruction | training_complete | train@0 | 8000 | train_loss=0.7069, val_loss=0.6961 |

来源：

- `E2-PAC-MAMBA-V1-SEED42-TRAIN8000`：`models/e2_pac_mamba_v1/seed42/history.csv`；checkpoint `models/e2_pac_mamba_v1/seed42/epoch_012.pth`。

## QXS-E2-PAC-OVERSHOOT-V1-TRAIN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-PAC-OVERSHOOT-V1-SEED42-TRAIN | E2 + PAC two-epoch warmup with L2 Sobel overshoot penalty (2.5) | training_complete | train@0 | 8000 | train_loss=0.7505, val_loss=0.7362, train_overshoot=0.0086, val_overshoot=0.0074 |

来源：

- `E2-PAC-OVERSHOOT-V1-SEED42-TRAIN`：`models/e2_pac_overshoot_v1/seed42/history.csv`；checkpoint `models/e2_pac_overshoot_v1/seed42/epoch_002.pth`。

## QXS-E2-POLARITY-V1-SEED42-VAL1000-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-POLARITY-V1-SEED42-VAL1000-REFERENCE-FMI-e2 | E2 光学 Base（已有） | development_validation | val@0 | 1000 | 0.6888 | 0.8158 | 0.0189 | 0.5280 | 0.5873 | 0.3933 |
| QXS-E2-POLARITY-V1-SEED42-VAL1000-REFERENCE-FMI-polarity | LWPD E2 + 亮暗极性解耦边界融合 | development_validation | val@0 | 1000 | 0.2445 | 0.4100 | 0.0123 | 0.4749 | 0.5877 | 0.1495 |

来源：

- `QXS-E2-POLARITY-V1-SEED42-VAL1000-REFERENCE-FMI-e2`：`test_result/e2_scratch_polarity_v1/val1000/seed42/e2/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-POLARITY-V1-SEED42-VAL1000-REFERENCE-FMI-polarity`：`test_result/e2_scratch_polarity_v1/val1000/seed42/polarity/metrics.csv`；checkpoint `models/e2_scratch_polarity_v1/seed42/epoch_016.pth`。

## QXS-E2-PRIMITIVE-DOSE-7632F2DFC5C8

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-PRIMITIVE-DOSE-7632F2DFC5C8 | Annotated missing boundary dose response with a source-profile control | diagnostic_fixed_subset | val@0 | 1 | selected_probes=1.0000, edited_probes=1.0000, matched_probe_doses=4.0000 |

来源：

- `QXS-E2-PRIMITIVE-DOSE-7632F2DFC5C8`：`test_result/e2_primitive_dose_v1/smoke_4880_B/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-PRIMITIVE-DOSE-FDA5F5922CF3

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-PRIMITIVE-DOSE-FDA5F5922CF3 | Annotated missing boundary dose response with a source-profile control | diagnostic_fixed_subset | val@0 | 3 | selected_probes=4.0000, edited_probes=3.0000, matched_probe_doses=12.0000 |

来源：

- `QXS-E2-PRIMITIVE-DOSE-FDA5F5922CF3`：`test_result/e2_primitive_dose_v1/missing4/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-PRIMITIVE-ORACLE-2582CC8C2AEC

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-PRIMITIVE-ORACLE-2582CC8C2AEC-e2 | Archived optical Base E2 | diagnostic_fixed_subset | val@0 | 1 | EN=7.0197, MI=4.1302, FMI=0.6709, PSNR=13.4201, Qabf=0.8638, Nabf=0.0275, AG=18.0170, SF=40.5767, SD=36.9924, CC=0.5154, SCD=0.7792, SSIM=0.5260, MS_SSIM=0.5511, VIF=0.4300 |
| QXS-E2-PRIMITIVE-ORACLE-2582CC8C2AEC-dense | Matched geometry-window dense residual | diagnostic_fixed_subset | val@0 | 1 | EN=7.0197, MI=4.1238, FMI=0.6698, PSNR=13.4204, Qabf=0.8637, Nabf=0.0276, AG=18.0167, SF=40.5762, SD=36.9902, CC=0.5155, SCD=0.7806, SSIM=0.5260, MS_SSIM=0.5512, VIF=0.4294 |
| QXS-E2-PRIMITIVE-ORACLE-2582CC8C2AEC-primitive | Annotated boundary primitive rendering | diagnostic_fixed_subset | val@0 | 1 | EN=7.0198, MI=4.1275, FMI=0.6706, PSNR=13.4201, Qabf=0.8638, Nabf=0.0275, AG=18.0170, SF=40.5770, SD=36.9936, CC=0.5154, SCD=0.7796, SSIM=0.5259, MS_SSIM=0.5511, VIF=0.4297 |

来源：

- `QXS-E2-PRIMITIVE-ORACLE-2582CC8C2AEC-e2`：`test_result/e2_primitive_render_v1/smoke_546/e2/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-PRIMITIVE-ORACLE-2582CC8C2AEC-dense`：`test_result/e2_primitive_render_v1/smoke_546/dense/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-PRIMITIVE-ORACLE-2582CC8C2AEC-primitive`：`test_result/e2_primitive_render_v1/smoke_546/primitive/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-PRIMITIVE-ORACLE-3FB1795BA947

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-PRIMITIVE-ORACLE-3FB1795BA947-e2 | Archived optical Base E2 | diagnostic_fixed_subset | val@0 | 8 | EN=7.3064, MI=3.5418, FMI=0.6191, PSNR=14.1892, Qabf=0.7834, Nabf=0.0331, AG=17.6535, SF=41.4272, SD=45.9907, CC=0.5422, SCD=1.3293, SSIM=0.5312, MS_SSIM=0.5776, VIF=0.3371 |
| QXS-E2-PRIMITIVE-ORACLE-3FB1795BA947-dense | Matched geometry-window dense residual | diagnostic_fixed_subset | val@0 | 8 | EN=7.3089, MI=3.5283, FMI=0.6174, PSNR=14.1859, Qabf=0.7830, Nabf=0.0334, AG=17.6778, SF=41.4914, SD=46.0250, CC=0.5422, SCD=1.3282, SSIM=0.5311, MS_SSIM=0.5777, VIF=0.3361 |
| QXS-E2-PRIMITIVE-ORACLE-3FB1795BA947-primitive | Annotated boundary primitive rendering | diagnostic_fixed_subset | val@0 | 8 | EN=7.3075, MI=3.5283, FMI=0.6184, PSNR=14.1887, Qabf=0.7832, Nabf=0.0331, AG=17.6560, SF=41.4303, SD=46.0018, CC=0.5423, SCD=1.3307, SSIM=0.5311, MS_SSIM=0.5776, VIF=0.3361 |

来源：

- `QXS-E2-PRIMITIVE-ORACLE-3FB1795BA947-e2`：`test_result/e2_primitive_render_v1/holdout8/e2/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-PRIMITIVE-ORACLE-3FB1795BA947-dense`：`test_result/e2_primitive_render_v1/holdout8/dense/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-PRIMITIVE-ORACLE-3FB1795BA947-primitive`：`test_result/e2_primitive_render_v1/holdout8/primitive/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-RCCR-L2-V1-SEED42-VAL1000-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-RCCR-L2-V1-SEED42-VAL1000-REFERENCE-FMI-e2 | E2 光学 Base（已有） | development_validation | val@0 | 1000 | 0.6888 | 0.8158 | 0.0189 | 0.5280 | 0.5867 | 0.3933 |
| QXS-E2-RCCR-L2-V1-SEED42-VAL1000-REFERENCE-FMI-f0 | RCCR-L2 校正前 | development_validation | val@0 | 1000 | 0.6998 | 0.8163 | 0.0348 | 0.5259 | 0.5853 | 0.3926 |
| QXS-E2-RCCR-L2-V1-SEED42-VAL1000-REFERENCE-FMI-fused | RCCR-L2 校正后 | development_validation | val@0 | 1000 | 0.6986 | 0.8164 | 0.0347 | 0.5259 | 0.5853 | 0.3925 |

来源：

- `QXS-E2-RCCR-L2-V1-SEED42-VAL1000-REFERENCE-FMI-e2`：`test_result/e2_scratch_rccr_l2_v1/val1000/seed42/e2/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-RCCR-L2-V1-SEED42-VAL1000-REFERENCE-FMI-f0`：`test_result/e2_scratch_rccr_l2_v1/val1000/seed42/f0/metrics.csv`；checkpoint `models/e2_scratch_rccr_l2_v1/seed42/epoch_016.pth`。
- `QXS-E2-RCCR-L2-V1-SEED42-VAL1000-REFERENCE-FMI-fused`：`test_result/e2_scratch_rccr_l2_v1/val1000/seed42/fused/metrics.csv`；checkpoint `models/e2_scratch_rccr_l2_v1/seed42/epoch_016.pth`。

## QXS-E2-RESIDUAL-LOCAL-EXCHANGE-FULL-V1-SEED42-VAL1000-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-RESIDUAL-LOCAL-EXCHANGE-FULL-V1-SEED42-VAL1000-REFERENCE-FMI-e2 | E2 光学 Base（已有） | development_validation | val@0 | 1000 | 0.6888 | 0.8158 | 0.0189 | 0.5280 | 0.5862 | 0.3933 |
| QXS-E2-RESIDUAL-LOCAL-EXCHANGE-FULL-V1-SEED42-VAL1000-REFERENCE-FMI-candidate | 光学 Base E2＋第三尺度残差式局部 Detail 交换 | development_validation | val@0 | 1000 | 0.6974 | 0.8170 | 0.0261 | 0.5260 | 0.5848 | 0.3933 |

来源：

- `QXS-E2-RESIDUAL-LOCAL-EXCHANGE-FULL-V1-SEED42-VAL1000-REFERENCE-FMI-e2`：`test_result/e2_residual_local_exchange_full_v1/val1000/seed42/e2/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-RESIDUAL-LOCAL-EXCHANGE-FULL-V1-SEED42-VAL1000-REFERENCE-FMI-candidate`：`test_result/e2_residual_local_exchange_full_v1/val1000/seed42/candidate/metrics.csv`；checkpoint `models/e2_residual_local_exchange_full_v1/seed42/epoch_016.pth`。

## QXS-E2-RESIDUAL-LOCAL-EXCHANGE-FULL-V1-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-RESIDUAL-LOCAL-EXCHANGE-FULL-V1-SEED42-TRAIN8000 | 光学 Base E2＋第三尺度残差式局部 Detail 交换 | training_complete | train@0 | 8000 | train_loss=0.7533, val_loss=0.7296 |

来源：

- `E2-RESIDUAL-LOCAL-EXCHANGE-FULL-V1-SEED42-TRAIN8000`：`models/e2_residual_local_exchange_full_v1/seed42/history.csv`；checkpoint `models/e2_residual_local_exchange_full_v1/seed42/epoch_016.pth`。

## QXS-E2-S2-REGIONS-FIXED4-20261113

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-S2-REGIONS-FIXED4-20261113 | frozen_e2_s2_regional_response_v1 | diagnostic_fixed_subset | val@0 | 4 | regions_analyzed=64.0000, sar_gain_higher_fraction=0.5781 |

来源：

- `QXS-E2-S2-REGIONS-FIXED4-20261113`：`test_result/s2_region_diag_v1/fixed4_tile64/diagnosis.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-E2-SAMPLING-ORIGIN-HOLDOUT-V1-VAL8-THREE-DIRECTIONS-REF-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-SAMPLING-ORIGIN-HOLDOUT-V1-VAL8-THREE-DIRECTIONS-REF-FMI-ZERO | Frozen E2 single sampling origin | diagnostic_fixed_subset | val@0 | 8 | 0.7410 | 0.7929 | 0.0329 | 0.5229 | 0.5638 | 0.3303 |
| QXS-E2-SAMPLING-ORIGIN-HOLDOUT-V1-VAL8-THREE-DIRECTIONS-REF-FMI-FOUR_ORIGINS | Frozen E2 four equally weighted sampling origins | diagnostic_fixed_subset | val@0 | 8 | 0.7430 | 0.7935 | 0.0336 | 0.5229 | 0.5625 | 0.3326 |
| QXS-E2-SAMPLING-ORIGIN-HOLDOUT-V1-VAL8-THREE-DIRECTIONS-REF-FMI-MATCHED_SMOOTHING | Frozen E2 equal-output-RMS smoothing | diagnostic_fixed_subset | val@0 | 8 | 0.7383 | 0.7926 | 0.0212 | 0.5248 | 0.5645 | 0.3315 |

来源：

- `QXS-E2-SAMPLING-ORIGIN-HOLDOUT-V1-VAL8-THREE-DIRECTIONS-REF-FMI-ZERO`：`test_result/e2_sampling_origin_holdout_v1/val8_xyz_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-SAMPLING-ORIGIN-HOLDOUT-V1-VAL8-THREE-DIRECTIONS-REF-FMI-FOUR_ORIGINS`：`test_result/e2_sampling_origin_holdout_v1/val8_xyz_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-SAMPLING-ORIGIN-HOLDOUT-V1-VAL8-THREE-DIRECTIONS-REF-FMI-MATCHED_SMOOTHING`：`test_result/e2_sampling_origin_holdout_v1/val8_xyz_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-SAMPLING-ORIGIN-V1-VAL8-REF-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-SAMPLING-ORIGIN-V1-VAL8-REF-FMI-ZERO | Frozen E2 single sampling origin | diagnostic_fixed_subset | val@0 | 8 | 0.7312 | 0.7848 | 0.0331 | 0.5263 | 0.5715 | 0.3347 |
| QXS-E2-SAMPLING-ORIGIN-V1-VAL8-REF-FMI-FOUR_ORIGINS | Frozen E2 four equally weighted sampling origins | diagnostic_fixed_subset | val@0 | 8 | 0.7247 | 0.7859 | 0.0334 | 0.5263 | 0.5700 | 0.3370 |
| QXS-E2-SAMPLING-ORIGIN-V1-VAL8-REF-FMI-MATCHED_SMOOTHING | Frozen E2 equal-output-RMS smoothing | diagnostic_fixed_subset | val@0 | 8 | 0.7264 | 0.7841 | 0.0214 | 0.5282 | 0.5723 | 0.3358 |

来源：

- `QXS-E2-SAMPLING-ORIGIN-V1-VAL8-REF-FMI-ZERO`：`test_result/cfao_sampling_origin_v1/sampling_val8_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-SAMPLING-ORIGIN-V1-VAL8-REF-FMI-FOUR_ORIGINS`：`test_result/cfao_sampling_origin_v1/sampling_val8_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-SAMPLING-ORIGIN-V1-VAL8-REF-FMI-MATCHED_SMOOTHING`：`test_result/cfao_sampling_origin_v1/sampling_val8_20261117/registry_metrics.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-SAR-DIRECTIONAL-OVERSHOOT-VAL12-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-SAR-DIRECTIONAL-OVERSHOOT-VAL12-v1 | 方向收缩版存档图轻微过冲分解 | diagnostic_fixed_subset | val@0 | 12 | — | — | — | — | — | — |

来源：

- `QXS-E2-SAR-DIRECTIONAL-OVERSHOOT-VAL12-v1`：`test_result/e2_sar_directional_overshoot_val12_v1/summary.csv`；checkpoint `models/e2_scratch_sar_directional_v1/seed42/epoch_016.pth`。

## QXS-E2-SAR-DIRECTIONAL-V1-SEED42-VAL1000-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-SAR-DIRECTIONAL-V1-SEED42-VAL1000-REFERENCE-FMI-e2 | E2 光学 Base（已有） | development_validation | val@0 | 1000 | 0.6888 | 0.8158 | 0.0189 | 0.5280 | 0.5867 | 0.3933 |
| QXS-E2-SAR-DIRECTIONAL-V1-SEED42-VAL1000-REFERENCE-FMI-directional | LWPD E2 + SAR 方向子带收缩 | development_validation | val@0 | 1000 | 0.6886 | 0.8160 | 0.0217 | 0.5286 | 0.5873 | 0.3934 |
| QXS-E2-SAR-DIRECTIONAL-V1-SEED42-VAL1000-REFERENCE-FMI-mean | 同权重，SAR 子带均匀收缩 | development_validation | val@0 | 1000 | 0.6885 | 0.8160 | 0.0214 | 0.5287 | 0.5873 | 0.3935 |
| QXS-E2-SAR-DIRECTIONAL-V1-SEED42-VAL1000-REFERENCE-FMI-off | 同权重，关闭 SAR 子带收缩 | development_validation | val@0 | 1000 | 0.6898 | 0.8160 | 0.0232 | 0.5285 | 0.5873 | 0.3932 |

来源：

- `QXS-E2-SAR-DIRECTIONAL-V1-SEED42-VAL1000-REFERENCE-FMI-e2`：`test_result/e2_scratch_sar_directional_v1/val1000/seed42/e2/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-SAR-DIRECTIONAL-V1-SEED42-VAL1000-REFERENCE-FMI-directional`：`test_result/e2_scratch_sar_directional_v1/val1000/seed42/directional/metrics.csv`；checkpoint `models/e2_scratch_sar_directional_v1/seed42/epoch_016.pth`。
- `QXS-E2-SAR-DIRECTIONAL-V1-SEED42-VAL1000-REFERENCE-FMI-mean`：`test_result/e2_scratch_sar_directional_v1/val1000/seed42/mean/metrics.csv`；checkpoint `models/e2_scratch_sar_directional_v1/seed42/epoch_016.pth`。
- `QXS-E2-SAR-DIRECTIONAL-V1-SEED42-VAL1000-REFERENCE-FMI-off`：`test_result/e2_scratch_sar_directional_v1/val1000/seed42/off/metrics.csv`；checkpoint `models/e2_scratch_sar_directional_v1/seed42/epoch_016.pth`。

## QXS-E2-SCFR-J-P0-screen-1AA643548153-fixed

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-SCFR-J-P0-screen-1AA643548153-fixed-Normal | SCFR-J Normal | diagnostic_fixed_subset | val@0 | 32 | EN=7.3504, MI=4.5765, FMI=0.7442, PSNR=13.4642, Qabf=0.8240, Nabf=0.0179, AG=18.5811, SF=44.0448, SD=53.8493, CC=0.5601, SCD=1.5296, SSIM=0.5313, MS_SSIM=0.5719, VIF=0.4175 |
| QXS-E2-SCFR-J-P0-screen-1AA643548153-fixed-O2 | SCFR-J O2 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3526, MI=4.5465, FMI=0.7431, PSNR=13.4638, Qabf=0.8240, Nabf=0.0196, AG=18.6043, SF=44.0884, SD=53.8976, CC=0.5605, SCD=1.5457, SSIM=0.5314, MS_SSIM=0.5720, VIF=0.4170 |
| QXS-E2-SCFR-J-P0-screen-1AA643548153-fixed-O4 | SCFR-J O4 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3570, MI=4.4774, FMI=0.7268, PSNR=13.4627, Qabf=0.8237, Nabf=0.0228, AG=18.6517, SF=44.1783, SD=53.9959, CC=0.5612, SCD=1.5723, SSIM=0.5316, MS_SSIM=0.5724, VIF=0.4154 |
| QXS-E2-SCFR-J-P0-screen-1AA643548153-fixed-O8 | SCFR-J O8 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3658, MI=4.3217, FMI=0.7122, PSNR=13.4600, Qabf=0.8224, Nabf=0.0273, AG=18.7489, SF=44.3634, SD=54.1954, CC=0.5625, SCD=1.6071, SSIM=0.5318, MS_SSIM=0.5729, VIF=0.4099 |
| QXS-E2-SCFR-J-P0-screen-1AA643548153-fixed-S4 | SCFR-J S4 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3640, MI=4.5169, FMI=0.7455, PSNR=13.4267, Qabf=0.8234, Nabf=0.0329, AG=18.7863, SF=44.2993, SD=54.5448, CC=0.5611, SCD=1.5309, SSIM=0.5309, MS_SSIM=0.5719, VIF=0.4114 |
| QXS-E2-SCFR-J-P0-screen-1AA643548153-fixed-OS4 | SCFR-J OS4 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3703, MI=4.4313, FMI=0.7180, PSNR=13.4245, Qabf=0.8231, Nabf=0.0366, AG=18.8563, SF=44.4314, SD=54.6904, CC=0.5622, SCD=1.5686, SSIM=0.5312, MS_SSIM=0.5724, VIF=0.4093 |

来源：

- `QXS-E2-SCFR-J-P0-screen-1AA643548153-fixed-Normal`：`test_result/e2_scfr_j_p0_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-J/epoch_001.pth`。
- `QXS-E2-SCFR-J-P0-screen-1AA643548153-fixed-O2`：`test_result/e2_scfr_j_p0_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-J/epoch_001.pth`。
- `QXS-E2-SCFR-J-P0-screen-1AA643548153-fixed-O4`：`test_result/e2_scfr_j_p0_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-J/epoch_001.pth`。
- `QXS-E2-SCFR-J-P0-screen-1AA643548153-fixed-O8`：`test_result/e2_scfr_j_p0_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-J/epoch_001.pth`。
- `QXS-E2-SCFR-J-P0-screen-1AA643548153-fixed-S4`：`test_result/e2_scfr_j_p0_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-J/epoch_001.pth`。
- `QXS-E2-SCFR-J-P0-screen-1AA643548153-fixed-OS4`：`test_result/e2_scfr_j_p0_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-J/epoch_001.pth`。

## QXS-E2-SCFR-J-P0-screen-1AA643548153-matched

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-SCFR-J-P0-screen-1AA643548153-matched-Normal | SCFR-J Normal | diagnostic_fixed_subset | val@0 | 32 | EN=7.3504, MI=4.5765, FMI=0.7442, PSNR=13.4642, Qabf=0.8240, Nabf=0.0179, AG=18.5811, SF=44.0448, SD=53.8493, CC=0.5601, SCD=1.5296, SSIM=0.5313, MS_SSIM=0.5719, VIF=0.4175 |
| QXS-E2-SCFR-J-P0-screen-1AA643548153-matched-O4 | SCFR-J O4 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3570, MI=4.4774, FMI=0.7268, PSNR=13.4627, Qabf=0.8237, Nabf=0.0228, AG=18.6517, SF=44.1783, SD=53.9959, CC=0.5612, SCD=1.5723, SSIM=0.5316, MS_SSIM=0.5724, VIF=0.4154 |
| QXS-E2-SCFR-J-P0-screen-1AA643548153-matched-S4 | SCFR-J S4 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3541, MI=4.5750, FMI=0.7497, PSNR=13.4651, Qabf=0.8240, Nabf=0.0215, AG=18.6412, SF=44.1175, SD=54.0445, CC=0.5608, SCD=1.5515, SSIM=0.5313, MS_SSIM=0.5722, VIF=0.4174 |
| QXS-E2-SCFR-J-P0-screen-1AA643548153-matched-OS4 | SCFR-J OS4 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3572, MI=4.5491, FMI=0.7452, PSNR=13.4631, Qabf=0.8239, Nabf=0.0239, AG=18.6789, SF=44.1949, SD=54.1137, CC=0.5611, SCD=1.5616, SSIM=0.5313, MS_SSIM=0.5723, VIF=0.4171 |

来源：

- `QXS-E2-SCFR-J-P0-screen-1AA643548153-matched-Normal`：`test_result/e2_scfr_j_p0_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-J/epoch_001.pth`。
- `QXS-E2-SCFR-J-P0-screen-1AA643548153-matched-O4`：`test_result/e2_scfr_j_p0_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-J/epoch_001.pth`。
- `QXS-E2-SCFR-J-P0-screen-1AA643548153-matched-S4`：`test_result/e2_scfr_j_p0_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-J/epoch_001.pth`。
- `QXS-E2-SCFR-J-P0-screen-1AA643548153-matched-OS4`：`test_result/e2_scfr_j_p0_v1/screen_val32_20261203/registry_metrics.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-J/epoch_001.pth`。

## QXS-E2-SCFR-J-P1-evaluate-80E7F8F2D402

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-SCFR-J-P1-evaluate-80E7F8F2D402-SCFR-J | SCFR-J | validation_complete | val@0 | 200 | EN=7.3142, MI=4.5784, FMI=0.7470, PSNR=13.7809, Qabf=0.8240, Nabf=0.0180, AG=18.5631, SF=44.1940, SD=53.4224, CC=0.5571, SCD=1.5135, SSIM=0.5327, MS_SSIM=0.5823, VIF=0.4172 |
| QXS-E2-SCFR-J-P1-evaluate-80E7F8F2D402-Head-All | Head-All | validation_complete | val@0 | 200 | EN=7.3207, MI=4.6091, FMI=0.7515, PSNR=13.7493, Qabf=0.8240, Nabf=0.0255, AG=18.6886, SF=44.4312, SD=53.7349, CC=0.5566, SCD=1.5211, SSIM=0.5324, MS_SSIM=0.5816, VIF=0.4182 |
| QXS-E2-SCFR-J-P1-evaluate-80E7F8F2D402-Head-Side | Head-Side | validation_complete | val@0 | 200 | EN=7.3206, MI=4.5769, FMI=0.7485, PSNR=13.7628, Qabf=0.8240, Nabf=0.0250, AG=18.6818, SF=44.3890, SD=53.6308, CC=0.5572, SCD=1.5313, SSIM=0.5324, MS_SSIM=0.5821, VIF=0.4176 |

来源：

- `QXS-E2-SCFR-J-P1-evaluate-80E7F8F2D402-SCFR-J`：`test_result/e2_scfr_j_p1_v1/val200_20261204/registry_metrics.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-J/epoch_001.pth`。
- `QXS-E2-SCFR-J-P1-evaluate-80E7F8F2D402-Head-All`：`test_result/e2_scfr_j_p1_v1/val200_20261204/registry_metrics.json`；checkpoint `models/e2_scfr_j_p1_v1/seed42/Head-All/head.pth`。
- `QXS-E2-SCFR-J-P1-evaluate-80E7F8F2D402-Head-Side`：`test_result/e2_scfr_j_p1_v1/val200_20261204/registry_metrics.json`；checkpoint `models/e2_scfr_j_p1_v1/seed42/Head-Side/head.pth`。

## QXS-E2-SCFR-J-P1-train-83EE368FE4AF-Head-All

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-SCFR-J-P1-train-83EE368FE4AF-Head-All | Head-All | training_complete | train@0 | 800 | intensity=0.0987, weighted_gradient=0.6889, weighted_relation=0.0070, total=0.7946 |

来源：

- `QXS-E2-SCFR-J-P1-train-83EE368FE4AF-Head-All`：`models/e2_scfr_j_p1_v1/seed42/Head-All/run_metadata.json`；checkpoint `models/e2_scfr_j_p1_v1/seed42/Head-All/head.pth`。

## QXS-E2-SCFR-J-P1-train-83EE368FE4AF-Head-Side

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-SCFR-J-P1-train-83EE368FE4AF-Head-Side | Head-Side | training_complete | train@0 | 800 | intensity=0.0987, weighted_gradient=0.6902, weighted_relation=0.0068, total=0.7958 |

来源：

- `QXS-E2-SCFR-J-P1-train-83EE368FE4AF-Head-Side`：`models/e2_scfr_j_p1_v1/seed42/Head-Side/run_metadata.json`；checkpoint `models/e2_scfr_j_p1_v1/seed42/Head-Side/head.pth`。

## QXS-E2-SCFR-V1-TRAIN-SCFR-A

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-SCFR-V1-TRAIN-SCFR-A | SCFR-A | training_complete | train@0 | 8000 | total=0.7741, intensity=0.1030, gradient=0.0663, relation=0.0363 |

来源：

- `QXS-E2-SCFR-V1-TRAIN-SCFR-A`：`models/e2_scfr_v1/seed42/SCFR-A/run_metadata.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-A/epoch_001.pth`。

## QXS-E2-SCFR-V1-TRAIN-SCFR-J

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-SCFR-V1-TRAIN-SCFR-J | SCFR-J | training_complete | train@0 | 8000 | total=1.3276, intensity=0.1038, gradient=0.0667, relation=0.0373, recover_O=0.0254, recover_S=0.0290 |

来源：

- `QXS-E2-SCFR-V1-TRAIN-SCFR-J`：`models/e2_scfr_v1/seed42/SCFR-J/run_metadata.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-J/epoch_001.pth`。

## QXS-E2-SCFR-V1-VAL200-C4371C792A83

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-SCFR-V1-VAL200-C4371C792A83-LWPD-E2-E16 | LWPD-E2-E16 | validation_complete | val@0 | 200 | EN=7.3042, MI=4.7577, FMI=0.7463, PSNR=13.8608, Qabf=0.8248, Nabf=0.0183, AG=18.6349, SF=44.3297, SD=52.9734, CC=0.5511, SCD=1.2237, SSIM=0.5308, MS_SSIM=0.5800, VIF=0.4167 |
| QXS-E2-SCFR-V1-VAL200-C4371C792A83-V2-H | V2-H | validation_complete | val@0 | 200 | EN=7.3228, MI=4.5796, FMI=0.7548, PSNR=13.7518, Qabf=0.8239, Nabf=0.0287, AG=18.7661, SF=44.6305, SD=53.9839, CC=0.5568, SCD=1.5388, SSIM=0.5310, MS_SSIM=0.5824, VIF=0.4163 |
| QXS-E2-SCFR-V1-VAL200-C4371C792A83-SCFR-A | SCFR-A | validation_complete | val@0 | 200 | EN=7.3304, MI=4.5903, FMI=0.7520, PSNR=13.7500, Qabf=0.8241, Nabf=0.0268, AG=18.7215, SF=44.4549, SD=53.8788, CC=0.5563, SCD=1.5403, SSIM=0.5317, MS_SSIM=0.5820, VIF=0.4184 |
| QXS-E2-SCFR-V1-VAL200-C4371C792A83-SCFR-J | SCFR-J | validation_complete | val@0 | 200 | EN=7.3142, MI=4.5784, FMI=0.7470, PSNR=13.7809, Qabf=0.8240, Nabf=0.0180, AG=18.5631, SF=44.1940, SD=53.4224, CC=0.5571, SCD=1.5135, SSIM=0.5327, MS_SSIM=0.5836, VIF=0.4172 |

来源：

- `QXS-E2-SCFR-V1-VAL200-C4371C792A83-LWPD-E2-E16`：`test_result/e2_scfr_v1/val200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-SCFR-V1-VAL200-C4371C792A83-V2-H`：`test_result/e2_scfr_v1/val200/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-SCFR-V1-VAL200-C4371C792A83-SCFR-A`：`test_result/e2_scfr_v1/val200/registry_metrics.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-A/epoch_001.pth`。
- `QXS-E2-SCFR-V1-VAL200-C4371C792A83-SCFR-J`：`test_result/e2_scfr_v1/val200/registry_metrics.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-J/epoch_001.pth`。

## QXS-E2-SCRATCH-BASE-ANCHOR-PAC-V1-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-SCRATCH-BASE-ANCHOR-PAC-V1-SEED42-TRAIN8000 | Scratch optical Base anchored LWPD E2 with PAC-Mamba Detail | training_complete | train@0 | 8000 | train_loss=0.7508, val_loss=0.7521 |

来源：

- `E2-SCRATCH-BASE-ANCHOR-PAC-V1-SEED42-TRAIN8000`：`models/e2_scratch_base_anchor_pac_v1/seed42/history.csv`；checkpoint `models/e2_scratch_base_anchor_pac_v1/seed42/epoch_016.pth`。

## QXS-E2-SCRATCH-BASE-ANCHOR-V1-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-SCRATCH-BASE-ANCHOR-V1-SEED42-TRAIN8000 | Scratch LWPD E2 with optical Base anchor and zero-initialized correction | training_complete | train@0 | 8000 | train_loss=0.7554, val_loss=0.8051 |

来源：

- `E2-SCRATCH-BASE-ANCHOR-V1-SEED42-TRAIN8000`：`models/e2_scratch_base_anchor_v1/seed42/history.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-E2-SCRATCH-LOCAL-CORRESPONDENCE-PILOT-V1-TRAIN1024

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-SCRATCH-LOCAL-CORRESPONDENCE-PILOT-V1-SEED42-TRAIN1024 | 光学 Base E2 + 可拒配的局部 Detail 交换 | training_complete | train@0 | 1024 | train_loss=1.0414, val_loss=1.0024 |

来源：

- `E2-SCRATCH-LOCAL-CORRESPONDENCE-PILOT-V1-SEED42-TRAIN1024`：`models/e2_scratch_local_correspondence_pilot_v1/seed42/history.csv`；checkpoint `models/e2_scratch_local_correspondence_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-SCRATCH-ORIGINAL-LOSS-PILOT-V1-TRAIN1024

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-SCRATCH-ORIGINAL-LOSS-PILOT-V1-SEED42-TRAIN1024 | Scratch optical Base anchored LWPD E2, matched original-loss pilot | training_complete | train@0 | 1024 | train_loss=1.0653, val_loss=1.0449 |

来源：

- `E2-SCRATCH-ORIGINAL-LOSS-PILOT-V1-SEED42-TRAIN1024`：`models/e2_scratch_original_loss_pilot_v1/seed42/history.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-SCRATCH-POLARITY-V1-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-SCRATCH-POLARITY-V1-SEED42-TRAIN8000 | LWPD E2 + 亮暗极性解耦边界融合 | training_complete | train@0 | 8000 | train_loss=0.0222, val_loss=0.0224, val_common_same_fraction=0.0179, val_common_reversed_fraction=0.0182, val_optical_private_fraction=0.0678, val_sar_private_fraction=0.0830, val_common_sar_weight=0.6351, val_sar_private_gain=1.2841, val_reversed_polarity_accuracy=0.9330, val_reversed_polarity_pixels=1193.7510, val_reversed_polarity_correct_pixels=1109.3790, val_solver_relative_residual=0.0012, val_field_reconstruction_error=0.0241, val_out_of_range_fraction=0.0094, val_boundary_loss=0.0118, val_coarse_loss=0.0208, val_range_loss=0.0007 |

来源：

- `E2-SCRATCH-POLARITY-V1-SEED42-TRAIN8000`：`models/e2_scratch_polarity_v1/seed42/history.csv`；checkpoint `models/e2_scratch_polarity_v1/seed42/epoch_016.pth`。

## QXS-E2-SCRATCH-RCCR-L2-V1-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-SCRATCH-RCCR-L2-V1-SEED42-TRAIN8000 | LWPD E2 + RCCR-L2 | training_complete | train@0 | 8000 | train_loss=0.7584, val_loss=0.7284 |

来源：

- `E2-SCRATCH-RCCR-L2-V1-SEED42-TRAIN8000`：`models/e2_scratch_rccr_l2_v1/seed42/history.csv`；checkpoint `models/e2_scratch_rccr_l2_v1/seed42/epoch_016.pth`。

## QXS-E2-SCRATCH-SAR-DIRECTIONAL-V1-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-SCRATCH-SAR-DIRECTIONAL-V1-SEED42-TRAIN8000 | LWPD E2 + SAR 方向子带收缩 | training_complete | train@0 | 8000 | train_loss=0.7599, val_loss=0.7496, val_sar_support_mean=0.7875, val_sar_attenuation_mean=0.0093 |

来源：

- `E2-SCRATCH-SAR-DIRECTIONAL-V1-SEED42-TRAIN8000`：`models/e2_scratch_sar_directional_v1/seed42/history.csv`；checkpoint `models/e2_scratch_sar_directional_v1/seed42/epoch_016.pth`。

## QXS-E2-SCRATCH-SOURCE-INTERVAL-PILOT-V1-TRAIN1024

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-SCRATCH-SOURCE-INTERVAL-PILOT-V1-SEED42-TRAIN1024 | Scratch optical Base anchored LWPD E2 with a source-specific gradient interval loss, pilot | training_complete | train@0 | 1024 | train_loss=0.9086, val_loss=0.8820 |

来源：

- `E2-SCRATCH-SOURCE-INTERVAL-PILOT-V1-SEED42-TRAIN1024`：`models/e2_scratch_source_interval_pilot_v1/seed42/history.csv`；checkpoint `models/e2_scratch_source_interval_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-SCRATCH-SOURCE-INTERVAL-PILOT-V1-VAL64

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| E2-SCRATCH-SOURCE-INTERVAL-PILOT-V1-SEED42-VAL64 | Scratch optical Base anchored LWPD E2 with a source-specific gradient interval loss, pilot | diagnostic_fixed_subset | val@0 | 64 | 0.6307 | 0.6995 | 0.0917 | 0.5320 | 0.5740 | 0.3348 |
| E2-SCRATCH-ORIGINAL-LOSS-PILOT-V1-SEED42-VAL64 | Scratch optical Base anchored LWPD E2, matched original-loss pilot | diagnostic_fixed_subset | val@0 | 64 | 0.6306 | 0.6984 | 0.1180 | 0.5293 | 0.5713 | 0.3353 |

来源：

- `E2-SCRATCH-SOURCE-INTERVAL-PILOT-V1-SEED42-VAL64`：`test_result/e2_scratch_source_interval_pilot_v1/val64/seed42/metrics.csv`；checkpoint `models/e2_scratch_source_interval_pilot_v1/seed42/epoch_016.pth`。
- `E2-SCRATCH-ORIGINAL-LOSS-PILOT-V1-SEED42-VAL64`：`test_result/e2_scratch_original_loss_pilot_v1/val64/seed42/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-SCRATCH-SOURCE-INTERVAL-V2-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-SCRATCH-SOURCE-INTERVAL-V2-SEED42-TRAIN8000 | Scratch optical Base anchored LWPD E2 with a source-specific gradient interval loss | training_complete | train@0 | 8000 | train_loss=0.6604, val_loss=0.6582 |

来源：

- `E2-SCRATCH-SOURCE-INTERVAL-V2-SEED42-TRAIN8000`：`models/e2_scratch_source_interval_v2/seed42/history.csv`；checkpoint `models/e2_scratch_source_interval_v2/seed42/epoch_016.pth`。

## QXS-E2-SCRATCH-STRICT-OVERSHOOT-V1-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-SCRATCH-STRICT-OVERSHOOT-V1-SEED42-TRAIN8000 | E2 光学 Base + 严格过冲惩罚 | training_complete | train@0 | 8000 | train_loss=0.7832, val_loss=0.7946, train_overshoot=0.0092, val_overshoot=0.0134 |

来源：

- `E2-SCRATCH-STRICT-OVERSHOOT-V1-SEED42-TRAIN8000`：`models/e2_scratch_strict_overshoot_v1/seed42/history.csv`；checkpoint `models/e2_scratch_strict_overshoot_v1/seed42/epoch_016.pth`。

## QXS-E2-SCRATCH-STRUCT-JOINT-V1-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-SCRATCH-STRUCT-JOINT-V1-SEED42-TRAIN8000 | Scratch LWPD E2 with structure-guided Base–Detail joint fusion | training_complete | train@0 | 8000 | train_loss=0.7750, val_loss=0.7490 |

来源：

- `E2-SCRATCH-STRUCT-JOINT-V1-SEED42-TRAIN8000`：`models/e2_scratch_struct_joint_v1/seed42/history.csv`；checkpoint `models/e2_scratch_struct_joint_v1/seed42/epoch_016.pth`。

## QXS-E2-SCRATCH-TWOSTAGE-V1-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-SCRATCH-TWOSTAGE-V1-SEED42-TRAIN8000 | Scratch LWPD E2, 4 reconstruction + 12 fusion epochs, original losses | training_complete | train@0 | 8000 | train_loss=0.8787, val_loss=0.8489 |

来源：

- `E2-SCRATCH-TWOSTAGE-V1-SEED42-TRAIN8000`：`models/e2_scratch_twostage_v1/seed42/history.csv`；checkpoint `models/e2_scratch_twostage_v1/seed42/epoch_016.pth`。

## QXS-E2-SHARED-PRIVATE-PATCH-FULL-V1-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-SHARED-PRIVATE-PATCH-FULL-V1-SEED42-TRAIN8000 | E2＋Patch 共享–特有 Detail（B） | training_complete | train@0 | 8000 | train_loss=1.9406, val_loss=1.9468 |

来源：

- `E2-SHARED-PRIVATE-PATCH-FULL-V1-SEED42-TRAIN8000`：`models/e2_shared_private_patch_full_v1/seed42/history.csv`；checkpoint `models/e2_shared_private_patch_full_v1/seed42/epoch_016.pth`。

## QXS-E2-SHARED-PRIVATE-PATCH-FULL-V1-VAL1000-GRAY-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-SHARED-PRIVATE-PATCH-FULL-V1-VAL1000-GRAY-REFERENCE-FMI-e2 | Scratch LWPD E2 with optical Base anchor and zero-initialized correction | development_validation | val@0 | 1000 | 0.6888 | 0.8158 | 0.0189 | 0.5280 | 0.5892 | 0.3933 |
| QXS-E2-SHARED-PRIVATE-PATCH-FULL-V1-VAL1000-GRAY-REFERENCE-FMI-candidate | E2＋Patch 共享–特有 Detail（B） | development_validation | val@0 | 1000 | 0.0869 | 0.4625 | 0.1202 | 0.1580 | 0.3702 | 0.0857 |

来源：

- `QXS-E2-SHARED-PRIVATE-PATCH-FULL-V1-VAL1000-GRAY-REFERENCE-FMI-e2`：`test_result/e2_shared_private_patch_full_v1/val1000/seed42_gray_v1/e2/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-SHARED-PRIVATE-PATCH-FULL-V1-VAL1000-GRAY-REFERENCE-FMI-candidate`：`test_result/e2_shared_private_patch_full_v1/val1000/seed42_gray_v1/candidate/metrics.csv`；checkpoint `models/e2_shared_private_patch_full_v1/seed42/epoch_016.pth`。

## QXS-E2-SOURCE-INTERVAL-V2-SEED42-VAL1000-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-SOURCE-INTERVAL-V2-SEED42-VAL1000-REFERENCE-FMI-e2 | E2 光学 Base（已有） | development_validation | val@0 | 1000 | 0.6888 | 0.8158 | 0.0189 | 0.5280 | 0.5863 | 0.3933 |
| QXS-E2-SOURCE-INTERVAL-V2-SEED42-VAL1000-REFERENCE-FMI-interval | E2 + 源特异梯度区间 v2 | development_validation | val@0 | 1000 | 0.6617 | 0.8178 | 0.0386 | 0.5241 | 0.5877 | 0.3861 |

来源：

- `QXS-E2-SOURCE-INTERVAL-V2-SEED42-VAL1000-REFERENCE-FMI-e2`：`test_result/e2_scratch_source_interval_v2/val1000/seed42/e2/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-SOURCE-INTERVAL-V2-SEED42-VAL1000-REFERENCE-FMI-interval`：`test_result/e2_scratch_source_interval_v2/val1000/seed42/interval/metrics.csv`；checkpoint `models/e2_scratch_source_interval_v2/seed42/epoch_016.pth`。

## QXS-E2-SOURCE-INTERVAL-V2-TOLERANCE-VAL64-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-SOURCE-INTERVAL-V2-TOLERANCE-VAL64-v1 | E2 梯度区间v2固定val64过冲分解 | diagnostic_fixed_subset | val@0 | 64 | — | — | — | — | — | — |

来源：

- `QXS-E2-SOURCE-INTERVAL-V2-TOLERANCE-VAL64-v1`：`test_result/e2_source_interval_tolerance_val64_v1/summary.csv`；checkpoint `models/e2_scratch_source_interval_v2/seed42/epoch_016.pth`。

## QXS-E2-SOURCE-OBJECTIVE-V1-OBJECTIVE-TRAIN1024

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-SOURCE-OBJECTIVE-V1-OBJECTIVE-SEED42-TRAIN1024 | LWPD E2 source-objective ablation: objective | training_complete | train@0 | 1024 | train_loss=0.3698, val_loss=0.3706 |

来源：

- `E2-SOURCE-OBJECTIVE-V1-OBJECTIVE-SEED42-TRAIN1024`：`models/e2_source_objective_v1_objective/seed42/history.csv`；checkpoint `models/e2_source_objective_v1_objective/seed42/epoch_016.pth`。

## QXS-E2-SOURCE-OBJECTIVE-V1-OBJECTIVE-VAL64-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-SOURCE-OBJECTIVE-V1-OBJECTIVE-VAL64-REFERENCE-FMI-e2 | E2 source-objective v1: e2 | development_validation | val@0 | 64 | 0.6306 | 0.7890 | 0.0319 | 0.5293 | 0.5876 | 0.3353 |
| QXS-E2-SOURCE-OBJECTIVE-V1-OBJECTIVE-VAL64-REFERENCE-FMI-candidate | E2 source-objective v1: candidate | development_validation | val@0 | 64 | 0.4966 | 0.7792 | 0.0199 | 0.5210 | 0.6003 | 0.2812 |

来源：

- `QXS-E2-SOURCE-OBJECTIVE-V1-OBJECTIVE-VAL64-REFERENCE-FMI-e2`：`test_result/e2_source_objective_v1_objective/val64/seed42/e2/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-SOURCE-OBJECTIVE-V1-OBJECTIVE-VAL64-REFERENCE-FMI-candidate`：`test_result/e2_source_objective_v1_objective/val64/seed42/candidate/metrics.csv`；checkpoint `models/e2_source_objective_v1_objective/seed42/epoch_016.pth`。

## QXS-E2-SOURCE-OBJECTIVE-V1-READOUT-TRAIN1024

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| E2-SOURCE-OBJECTIVE-V1-READOUT-SEED42-TRAIN1024 | LWPD E2 source-objective ablation: readout | training_complete | train@0 | 1024 | train_loss=1.0962, val_loss=1.0678 |

来源：

- `E2-SOURCE-OBJECTIVE-V1-READOUT-SEED42-TRAIN1024`：`models/e2_source_objective_v1_readout/seed42/history.csv`；checkpoint `models/e2_source_objective_v1_readout/seed42/epoch_016.pth`。

## QXS-E2-SOURCE-OBJECTIVE-V1-READOUT-VAL64-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-SOURCE-OBJECTIVE-V1-READOUT-VAL64-REFERENCE-FMI-e2 | E2 source-objective v1: e2 | development_validation | val@0 | 64 | 0.6306 | 0.7890 | 0.0319 | 0.5293 | 0.5870 | 0.3353 |
| QXS-E2-SOURCE-OBJECTIVE-V1-READOUT-VAL64-REFERENCE-FMI-candidate | E2 source-objective v1: candidate | development_validation | val@0 | 64 | 0.6341 | 0.7907 | 0.0298 | 0.5289 | 0.5882 | 0.3273 |

来源：

- `QXS-E2-SOURCE-OBJECTIVE-V1-READOUT-VAL64-REFERENCE-FMI-e2`：`test_result/e2_source_objective_v1_readout/val64/seed42/e2/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-SOURCE-OBJECTIVE-V1-READOUT-VAL64-REFERENCE-FMI-candidate`：`test_result/e2_source_objective_v1_readout/val64/seed42/candidate/metrics.csv`；checkpoint `models/e2_source_objective_v1_readout/seed42/epoch_016.pth`。

## QXS-E2-STG-NOTRAIN-V1-FIXED-VAL8-PROBE-RANK

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-STG-NOTRAIN-V1-FIXED-VAL8-PROBE-RANK-MATCHED-2HOP | STG two-hop paths and length-bin-preserving null | diagnostic_fixed_subset | val@0 | 8 | missing_probes=3.0000, missing_with_candidates=2.0000, missing_supported_by_graph=0.0000, negative_probes_supported_by_graph=0.0000, point_hits_at_1_false_link=1.0000, graph_hits_at_1_false_link=1.0000 |
| QXS-E2-STG-NOTRAIN-V1-FIXED-VAL8-PROBE-RANK-MATCHED-6HOP | STG six-hop paths and length-bin-preserving null | diagnostic_fixed_subset | val@0 | 8 | missing_probes=3.0000, missing_with_candidates=2.0000, missing_supported_by_graph=0.0000, negative_probes_supported_by_graph=3.0000, point_hits_at_1_false_link=1.0000, graph_hits_at_1_false_link=0.0000 |
| QXS-E2-STG-NOTRAIN-V1-FIXED-VAL8-PROBE-RANK-LOCAL-6HOP | STG six-hop paths and degree-preserving local null | diagnostic_fixed_subset | val@0 | 8 | missing_probes=3.0000, missing_with_candidates=2.0000, missing_supported_by_graph=0.0000, negative_probes_supported_by_graph=3.0000, point_hits_at_1_false_link=1.0000, graph_hits_at_1_false_link=0.0000 |

来源：

- `QXS-E2-STG-NOTRAIN-V1-FIXED-VAL8-PROBE-RANK-MATCHED-2HOP`：`test_result/stg_no_train_v1/val8/matched_2hop/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-STG-NOTRAIN-V1-FIXED-VAL8-PROBE-RANK-MATCHED-6HOP`：`test_result/stg_no_train_v1/val8/matched_6hop/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-STG-NOTRAIN-V1-FIXED-VAL8-PROBE-RANK-LOCAL-6HOP`：`test_result/stg_no_train_v1/val8/local_6hop/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-E2-STRICT-OVERSHOOT-V1-SEED42-VAL1000-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-STRICT-OVERSHOOT-V1-SEED42-VAL1000-REFERENCE-FMI-e2 | E2 光学 Base（已有） | development_validation | val@0 | 1000 | 0.6888 | 0.8158 | 0.0189 | 0.5280 | 0.5876 | 0.3933 |
| QXS-E2-STRICT-OVERSHOOT-V1-SEED42-VAL1000-REFERENCE-FMI-strict_overshoot | E2 光学 Base + 严格过冲惩罚 | development_validation | val@0 | 1000 | 0.6899 | 0.8149 | 0.0385 | 0.5274 | 0.5871 | 0.3961 |

来源：

- `QXS-E2-STRICT-OVERSHOOT-V1-SEED42-VAL1000-REFERENCE-FMI-e2`：`test_result/e2_scratch_strict_overshoot_v1/val1000/seed42/e2/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-E2-STRICT-OVERSHOOT-V1-SEED42-VAL1000-REFERENCE-FMI-strict_overshoot`：`test_result/e2_scratch_strict_overshoot_v1/val1000/seed42/strict_overshoot/metrics.csv`；checkpoint `models/e2_scratch_strict_overshoot_v1/seed42/epoch_016.pth`。

## QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-MATCHED_RMS

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-MATCHED_RMS-Base | Base | diagnostic_fixed_subset | val@0 | 188 | 0.7699 | 0.8324 | 0.0173 | 0.5304 | 0.5757 | 0.4291 |
| QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-MATCHED_RMS-RMS-SparseAmp | RMS-SparseAmp | diagnostic_fixed_subset | val@0 | 188 | 0.7481 | 0.8302 | 0.0198 | 0.5317 | 0.5822 | 0.4039 |
| QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-MATCHED_RMS-RMS-DetailAdd | RMS-DetailAdd | diagnostic_fixed_subset | val@0 | 188 | 0.7418 | 0.8280 | 0.0235 | 0.5334 | 0.5814 | 0.3992 |
| QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-MATCHED_RMS-RMS-FullSub | RMS-FullSub | diagnostic_fixed_subset | val@0 | 188 | 0.7382 | 0.8308 | 0.0152 | 0.5316 | 0.5786 | 0.4057 |
| QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-MATCHED_RMS-RMS-DetailSub | RMS-DetailSub | diagnostic_fixed_subset | val@0 | 188 | 0.7225 | 0.8295 | 0.0145 | 0.5327 | 0.5794 | 0.4039 |
| QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-MATCHED_RMS-RMS-BaseSub | RMS-BaseSub | diagnostic_fixed_subset | val@0 | 188 | 0.7503 | 0.8309 | 0.0187 | 0.5299 | 0.5768 | 0.4068 |

来源：

- `QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-MATCHED_RMS-Base`：`test_result/e2_substitution_probe_v2_e16/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-MATCHED_RMS-RMS-SparseAmp`：`test_result/e2_substitution_probe_v2_e16/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-MATCHED_RMS-RMS-DetailAdd`：`test_result/e2_substitution_probe_v2_e16/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-MATCHED_RMS-RMS-FullSub`：`test_result/e2_substitution_probe_v2_e16/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-MATCHED_RMS-RMS-DetailSub`：`test_result/e2_substitution_probe_v2_e16/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-MATCHED_RMS-RMS-BaseSub`：`test_result/e2_substitution_probe_v2_e16/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。

## QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-NATIVE_ALPHA_1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-NATIVE_ALPHA_1-Base | Base | diagnostic_fixed_subset | val@0 | 200 | 0.7463 | 0.8248 | 0.0183 | 0.5308 | 0.5811 | 0.4167 |
| QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-NATIVE_ALPHA_1-Alpha1-DetailAdd | Alpha1-DetailAdd | diagnostic_fixed_subset | val@0 | 200 | 0.6723 | 0.7942 | 0.0373 | 0.5267 | 0.5845 | 0.3497 |
| QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-NATIVE_ALPHA_1-Alpha1-FullSub | Alpha1-FullSub | diagnostic_fixed_subset | val@0 | 200 | 0.4256 | 0.7549 | 0.0252 | 0.5034 | 0.5579 | 0.2996 |
| QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-NATIVE_ALPHA_1-Alpha1-DetailSub | Alpha1-DetailSub | diagnostic_fixed_subset | val@0 | 200 | 0.4986 | 0.7589 | 0.0177 | 0.5179 | 0.5878 | 0.3247 |

来源：

- `QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-NATIVE_ALPHA_1-Base`：`test_result/e2_substitution_probe_v2_e16/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-NATIVE_ALPHA_1-Alpha1-DetailAdd`：`test_result/e2_substitution_probe_v2_e16/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-NATIVE_ALPHA_1-Alpha1-FullSub`：`test_result/e2_substitution_probe_v2_e16/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-SUBSTITUTION-PROBE-V2-LWPD-E2-E16-NATIVE_ALPHA_1-Alpha1-DetailSub`：`test_result/e2_substitution_probe_v2_e16/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。

## QXS-E2-TARGET-V1-2537BF3FA77A-STRUCTURE

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-TARGET-V1-2537BF3FA77A-STRUCTURE | E2-G 结构张量核查 | diagnostic_fixed_subset | val@0 | 12 |  |

来源：

- `QXS-E2-TARGET-V1-2537BF3FA77A-STRUCTURE`：`test_result/e2_target_coordination_v1/structure_probe/per_image.csv`。

## QXS-E2-TARGET-V1-D1379BAA26A4-E2_E16

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-TARGET-V1-D1379BAA26A4-E2_E16-Oracle-0 | Oracle-0 (e2_e16) | diagnostic_fixed_subset | val@0 | 32 | EN=7.3726, MI=2.8720, FMI=0.5209, PSNR=13.7472, Qabf=0.7858, Nabf=0.0396, AG=20.2932, SF=52.6944, SD=53.3738, CC=0.5467, SCD=1.1221, SSIM=0.4709, MS_SSIM=0.5819, VIF=0.2801 |
| QXS-E2-TARGET-V1-D1379BAA26A4-E2_E16-Oracle-L | Oracle-L (e2_e16) | diagnostic_fixed_subset | val@0 | 32 | EN=7.4033, MI=2.6298, FMI=0.5301, PSNR=14.1714, Qabf=0.7865, Nabf=0.0399, AG=20.3534, SF=52.8224, SD=53.1247, CC=0.5551, SCD=1.1877, SSIM=0.4711, MS_SSIM=0.5870, VIF=0.2745 |

来源：

- `QXS-E2-TARGET-V1-D1379BAA26A4-E2_E16-Oracle-0`：`test_result/e2_target_coordination_v1/oracle_f_l_only/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-TARGET-V1-D1379BAA26A4-E2_E16-Oracle-L`：`test_result/e2_target_coordination_v1/oracle_f_l_only/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。

## QXS-E2-TARGET-V1-D1379BAA26A4-E2_E16_ANCHOR

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-TARGET-V1-D1379BAA26A4-E2_E16_ANCHOR-LWPD-E2-E16 | LWPD-E2-E16 (e2_e16_anchor) | diagnostic_fixed_subset | val@0 | 32 | EN=7.2476, MI=4.6410, FMI=0.7078, PSNR=13.9394, Qabf=0.8216, Nabf=0.0189, AG=18.4460, SF=44.1165, SD=52.5571, CC=0.5656, SCD=1.2561, SSIM=0.5306, MS_SSIM=0.5905, VIF=0.4062 |

来源：

- `QXS-E2-TARGET-V1-D1379BAA26A4-E2_E16_ANCHOR-LWPD-E2-E16`：`test_result/e2_target_coordination_v1/oracle_f_l_only/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。

## QXS-E2-TARGET-V1-D1379BAA26A4-INTENSITY_TARGETS

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-TARGET-V1-D1379BAA26A4-INTENSITY_TARGETS-max | max (intensity_targets) | diagnostic_fixed_subset | val@0 | 32 | EN=6.8760, MI=6.8038, FMI=0.3506, PSNR=13.5765, Qabf=0.6280, Nabf=0.0008, AG=13.0336, SF=35.5611, SD=44.4308, CC=0.6136, SCD=1.4209, SSIM=0.5247, MS_SSIM=0.5955, VIF=0.2781 |
| QXS-E2-TARGET-V1-D1379BAA26A4-INTENSITY_TARGETS-radiometry | radiometry (intensity_targets) | diagnostic_fixed_subset | val@0 | 32 | EN=7.3539, MI=2.4648, FMI=0.5156, PSNR=14.8125, Qabf=0.7527, Nabf=0.0399, AG=18.9529, SF=46.4995, SD=51.1818, CC=0.5948, SCD=1.4255, SSIM=0.5067, MS_SSIM=0.5695, VIF=0.2568 |

来源：

- `QXS-E2-TARGET-V1-D1379BAA26A4-INTENSITY_TARGETS-max`：`test_result/e2_target_coordination_v1/oracle_f_l_only/registry_metrics.json`。
- `QXS-E2-TARGET-V1-D1379BAA26A4-INTENSITY_TARGETS-radiometry`：`test_result/e2_target_coordination_v1/oracle_f_l_only/registry_metrics.json`。

## QXS-E2-TARGET-V1-D1379BAA26A4-MEAN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-TARGET-V1-D1379BAA26A4-MEAN-Oracle-0 | Oracle-0 (mean) | diagnostic_fixed_subset | val@0 | 32 | EN=7.3766, MI=2.0802, FMI=0.4529, PSNR=14.5898, Qabf=0.7440, Nabf=0.0420, AG=20.8537, SF=55.9817, SD=50.3235, CC=0.5775, SCD=1.2982, SSIM=0.4505, MS_SSIM=0.5862, VIF=0.2092 |
| QXS-E2-TARGET-V1-D1379BAA26A4-MEAN-Oracle-L | Oracle-L (mean) | diagnostic_fixed_subset | val@0 | 32 | EN=7.3778, MI=2.1425, FMI=0.4767, PSNR=14.7443, Qabf=0.7497, Nabf=0.0417, AG=20.6984, SF=54.8789, SD=50.6742, CC=0.5794, SCD=1.3192, SSIM=0.4601, MS_SSIM=0.5840, VIF=0.2262 |

来源：

- `QXS-E2-TARGET-V1-D1379BAA26A4-MEAN-Oracle-0`：`test_result/e2_target_coordination_v1/oracle_f_l_only/registry_metrics.json`。
- `QXS-E2-TARGET-V1-D1379BAA26A4-MEAN-Oracle-L`：`test_result/e2_target_coordination_v1/oracle_f_l_only/registry_metrics.json`。

## QXS-E2-TARGET-V1-FF8BC894E6B7-E2_E16

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-TARGET-V1-FF8BC894E6B7-E2_E16-Oracle-0 | Oracle-0 (e2_e16) | diagnostic_fixed_subset | val@0 | 32 | EN=7.3983, MI=2.6338, FMI=0.4865, PSNR=13.6323, Qabf=0.7811, Nabf=0.0406, AG=20.8327, SF=57.0491, SD=53.6509, CC=0.5384, SCD=1.0940, SSIM=0.4483, MS_SSIM=0.5792, VIF=0.2531 |
| QXS-E2-TARGET-V1-FF8BC894E6B7-E2_E16-Oracle-L | Oracle-L (e2_e16) | diagnostic_fixed_subset | val@0 | 32 | EN=7.4185, MI=2.4200, FMI=0.5113, PSNR=14.2301, Qabf=0.7826, Nabf=0.0407, AG=20.8425, SF=56.6723, SD=53.3434, CC=0.5487, SCD=1.1610, SSIM=0.4524, MS_SSIM=0.5863, VIF=0.2561 |

来源：

- `QXS-E2-TARGET-V1-FF8BC894E6B7-E2_E16-Oracle-0`：`test_result/e2_target_coordination_v1/oracle_f_l_1000/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-E2-TARGET-V1-FF8BC894E6B7-E2_E16-Oracle-L`：`test_result/e2_target_coordination_v1/oracle_f_l_1000/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。

## QXS-E2-TARGET-V1-FF8BC894E6B7-E2_E16_ANCHOR

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-TARGET-V1-FF8BC894E6B7-E2_E16_ANCHOR-LWPD-E2-E16 | LWPD-E2-E16 (e2_e16_anchor) | diagnostic_fixed_subset | val@0 | 32 | EN=7.2476, MI=4.6410, FMI=0.7078, PSNR=13.9394, Qabf=0.8216, Nabf=0.0189, AG=18.4460, SF=44.1165, SD=52.5571, CC=0.5656, SCD=1.2561, SSIM=0.5306, MS_SSIM=0.5905, VIF=0.4062 |

来源：

- `QXS-E2-TARGET-V1-FF8BC894E6B7-E2_E16_ANCHOR-LWPD-E2-E16`：`test_result/e2_target_coordination_v1/oracle_f_l_1000/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。

## QXS-E2-TARGET-V1-FF8BC894E6B7-INTENSITY_TARGETS

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-TARGET-V1-FF8BC894E6B7-INTENSITY_TARGETS-max | max (intensity_targets) | diagnostic_fixed_subset | val@0 | 32 | EN=6.8760, MI=6.8038, FMI=0.3506, PSNR=13.5765, Qabf=0.6280, Nabf=0.0008, AG=13.0336, SF=35.5611, SD=44.4308, CC=0.6136, SCD=1.4209, SSIM=0.5247, MS_SSIM=0.5955, VIF=0.2781 |
| QXS-E2-TARGET-V1-FF8BC894E6B7-INTENSITY_TARGETS-radiometry | radiometry (intensity_targets) | diagnostic_fixed_subset | val@0 | 32 | EN=7.3539, MI=2.4648, FMI=0.5156, PSNR=14.8125, Qabf=0.7527, Nabf=0.0399, AG=18.9529, SF=46.4995, SD=51.1818, CC=0.5948, SCD=1.4255, SSIM=0.5067, MS_SSIM=0.5695, VIF=0.2568 |

来源：

- `QXS-E2-TARGET-V1-FF8BC894E6B7-INTENSITY_TARGETS-max`：`test_result/e2_target_coordination_v1/oracle_f_l_1000/registry_metrics.json`。
- `QXS-E2-TARGET-V1-FF8BC894E6B7-INTENSITY_TARGETS-radiometry`：`test_result/e2_target_coordination_v1/oracle_f_l_1000/registry_metrics.json`。

## QXS-E2-TARGET-V1-FF8BC894E6B7-MEAN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-TARGET-V1-FF8BC894E6B7-MEAN-Oracle-0 | Oracle-0 (mean) | diagnostic_fixed_subset | val@0 | 32 | EN=7.4091, MI=2.1630, FMI=0.4257, PSNR=13.9463, Qabf=0.7430, Nabf=0.0431, AG=21.5435, SF=61.3580, SD=51.9430, CC=0.5555, SCD=1.2037, SSIM=0.4252, MS_SSIM=0.5853, VIF=0.2030 |
| QXS-E2-TARGET-V1-FF8BC894E6B7-MEAN-Oracle-L | Oracle-L (mean) | diagnostic_fixed_subset | val@0 | 32 | EN=7.4102, MI=2.1469, FMI=0.4630, PSNR=14.4912, Qabf=0.7495, Nabf=0.0426, AG=21.2110, SF=58.9774, SD=51.9727, CC=0.5655, SCD=1.2618, SSIM=0.4442, MS_SSIM=0.5895, VIF=0.2204 |

来源：

- `QXS-E2-TARGET-V1-FF8BC894E6B7-MEAN-Oracle-0`：`test_result/e2_target_coordination_v1/oracle_f_l_1000/registry_metrics.json`。
- `QXS-E2-TARGET-V1-FF8BC894E6B7-MEAN-Oracle-L`：`test_result/e2_target_coordination_v1/oracle_f_l_1000/registry_metrics.json`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-adamw-adamw_001

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-adamw-adamw_001-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-adamw-adamw_001-adamw_001 | adamw_001 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3533, MI=4.5720, FMI=0.7393, PSNR=13.4460, Qabf=0.8238, Nabf=0.0311, AG=18.8112, SF=44.5661, SD=54.4014, CC=0.5600, SCD=1.5545, SSIM=0.5298, MS_SSIM=0.5706, VIF=0.4158 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-adamw-adamw_001-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-adamw-adamw_001-adamw_001`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-adamw-adamw_002

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-adamw-adamw_002-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-adamw-adamw_002-adamw_002 | adamw_002 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3473, MI=4.5932, FMI=0.7333, PSNR=13.4821, Qabf=0.8243, Nabf=0.0251, AG=18.7298, SF=44.4009, SD=54.0724, CC=0.5598, SCD=1.5409, SSIM=0.5303, MS_SSIM=0.5710, VIF=0.4169 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-adamw-adamw_002-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-adamw-adamw_002-adamw_002`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-adamw-adamw_003

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-adamw-adamw_003-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-adamw-adamw_003-adamw_003 | adamw_003 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3487, MI=4.6153, FMI=0.7126, PSNR=13.4765, Qabf=0.8245, Nabf=0.0240, AG=18.7090, SF=44.3567, SD=53.9887, CC=0.5591, SCD=1.5329, SSIM=0.5303, MS_SSIM=0.5707, VIF=0.4182 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-adamw-adamw_003-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-adamw-adamw_003-adamw_003`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-local_full_band_replace_0.005

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-local_full_band_replace_0.005-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-local_full_band_replace_0.005-local_full_band_replace_0.005 | local_full_band_replace_0.005 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3600, MI=4.4183, FMI=0.7028, PSNR=13.5487, Qabf=0.8233, Nabf=0.0153, AG=18.4551, SF=43.7025, SD=53.6671, CC=0.5621, SCD=1.5718, SSIM=0.5325, MS_SSIM=0.5731, VIF=0.4127 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-local_full_band_replace_0.005-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-local_full_band_replace_0.005-local_full_band_replace_0.005`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-local_full_band_replace_0.010

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-local_full_band_replace_0.010-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-local_full_band_replace_0.010-local_full_band_replace_0.010 | local_full_band_replace_0.010 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3596, MI=4.2860, FMI=0.6803, PSNR=13.6539, Qabf=0.8222, Nabf=0.0119, AG=18.1273, SF=42.9318, SD=52.9172, CC=0.5641, SCD=1.5444, SSIM=0.5346, MS_SSIM=0.5750, VIF=0.4080 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-local_full_band_replace_0.010-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-local_full_band_replace_0.010-local_full_band_replace_0.010`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-low_frequency_coordination_0.005

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-low_frequency_coordination_0.005-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-low_frequency_coordination_0.005-low_frequency_coordination_0.005 | low_frequency_coordination_0.005 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3574, MI=4.3224, FMI=0.7123, PSNR=13.5665, Qabf=0.8239, Nabf=0.0246, AG=18.7305, SF=44.4013, SD=53.8017, CC=0.5635, SCD=1.5719, SSIM=0.5306, MS_SSIM=0.5738, VIF=0.4106 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-low_frequency_coordination_0.005-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-low_frequency_coordination_0.005-low_frequency_coordination_0.005`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-low_frequency_coordination_0.010

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-low_frequency_coordination_0.010-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-low_frequency_coordination_0.010-low_frequency_coordination_0.010 | low_frequency_coordination_0.010 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3578, MI=4.0789, FMI=0.7073, PSNR=13.6894, Qabf=0.8238, Nabf=0.0222, AG=18.6744, SF=44.3158, SD=53.1802, CC=0.5670, SCD=1.5520, SSIM=0.5312, MS_SSIM=0.5768, VIF=0.4025 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-low_frequency_coordination_0.010-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-low_frequency_coordination_0.010-low_frequency_coordination_0.010`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_conditional_gain_0.005

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_conditional_gain_0.005-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_conditional_gain_0.005-optical_conditional_gain_0.005 | optical_conditional_gain_0.005 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3791, MI=4.2713, FMI=0.7428, PSNR=13.4567, Qabf=0.8201, Nabf=0.0319, AG=18.8509, SF=44.6186, SD=54.4857, CC=0.5633, SCD=1.6156, SSIM=0.5339, MS_SSIM=0.5739, VIF=0.3976 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_conditional_gain_0.005-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_conditional_gain_0.005-optical_conditional_gain_0.005`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_conditional_gain_0.010

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_conditional_gain_0.010-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_conditional_gain_0.010-optical_conditional_gain_0.010 | optical_conditional_gain_0.010 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3942, MI=3.9517, FMI=0.7203, PSNR=13.4676, Qabf=0.8131, Nabf=0.0343, AG=18.9371, SF=44.7941, SD=54.5548, CC=0.5661, SCD=1.5872, SSIM=0.5365, MS_SSIM=0.5766, VIF=0.3732 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_conditional_gain_0.010-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_conditional_gain_0.010-optical_conditional_gain_0.010`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_add_0.005

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_add_0.005-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_add_0.005-optical_detail_add_0.005 | optical_detail_add_0.005 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3837, MI=4.2522, FMI=0.7451, PSNR=13.4497, Qabf=0.8213, Nabf=0.0345, AG=18.9376, SF=44.8691, SD=54.6282, CC=0.5632, SCD=1.6273, SSIM=0.5326, MS_SSIM=0.5735, VIF=0.3985 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_add_0.005-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_add_0.005-optical_detail_add_0.005`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_add_0.010

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_add_0.010-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_add_0.010-optical_detail_add_0.010 | optical_detail_add_0.010 | diagnostic_fixed_subset | val@0 | 32 | EN=7.4038, MI=3.9074, FMI=0.7258, PSNR=13.4539, Qabf=0.8159, Nabf=0.0370, AG=19.1022, SF=45.2724, SD=54.8370, CC=0.5660, SCD=1.6042, SSIM=0.5343, MS_SSIM=0.5758, VIF=0.3743 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_add_0.010-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_add_0.010-optical_detail_add_0.010`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_replace_0.005

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_replace_0.005-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_replace_0.005-optical_detail_replace_0.005 | optical_detail_replace_0.005 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3673, MI=4.4732, FMI=0.7369, PSNR=13.5145, Qabf=0.8229, Nabf=0.0131, AG=18.2332, SF=43.1018, SD=53.6969, CC=0.5605, SCD=1.5140, SSIM=0.5332, MS_SSIM=0.5725, VIF=0.4112 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_replace_0.005-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_replace_0.005-optical_detail_replace_0.005`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_replace_0.010

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_replace_0.010-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_replace_0.010-optical_detail_replace_0.010 | optical_detail_replace_0.010 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3719, MI=4.2592, FMI=0.7062, PSNR=13.5833, Qabf=0.8204, Nabf=0.0111, AG=17.6891, SF=41.7466, SD=52.9834, CC=0.5608, SCD=1.4341, SSIM=0.5358, MS_SSIM=0.5742, VIF=0.3999 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_replace_0.010-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-directions-optical_detail_replace_0.010-optical_detail_replace_0.010`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_010

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_010-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_010-oracle_010 | oracle_010 | diagnostic_fixed_subset | val@0 | 32 | EN=7.3931, MI=4.0825, FMI=0.7074, PSNR=13.4355, Qabf=0.8169, Nabf=0.0323, AG=19.1204, SF=44.9993, SD=54.4628, CC=0.5593, SCD=1.4387, SSIM=0.5227, MS_SSIM=0.5700, VIF=0.3857 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_010-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_010-oracle_010`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_025

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_025-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_025-oracle_025 | oracle_025 | diagnostic_fixed_subset | val@0 | 32 | EN=7.4039, MI=3.8635, FMI=0.6652, PSNR=13.4319, Qabf=0.8108, Nabf=0.0336, AG=19.3148, SF=45.6085, SD=54.5311, CC=0.5588, SCD=1.3859, SSIM=0.5172, MS_SSIM=0.5700, VIF=0.3702 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_025-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_025-oracle_025`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_050

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_050-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_050-oracle_050 | oracle_050 | diagnostic_fixed_subset | val@0 | 32 | EN=7.4144, MI=3.6409, FMI=0.6295, PSNR=13.4295, Qabf=0.8057, Nabf=0.0349, AG=19.5066, SF=46.4251, SD=54.6064, CC=0.5581, SCD=1.3484, SSIM=0.5110, MS_SSIM=0.5699, VIF=0.3536 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_050-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_050-oracle_050`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_100

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_100-V2-H | V2-H | diagnostic_fixed_subset | val@0 | 32 | EN=7.3575, MI=4.5738, FMI=0.7575, PSNR=13.4418, Qabf=0.8238, Nabf=0.0287, AG=18.7880, SF=44.4879, SD=54.4329, CC=0.5600, SCD=1.5590, SSIM=0.5299, MS_SSIM=0.5706, VIF=0.4162 |
| QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_100-oracle_100 | oracle_100 | diagnostic_fixed_subset | val@0 | 32 | EN=7.4285, MI=3.3757, FMI=0.6063, PSNR=13.4299, Qabf=0.8009, Nabf=0.0362, AG=19.7520, SF=47.7104, SD=54.7339, CC=0.5573, SCD=1.3185, SSIM=0.5023, MS_SSIM=0.5698, VIF=0.3320 |

来源：

- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_100-V2-H`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-E2-V2H-SUPERVISION-EC5E692253CB-oracle-oracle_100-oracle_100`：`test_result/e2_v2h_supervision_v1/val32_20261203/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。

## QXS-E2-V3-READOUTS-V1-SCENE4880

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-V3-READOUTS-V1-SCENE4880-e2 | Archived pilot E2 | diagnostic_single_scene | val@0 | 1 | 0.8032 | 0.8839 | 0.0274 | 0.5247 | 0.5491 | 0.4230 |
| QXS-E2-V3-READOUTS-V1-SCENE4880-coarse | V3 before local correction | diagnostic_single_scene | val@0 | 1 | 0.7816 | 0.8848 | 0.0235 | 0.5252 | 0.5522 | 0.4159 |
| QXS-E2-V3-READOUTS-V1-SCENE4880-final | V3 after local correction | diagnostic_single_scene | val@0 | 1 | 0.9377 | 0.8836 | 0.0244 | 0.5271 | 0.5521 | 0.4161 |

来源：

- `QXS-E2-V3-READOUTS-V1-SCENE4880-e2`：`test_result/e2_local_correction_v3_readouts_v1/scene4880/e2/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-V3-READOUTS-V1-SCENE4880-coarse`：`test_result/e2_local_correction_v3_readouts_v1/scene4880/coarse/metrics.csv`；checkpoint `models/e2_local_correction_pilot_v3/seed42/epoch_016.pth`。
- `QXS-E2-V3-READOUTS-V1-SCENE4880-final`：`test_result/e2_local_correction_v3_readouts_v1/scene4880/final/metrics.csv`；checkpoint `models/e2_local_correction_pilot_v3/seed42/epoch_016.pth`。

## QXS-E2-V3-READOUTS-V1-VAL64

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-E2-V3-READOUTS-V1-VAL64-e2 | Archived pilot E2 | development_validation | val@0 | 64 | 0.6306 | 0.7890 | 0.0319 | 0.5293 | 0.5870 | 0.3353 |
| QXS-E2-V3-READOUTS-V1-VAL64-coarse | V3 before local correction | development_validation | val@0 | 64 | 0.6365 | 0.7821 | 0.0313 | 0.5278 | 0.5904 | 0.3279 |
| QXS-E2-V3-READOUTS-V1-VAL64-final | V3 after local correction | development_validation | val@0 | 64 | 0.6270 | 0.7820 | 0.0341 | 0.5310 | 0.5911 | 0.3286 |

来源：

- `QXS-E2-V3-READOUTS-V1-VAL64-e2`：`test_result/e2_local_correction_v3_readouts_v1/val64/e2/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-E2-V3-READOUTS-V1-VAL64-coarse`：`test_result/e2_local_correction_v3_readouts_v1/val64/coarse/metrics.csv`；checkpoint `models/e2_local_correction_pilot_v3/seed42/epoch_016.pth`。
- `QXS-E2-V3-READOUTS-V1-VAL64-final`：`test_result/e2_local_correction_v3_readouts_v1/val64/final/metrics.csv`；checkpoint `models/e2_local_correction_pilot_v3/seed42/epoch_016.pth`。

## QXS-F2-FEEDBACK-VAL1-E681C2D3E607

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-F2-FEEDBACK-VAL1-E681C2D3E607 | Frozen E2 F2 feedback probe | diagnostic_fixed_subset | val@0 | 1 | feedback_audit_contrast_change=1.8099 |

来源：

- `QXS-F2-FEEDBACK-VAL1-E681C2D3E607`：`test_result/f2_feedback_v1/scene4880_nonwrap/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## QXS-FULL-LOCAL-EXCHANGE-EPOCH008-VAL64

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-FULL-LOCAL-EXCHANGE-EPOCH008-VAL64-e2 | Scratch LWPD E2 with optical Base anchor and zero-initialized correction, epoch 8 | development_validation | val@0 | 64 | 0.6901 | 0.8083 | 0.0326 | 0.5319 | 0.5830 | 0.3813 |
| QXS-FULL-LOCAL-EXCHANGE-EPOCH008-VAL64-candidate | 光学 Base E2＋可拒配的局部 Detail 交换, epoch 8 | development_validation | val@0 | 64 | 0.6902 | 0.8099 | 0.0324 | 0.5311 | 0.5816 | 0.3816 |

来源：

- `QXS-FULL-LOCAL-EXCHANGE-EPOCH008-VAL64-e2`：`test_result/e2_full_local_exchange_epoch_comparison_v1/val64/epoch_008/e2/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_008.pth`。
- `QXS-FULL-LOCAL-EXCHANGE-EPOCH008-VAL64-candidate`：`test_result/e2_full_local_exchange_epoch_comparison_v1/val64/epoch_008/candidate/metrics.csv`；checkpoint `models/e2_local_correspondence_full_v1/seed42/epoch_008.pth`。

## QXS-FULL-LOCAL-EXCHANGE-EPOCH012-VAL64

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-FULL-LOCAL-EXCHANGE-EPOCH012-VAL64-e2 | Scratch LWPD E2 with optical Base anchor and zero-initialized correction, epoch 12 | development_validation | val@0 | 64 | 0.7138 | 0.8160 | 0.0169 | 0.5295 | 0.5807 | 0.3914 |
| QXS-FULL-LOCAL-EXCHANGE-EPOCH012-VAL64-candidate | 光学 Base E2＋可拒配的局部 Detail 交换, epoch 12 | development_validation | val@0 | 64 | 0.7252 | 0.8166 | 0.0389 | 0.5288 | 0.5778 | 0.3903 |

来源：

- `QXS-FULL-LOCAL-EXCHANGE-EPOCH012-VAL64-e2`：`test_result/e2_full_local_exchange_epoch_comparison_v1/val64/epoch_012/e2/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_012.pth`。
- `QXS-FULL-LOCAL-EXCHANGE-EPOCH012-VAL64-candidate`：`test_result/e2_full_local_exchange_epoch_comparison_v1/val64/epoch_012/candidate/metrics.csv`；checkpoint `models/e2_local_correspondence_full_v1/seed42/epoch_012.pth`。

## QXS-FULL-LOCAL-EXCHANGE-EPOCH016-VAL64

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-FULL-LOCAL-EXCHANGE-EPOCH016-VAL64-e2 | Scratch LWPD E2 with optical Base anchor and zero-initialized correction, epoch 16 | development_validation | val@0 | 64 | 0.7062 | 0.8187 | 0.0188 | 0.5288 | 0.5794 | 0.3962 |
| QXS-FULL-LOCAL-EXCHANGE-EPOCH016-VAL64-candidate | 光学 Base E2＋可拒配的局部 Detail 交换, epoch 16 | development_validation | val@0 | 64 | 0.7256 | 0.8198 | 0.0255 | 0.5282 | 0.5790 | 0.3949 |

来源：

- `QXS-FULL-LOCAL-EXCHANGE-EPOCH016-VAL64-e2`：`test_result/e2_full_local_exchange_epoch_comparison_v1/val64/epoch_016/e2/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-FULL-LOCAL-EXCHANGE-EPOCH016-VAL64-candidate`：`test_result/e2_full_local_exchange_epoch_comparison_v1/val64/epoch_016/candidate/metrics.csv`；checkpoint `models/e2_local_correspondence_full_v1/seed42/epoch_016.pth`。

## QXS-FULL-LOCAL-EXCHANGE-TRAINING-CURVE-V1-SCENE4

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-FULL-LOCAL-EXCHANGE-TRAINING-CURVE-V1-SCENE4 | Full E2 vs local exchange frozen fusion-epoch trajectory | diagnostic_single_scene | val@0 | 1 | fusion_epochs=12.0000, lower_nabf_epochs=6.0000, jointly_better_epochs=3.0000 |

来源：

- `QXS-FULL-LOCAL-EXCHANGE-TRAINING-CURVE-V1-SCENE4`：`test_result/e2_local_exchange_training_curve_v1/scene4/summary.json`；checkpoint `models/e2_local_correspondence_full_v1/seed42/epoch_016.pth`。

## QXS-HCFDR-V1-FROZEN-H2-SEED42-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-HCFDR-V1-FROZEN-H2-SEED42-TRAIN8000 | 冻结 H-CFDR | training_complete | train@0 | 8000 | train_loss=0.7648 |

来源：

- `QXS-HCFDR-V1-FROZEN-H2-SEED42-TRAIN8000`：`models/e2_hcfdr_v1_frozen/seed42/H2/history.csv`；checkpoint `models/e2_hcfdr_v1_frozen/seed42/H2/epoch_002.pth`。

## QXS-HCFDR-V1-FROZEN-H2-SEED42-TRAIN8000-EPOCH04

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-HCFDR-V1-FROZEN-H2-SEED42-TRAIN8000-EPOCH04 | 冻结 H-CFDR | training_complete | train@0 | 8000 | train_loss=0.7548 |

来源：

- `QXS-HCFDR-V1-FROZEN-H2-SEED42-TRAIN8000-EPOCH04`：`models/e2_hcfdr_v1_frozen/seed42/to_epoch_004/H2/history.csv`；checkpoint `models/e2_hcfdr_v1_frozen/seed42/to_epoch_004/H2/epoch_004.pth`。

## QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH02-REF-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH02-REF-FMI-H0 | 光学 Base 锚定 E2 | development_validation | val@0 | 1000 | 0.6888 | 0.8158 | 0.0189 | 0.5280 | 0.5858 | 0.3933 |
| QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH02-REF-FMI-H1 | 冻结 CFDR V2.1（CF2） | development_validation | val@0 | 1000 | 0.7305 | 0.8151 | 0.0144 | 0.5269 | 0.5854 | 0.4092 |
| QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH02-REF-FMI-H2 | 冻结 H-CFDR | development_validation | val@0 | 1000 | 0.7305 | 0.8151 | 0.0144 | 0.5270 | 0.5854 | 0.4092 |

来源：

- `QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH02-REF-FMI-H0`：`test_result/e2_hcfdr_v1_frozen/val1000/epoch_002/registry_metrics.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH02-REF-FMI-H1`：`test_result/e2_hcfdr_v1_frozen/val1000/epoch_002/registry_metrics.json`；checkpoint `models/e2_cfdr_v21_frozen/seed42/CF2/epoch_002.pth`。
- `QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH02-REF-FMI-H2`：`test_result/e2_hcfdr_v1_frozen/val1000/epoch_002/registry_metrics.json`；checkpoint `models/e2_hcfdr_v1_frozen/seed42/H2/epoch_002.pth`。

## QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH04-JOINT-REF-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH04-JOINT-REF-FMI-CF0 | 光学 Base 锚定 E2 | development_validation | val@0 | 1000 | 0.6888 | 0.8158 | 0.0189 | 0.5280 | 0.5858 | 0.3933 |
| QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH04-JOINT-REF-FMI-CF1 | 冻结 CF0 + CF1 原位加权 | development_validation | val@0 | 1000 | 0.7301 | 0.8154 | 0.0152 | 0.5262 | 0.5853 | 0.4091 |
| QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH04-JOINT-REF-FMI-CF2 | 冻结 CF0 + CF2 动态邻域 | development_validation | val@0 | 1000 | 0.7301 | 0.8154 | 0.0151 | 0.5262 | 0.5853 | 0.4091 |
| QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH04-JOINT-REF-FMI-H2 | 冻结 CF0 + H-CFDR | development_validation | val@0 | 1000 | 0.7302 | 0.8153 | 0.0151 | 0.5264 | 0.5853 | 0.4092 |
| QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH04-JOINT-REF-FMI-CF1_E02 | 冻结 CF0 + CF1 原位加权 第 2 轮 | development_validation | val@0 | 1000 | 0.7306 | 0.8151 | 0.0145 | 0.5269 | 0.5854 | 0.4091 |
| QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH04-JOINT-REF-FMI-CF2_E02 | 冻结 CF0 + CF2 动态邻域 第 2 轮 | development_validation | val@0 | 1000 | 0.7305 | 0.8151 | 0.0144 | 0.5269 | 0.5854 | 0.4092 |
| QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH04-JOINT-REF-FMI-H2_E02 | 冻结 CF0 + H-CFDR 第 2 轮 | development_validation | val@0 | 1000 | 0.7305 | 0.8151 | 0.0144 | 0.5270 | 0.5854 | 0.4092 |

来源：

- `QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH04-JOINT-REF-FMI-CF0`：`test_result/e2_hcfdr_v1_frozen/val1000/epoch_004_joint_v1/registry_metrics.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH04-JOINT-REF-FMI-CF1`：`test_result/e2_hcfdr_v1_frozen/val1000/epoch_004_joint_v1/registry_metrics.json`；checkpoint `models/e2_cfdr_v21_frozen/seed42/to_epoch_004/CF1/epoch_004.pth`。
- `QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH04-JOINT-REF-FMI-CF2`：`test_result/e2_hcfdr_v1_frozen/val1000/epoch_004_joint_v1/registry_metrics.json`；checkpoint `models/e2_cfdr_v21_frozen/seed42/to_epoch_004/CF2/epoch_004.pth`。
- `QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH04-JOINT-REF-FMI-H2`：`test_result/e2_hcfdr_v1_frozen/val1000/epoch_004_joint_v1/registry_metrics.json`；checkpoint `models/e2_hcfdr_v1_frozen/seed42/to_epoch_004/H2/epoch_004.pth`。
- `QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH04-JOINT-REF-FMI-CF1_E02`：`test_result/e2_hcfdr_v1_frozen/val1000/epoch_004_joint_v1/registry_metrics.json`；checkpoint `models/e2_cfdr_v21_frozen/seed42/CF1/epoch_002.pth`。
- `QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH04-JOINT-REF-FMI-CF2_E02`：`test_result/e2_hcfdr_v1_frozen/val1000/epoch_004_joint_v1/registry_metrics.json`；checkpoint `models/e2_cfdr_v21_frozen/seed42/CF2/epoch_002.pth`。
- `QXS-HCFDR-V1-FROZEN-SEED42-VAL1000-EPOCH04-JOINT-REF-FMI-H2_E02`：`test_result/e2_hcfdr_v1_frozen/val1000/epoch_004_joint_v1/registry_metrics.json`；checkpoint `models/e2_hcfdr_v1_frozen/seed42/H2/epoch_002.pth`。

## QXS-ICCR-V2-VAL200-OFFSET200

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-ICCR-V2-VAL200-OFFSET200-LWPD-E2-E16 | LWPD-E2-E16 | development_validation | val@200 | 200 | EN=7.3947, MI=5.6433, FMI=0.9321, PSNR=14.2680, Qabf=0.8835, Nabf=0.0108, AG=21.7916, SF=50.7549, SD=58.2789, CC=0.5051, SCD=1.0658, SSIM=0.5299, MS_SSIM=0.5609, VIF=0.4832, MI_O=0.4451, MI_S=5.1982, VIF_O=0.0157, VIF_S=0.9507, SSIM_O=0.0647, SSIM_S=0.9950, MS_SSIM_O=0.1226, MS_SSIM_S=0.9993, CC_O=0.0108, CC_S=0.9994, SCD_O=0.1661, SCD_S=0.8997, PSNR_O=11.2730, PSNR_S=39.7654 |
| QXS-ICCR-V2-VAL200-OFFSET200-E2-FT | E2-FT | development_validation | val@200 | 200 | EN=7.3951, MI=5.6876, FMI=0.9224, PSNR=14.2110, Qabf=0.8837, Nabf=0.0249, AG=21.9521, SF=51.0293, SD=58.7342, CC=0.5043, SCD=1.0358, SSIM=0.5292, MS_SSIM=0.5597, VIF=0.4828, MI_O=0.4461, MI_S=5.2415, VIF_O=0.0156, VIF_S=0.9499, SSIM_O=0.0637, SSIM_S=0.9947, MS_SSIM_O=0.1201, MS_SSIM_S=0.9994, CC_O=0.0092, CC_S=0.9994, SCD_O=0.1353, SCD_S=0.9005, PSNR_O=11.2181, PSNR_S=39.1869 |
| QXS-ICCR-V2-VAL200-OFFSET200-E2-G50 | E2-G50 | development_validation | val@200 | 200 | EN=7.3799, MI=5.3788, FMI=0.9258, PSNR=14.2867, Qabf=0.8842, Nabf=0.0257, AG=21.9826, SF=51.1878, SD=58.3685, CC=0.5060, SCD=1.0794, SSIM=0.5281, MS_SSIM=0.5607, VIF=0.4774, MI_O=0.4420, MI_S=4.9368, VIF_O=0.0157, VIF_S=0.9390, SSIM_O=0.0664, SSIM_S=0.9898, MS_SSIM_O=0.1231, MS_SSIM_S=0.9986, CC_O=0.0129, CC_S=0.9991, SCD_O=0.1790, SCD_S=0.9004, PSNR_O=11.3194, PSNR_S=37.2805 |
| QXS-ICCR-V2-VAL200-OFFSET200-E2-G20 | E2-G20 | development_validation | val@200 | 200 | EN=7.3355, MI=4.3133, FMI=0.8319, PSNR=14.5721, Qabf=0.8829, Nabf=0.0195, AG=21.8413, SF=50.9776, SD=55.8721, CC=0.5224, SCD=1.2035, SSIM=0.5178, VIF=0.4325, MI_O=0.4462, MI_S=3.8670, VIF_O=0.0194, VIF_S=0.8456, SSIM_O=0.0865, SSIM_S=0.9490, MS_SSIM_O=0.1543, CC_O=0.0634, CC_S=0.9815, SCD_O=0.3057, SCD_S=0.8979, PSNR_O=12.1499, PSNR_S=29.6687 |
| QXS-ICCR-V2-VAL200-OFFSET200-R3 | R3 | development_validation | val@200 | 200 | EN=7.1573, MI=3.5306, FMI=0.6074, PSNR=16.1056, Qabf=0.8553, Nabf=0.0000, AG=16.4993, SF=38.4148, SD=45.2161, CC=0.5710, SCD=1.3127, SSIM=0.5353, MS_SSIM=0.5996, VIF=0.3661, MI_O=0.6783, MI_S=2.8522, VIF_O=0.0266, VIF_S=0.7057, SSIM_O=0.1408, SSIM_S=0.9298, MS_SSIM_O=0.2450, MS_SSIM_S=0.9495, CC_O=0.1549, CC_S=0.9871, SCD_O=0.4114, SCD_S=0.9012, PSNR_O=13.5524, PSNR_S=23.1002 |
| QXS-ICCR-V2-VAL200-OFFSET200-R4 | R4 | development_validation | val@200 | 200 | EN=6.7310, MI=2.4449, FMI=0.3543, PSNR=17.0755, Qabf=0.4626, Nabf=0.0000, AG=11.2523, SF=25.8961, SD=33.1389, CC=0.6581, SCD=1.3124, SSIM=0.5186, MS_SSIM=0.6214, VIF=0.2490, MI_O=0.8026, MI_S=1.6423, VIF_O=0.0615, VIF_S=0.4365, SSIM_O=0.2970, SSIM_S=0.7403, MS_SSIM_O=0.4536, MS_SSIM_S=0.7669, CC_O=0.4143, CC_S=0.9019, SCD_O=0.4111, SCD_S=0.9013, PSNR_O=17.0693, PSNR_S=17.0818 |
| QXS-ICCR-V2-VAL200-OFFSET200-R5 | R5 | development_validation | val@200 | 200 | EN=6.5288, MI=2.2138, FMI=0.2020, PSNR=16.1065, Qabf=0.1146, Nabf=0.0000, AG=6.4257, SF=14.0744, SD=26.0264, CC=0.6908, SCD=1.3122, SSIM=0.5178, MS_SSIM=0.6295, VIF=0.1937, MI_O=1.3472, MI_S=0.8666, VIF_O=0.1970, VIF_S=0.1905, SSIM_O=0.6061, SSIM_S=0.4295, MS_SSIM_O=0.7648, CC_O=0.7929, CC_S=0.5886, SCD_O=0.4110, SCD_S=0.9012, PSNR_O=23.0957, PSNR_S=13.5539 |
| QXS-ICCR-V2-VAL200-OFFSET200-R6 | R6 | development_validation | val@200 | 200 | EN=7.3195, MI=4.3632, FMI=0.7873, PSNR=15.1010, Qabf=0.8828, Nabf=0.0002, AG=19.6237, SF=45.6878, SD=52.5800, CC=0.5301, SCD=1.2860, SSIM=0.5347, MS_SSIM=0.5789, VIF=0.4400, MI_O=0.4920, MI_S=3.8712, VIF_O=0.0188, VIF_S=0.8611, SSIM_O=0.0915, SSIM_S=0.9779, MS_SSIM_O=0.1673, MS_SSIM_S=0.9897, CC_O=0.0628, CC_S=0.9974, SCD_O=0.3863, SCD_S=0.8997, PSNR_O=12.1881, PSNR_S=29.1529 |
| QXS-ICCR-V2-VAL200-OFFSET200-R7 | R7 | development_validation | val@200 | 200 | EN=7.2219, MI=3.5740, FMI=0.6554, PSNR=15.8750, Qabf=0.8718, Nabf=0.0001, AG=17.4735, SF=40.6376, SD=47.0773, CC=0.5589, SCD=1.3007, SSIM=0.5350, MS_SSIM=0.5939, VIF=0.3847, MI_O=0.5331, MI_S=3.0409, VIF_O=0.0237, VIF_S=0.7456, SSIM_O=0.1261, SSIM_S=0.9439, MS_SSIM_O=0.2210, MS_SSIM_S=0.9634, CC_O=0.1270, CC_S=0.9908, SCD_O=0.4010, SCD_S=0.8997, PSNR_O=13.2111, PSNR_S=24.1721 |
| QXS-ICCR-V2-VAL200-OFFSET200-R8 | R8 | development_validation | val@200 | 200 | EN=7.1097, MI=3.0352, FMI=0.5343, PSNR=16.5173, Qabf=0.8274, Nabf=0.0001, AG=15.3446, SF=35.6116, SD=41.8469, CC=0.5913, SCD=1.3051, SSIM=0.5316, MS_SSIM=0.6058, VIF=0.3330, MI_O=0.5813, MI_S=2.4539, VIF_O=0.0313, VIF_S=0.6348, SSIM_O=0.1706, SSIM_S=0.8926, MS_SSIM_O=0.2864, MS_SSIM_S=0.9172, CC_O=0.2066, CC_S=0.9759, SCD_O=0.4054, SCD_S=0.8997, PSNR_O=14.3709, PSNR_S=21.0072 |
| QXS-ICCR-V2-VAL200-OFFSET200-R9 | R9 | development_validation | val@200 | 200 | EN=6.9888, MI=2.6361, FMI=0.4525, PSNR=16.9393, Qabf=0.6954, Nabf=0.0001, AG=13.2447, SF=30.6212, SD=37.0013, CC=0.6263, SCD=1.3072, SSIM=0.5254, MS_SSIM=0.6147, VIF=0.2867, MI_O=0.6487, MI_S=1.9874, VIF_O=0.0433, VIF_S=0.5301, SSIM_O=0.2281, SSIM_S=0.8226, MS_SSIM_O=0.3659, MS_SSIM_S=0.8487, CC_O=0.3055, CC_S=0.9471, SCD_O=0.4075, SCD_S=0.8997, PSNR_O=15.7098, PSNR_S=18.6883 |
| QXS-ICCR-V2-VAL200-OFFSET200-R10 | R10 | development_validation | val@200 | 200 | EN=6.7342, MI=2.1498, FMI=0.2744, PSNR=16.8652, Qabf=0.2356, Nabf=0.0000, AG=9.1895, SF=20.8512, SD=29.1708, CC=0.6882, SCD=1.3091, SSIM=0.5119, MS_SSIM=0.6257, VIF=0.2138, MI_O=0.9041, MI_S=1.2457, VIF_O=0.0959, VIF_S=0.3317, SSIM_O=0.4009, SSIM_S=0.6228, MS_SSIM_O=0.5744, MS_SSIM_S=0.6434, CC_O=0.5690, CC_S=0.8075, SCD_O=0.4094, SCD_S=0.8997, PSNR_O=19.2313, PSNR_S=15.3473 |

来源：

- `QXS-ICCR-V2-VAL200-OFFSET200-LWPD-E2-E16`：`test_result/e2_iccr_validation_v2/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-ICCR-V2-VAL200-OFFSET200-E2-FT`：`test_result/e2_iccr_validation_v2/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-FT/epoch_001.pth`。
- `QXS-ICCR-V2-VAL200-OFFSET200-E2-G50`：`test_result/e2_iccr_validation_v2/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G50/epoch_001.pth`。
- `QXS-ICCR-V2-VAL200-OFFSET200-E2-G20`：`test_result/e2_iccr_validation_v2/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G20/epoch_001.pth`。
- `QXS-ICCR-V2-VAL200-OFFSET200-R3`：`test_result/e2_iccr_validation_v2/val200/offset200/registry_metrics.json`。
- `QXS-ICCR-V2-VAL200-OFFSET200-R4`：`test_result/e2_iccr_validation_v2/val200/offset200/registry_metrics.json`。
- `QXS-ICCR-V2-VAL200-OFFSET200-R5`：`test_result/e2_iccr_validation_v2/val200/offset200/registry_metrics.json`。
- `QXS-ICCR-V2-VAL200-OFFSET200-R6`：`test_result/e2_iccr_validation_v2/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-ICCR-V2-VAL200-OFFSET200-R7`：`test_result/e2_iccr_validation_v2/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-ICCR-V2-VAL200-OFFSET200-R8`：`test_result/e2_iccr_validation_v2/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-ICCR-V2-VAL200-OFFSET200-R9`：`test_result/e2_iccr_validation_v2/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-ICCR-V2-VAL200-OFFSET200-R10`：`test_result/e2_iccr_validation_v2/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。

## QXS-ICCR-V2-VAL200-OFFSET200-R1-SOURCE

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-ICCR-V2-VAL200-OFFSET200-R1 | R1 | development_validation | val@200 | 200 | EN=6.5331, MI=6.9838, FMI=0.2641, PSNR=14.0657, Qabf=0.1296, Nabf=0.0000, AG=3.6940, SF=7.6116, SD=28.0246, CC=0.5019, SSIM=0.5292, MS_SSIM=0.5588, VIF=0.5042, MI_O=6.5331, MI_S=0.4508, VIF_O=1.0000, VIF_S=0.0084, SSIM_O=1.0000, SSIM_S=0.0584, MS_SSIM_O=1.0000, MS_SSIM_S=0.1175, CC_O=1.0000, CC_S=0.0038, SCD_O=0.4108, PSNR_S=11.0554 |

来源：

- `QXS-ICCR-V2-VAL200-OFFSET200-R1`：`test_result/e2_iccr_validation_v2/val200/offset200/registry_metrics.json`。

## QXS-ICCR-V2-VAL200-OFFSET200-R2-SOURCE

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-ICCR-V2-VAL200-OFFSET200-R2 | R2 | development_validation | val@200 | 200 | EN=7.3278, MI=7.7786, FMI=1.0251, PSNR=14.0657, Qabf=0.8824, Nabf=0.0000, AG=21.9071, SF=51.1270, SD=59.3969, CC=0.5019, SSIM=0.5292, MS_SSIM=0.5588, VIF=0.5078, MI_O=0.4508, MI_S=7.3278, VIF_O=0.0156, VIF_S=1.0000, SSIM_O=0.0584, SSIM_S=1.0000, MS_SSIM_O=0.1175, MS_SSIM_S=1.0000, CC_O=0.0038, CC_S=1.0000, SCD_S=0.9011, PSNR_O=11.0554 |

来源：

- `QXS-ICCR-V2-VAL200-OFFSET200-R2`：`test_result/e2_iccr_validation_v2/val200/offset200/registry_metrics.json`。

## QXS-LOCAL-EXCHANGE-SCALE-V1-SCENE4-full

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LOCAL-EXCHANGE-SCALE-V1-SCENE4-full | full fixed local exchange on/off | diagnostic_single_scene | val@0 | 1 | full_on_minus_off_nabf=-0.0002 |

来源：

- `QXS-LOCAL-EXCHANGE-SCALE-V1-SCENE4-full`：`test_result/e2_local_exchange_scale_diagnosis_v1/scene4/summary.json`；checkpoint `models/e2_local_correspondence_full_v1/seed42/epoch_016.pth`。

## QXS-LOCAL-EXCHANGE-SCALE-V1-SCENE4-pilot

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LOCAL-EXCHANGE-SCALE-V1-SCENE4-pilot | pilot fixed local exchange on/off | diagnostic_single_scene | val@0 | 1 | pilot_on_minus_off_nabf=0.0005 |

来源：

- `QXS-LOCAL-EXCHANGE-SCALE-V1-SCENE4-pilot`：`test_result/e2_local_exchange_scale_diagnosis_v1/scene4/summary.json`；checkpoint `models/e2_scratch_local_correspondence_pilot_v1/seed42/epoch_016.pth`。

## QXS-LWPD-CORRECTION-CONTRIBUTION-val1000_seed42

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-CORRECTION-CONTRIBUTION-val1000_seed42-bg-a1 | bg-a1 regional correction intervention | diagnostic_fixed_subset | val@0 | 1000 |  |
| QXS-LWPD-CORRECTION-CONTRIBUTION-val1000_seed42-bg-a2 | bg-a2 regional correction intervention | diagnostic_fixed_subset | val@0 | 1000 |  |

来源：

- `QXS-LWPD-CORRECTION-CONTRIBUTION-val1000_seed42-bg-a1`：`test_result/lwpd_correction_contribution_v1/val1000_seed42/ablation_pairs.csv`；checkpoint `models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a1_full8000_e016_seed42_v1/epoch_016.pth`。
- `QXS-LWPD-CORRECTION-CONTRIBUTION-val1000_seed42-bg-a2`：`test_result/lwpd_correction_contribution_v1/val1000_seed42/ablation_pairs.csv`；checkpoint `models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a2_full8000_e016_seed42_v1/epoch_016.pth`。

## QXS-LWPD-E2-BASE-DETAIL-GUIDANCE-V1-ASSOCIATION-TRAIN8000-VAL64

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E2-BASE-DETAIL-GUIDANCE-V1-ASSOCIATION-TRAIN8000-VAL64 | E2 Base–Detail 关联与门控互补 | diagnostic_fixed_subset | val@0 | 64 | optical_fine_Base_conditioned_Detail_recall=-0.0742, optical_coarse_Base_conditioned_Detail_recall=-0.0620, sar_fine_Base_conditioned_Detail_recall=0.0215, sar_coarse_Base_conditioned_Detail_recall=0.0289, optical_LH_Base_complement_shared_proxy=0.0343, optical_HL_Base_complement_shared_proxy=0.0335, optical_HH_Base_complement_shared_proxy=0.0356, sar_LH_Base_complement_shared_proxy=0.0370, sar_HL_Base_complement_shared_proxy=0.0370, sar_HH_Base_complement_shared_proxy=0.0369 |

来源：

- `QXS-LWPD-E2-BASE-DETAIL-GUIDANCE-V1-ASSOCIATION-TRAIN8000-VAL64`：`test_result/lwpd_base_detail_guidance_v1/train8000_val64_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。

## QXS-LWPD-E2-BASE-DETAIL-GUIDANCE-V1-CONTRIBUTION-TRAIN8000-VAL64

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E2-BASE-DETAIL-GUIDANCE-V1-CONTRIBUTION-TRAIN8000-VAL64 | E2 Detail 同剂量区域反事实 | diagnostic_fixed_subset | val@0 | 64 | optical_shared_matched_local_edge_loss=0.0034, optical_own_only_matched_local_edge_loss=0.0010, optical_uncertain_matched_local_edge_loss=0.0013, sar_shared_matched_local_edge_loss=0.0096, sar_own_only_matched_local_edge_loss=0.0031, sar_uncertain_matched_local_edge_loss=0.0068, SAR_shared_minus_uncertain_matched_VIF=-0.0008, SAR_own_only_minus_uncertain_matched_VIF=-0.0005 |

来源：

- `QXS-LWPD-E2-BASE-DETAIL-GUIDANCE-V1-CONTRIBUTION-TRAIN8000-VAL64`：`test_result/lwpd_base_detail_guidance_v1/train8000_val64_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。

## QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-TEST1000-OFFSET0

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-TEST1000-OFFSET0-LWPD-E2-E16 | LWPD-E2-E16 | development_validation | test@0 | 1000 | MI_O=1.1197, MI_S=3.4429, VIF_O=0.1486, VIF_S=0.6478, SSIM_O=0.3116, SSIM_S=0.7431, MS_SSIM_O=0.4500, MS_SSIM_S=0.7974, CC_O=0.3398, CC_S=0.7890, SCD_O=0.4243, SCD_S=0.8361, PSNR_O=14.9400, PSNR_S=27.9912, MI_O_minus_S=-2.3231, VIF_O_minus_S=-0.4991, SSIM_O_minus_S=-0.4315, MS_SSIM_O_minus_S=-0.3260, CC_O_minus_S=-0.4492, SCD_O_minus_S=-0.4118, PSNR_O_minus_S=-13.0513 |
| QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-TEST1000-OFFSET0-U2Fusion | U2Fusion | development_validation | test@0 | 1000 | MI_O=1.0647, MI_S=1.2505, VIF_O=0.1356, VIF_S=0.3229, SSIM_O=0.4379, SSIM_S=0.6201, MS_SSIM_O=0.5915, MS_SSIM_S=0.7057, CC_O=0.5882, CC_S=0.7788, SCD_O=0.5497, SCD_S=0.7690, PSNR_O=16.2537, PSNR_S=16.2268, MI_O_minus_S=-0.1858, VIF_O_minus_S=-0.1873, SSIM_O_minus_S=-0.1822, MS_SSIM_O_minus_S=-0.1147, CC_O_minus_S=-0.1907, SCD_O_minus_S=-0.2194, PSNR_O_minus_S=0.0268 |
| QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-TEST1000-OFFSET0-Laplacian | Laplacian | development_validation | test@0 | 1000 | MI_O=0.9567, MI_S=0.9522, VIF_O=0.1393, VIF_S=0.2793, SSIM_O=0.3758, SSIM_S=0.6224, MS_SSIM_O=0.5457, MS_SSIM_S=0.6261, CC_O=0.5996, CC_S=0.6366, SCD_O=0.7103, SCD_S=0.8217, PSNR_O=16.3243, PSNR_S=12.5139, MI_O_minus_S=0.0045, VIF_O_minus_S=-0.1400, SSIM_O_minus_S=-0.2466, MS_SSIM_O_minus_S=-0.0876, CC_O_minus_S=-0.0370, SCD_O_minus_S=-0.1114, PSNR_O_minus_S=3.8103 |
| QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-TEST1000-OFFSET0-SwinFusion | SwinFusion | development_validation | test@0 | 1000 | MI_O=2.2805, MI_S=0.9227, VIF_O=0.3421, VIF_S=0.1642, SSIM_O=0.6208, SSIM_S=0.4556, MS_SSIM_O=0.7288, MS_SSIM_S=0.5513, CC_O=0.7157, CC_S=0.5766, SCD_O=0.6951, SCD_S=0.8711, PSNR_O=20.1954, PSNR_S=12.1193, MI_O_minus_S=1.3578, VIF_O_minus_S=0.1778, SSIM_O_minus_S=0.1652, MS_SSIM_O_minus_S=0.1828, CC_O_minus_S=0.1391, SCD_O_minus_S=-0.1761, PSNR_O_minus_S=8.0761 |
| QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-TEST1000-OFFSET0-MLFuse | MLFuse | development_validation | test@0 | 1000 | MI_O=1.1272, MI_S=1.1249, VIF_O=0.1714, VIF_S=0.2561, SSIM_O=0.4766, SSIM_S=0.6128, MS_SSIM_O=0.6457, MS_SSIM_S=0.6586, CC_O=0.6038, CC_S=0.7074, SCD_O=0.6185, SCD_S=0.8182, PSNR_O=16.9939, PSNR_S=15.4084, MI_O_minus_S=0.0024, VIF_O_minus_S=-0.0847, SSIM_O_minus_S=-0.1362, MS_SSIM_O_minus_S=-0.0048, CC_O_minus_S=-0.1036, SCD_O_minus_S=-0.1997, PSNR_O_minus_S=1.5855 |

来源：

- `QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-TEST1000-OFFSET0-LWPD-E2-E16`：`test_result/lwpd_e2_baseline_diagnostics_v1/test1000/sourcewise/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-TEST1000-OFFSET0-U2Fusion`：`test_result/lwpd_e2_baseline_diagnostics_v1/test1000/sourcewise/registry_metrics.json`；checkpoint `../comparation/U2Fusion-main/model/model.pth`。
- `QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-TEST1000-OFFSET0-Laplacian`：`test_result/lwpd_e2_baseline_diagnostics_v1/test1000/sourcewise/registry_metrics.json`。
- `QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-TEST1000-OFFSET0-SwinFusion`：`test_result/lwpd_e2_baseline_diagnostics_v1/test1000/sourcewise/registry_metrics.json`；checkpoint `D:/#imageInfusion/comparation/upstream/swinfusion/Model/Infrared_Visible_Fusion/Infrared_Visible_Fusion/models/10000_E.pth`。
- `QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-TEST1000-OFFSET0-MLFuse`：`test_result/lwpd_e2_baseline_diagnostics_v1/test1000/sourcewise/registry_metrics.json`；checkpoint `D:/#imageInfusion/comparation/upstream/mlfuse/model/model_fuse.pth`。

## QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-VAL16-OFFSET200

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-VAL16-OFFSET200-E2-shared | E2-shared | development_validation | val@200 | 16 | fusion_dot_optical=-59.3066, intensity_dot_optical=5.6803, weighted_gradient_dot_optical=-64.9869, optical_dot_optical=10.2941 |
| QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-VAL16-OFFSET200-E2-joint | E2-joint | development_validation | val@200 | 16 | fusion_dot_optical=-67.6615, intensity_dot_optical=7.0459, weighted_gradient_dot_optical=-74.7073, optical_dot_optical=12.5115 |

来源：

- `QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-VAL16-OFFSET200-E2-shared`：`test_result/lwpd_e2_baseline_diagnostics_v1/val16/offset200/gradient/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-VAL16-OFFSET200-E2-joint`：`test_result/lwpd_e2_baseline_diagnostics_v1/val16/offset200/gradient/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。

## QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-DOSE-PAPER-NATIVE-Y

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-DOSE-PAPER-NATIVE-Y-E0 | LWPD-E2 E0 | diagnostic_fixed_subset | val@0 | 64 | EN=7.3310, MI=3.7969, FMI=0.6778, PSNR=14.2147, Qabf=0.7098, Nabf=0.0879, AG=24.2619, SF=43.8882, SD=50.9956, CC=0.5662, SCD=1.3448, SSIM=0.5366, MS_SSIM=0.5711, VIF=0.3555, optical_strong_edge_quality=0.3309, sar_strong_edge_quality=0.8815 |
| QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-DOSE-PAPER-NATIVE-Y-E1 | LWPD-E2 E1 | diagnostic_fixed_subset | val@0 | 64 | EN=7.3317, MI=3.7946, FMI=0.6777, PSNR=14.2140, Qabf=0.7096, Nabf=0.0891, AG=24.3055, SF=43.9707, SD=51.0177, CC=0.5663, SCD=1.3463, SSIM=0.5366, MS_SSIM=0.5711, VIF=0.3554, optical_strong_edge_quality=0.3317, sar_strong_edge_quality=0.8806 |
| QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-DOSE-PAPER-NATIVE-Y-E2 | LWPD-E2 E2 | diagnostic_fixed_subset | val@0 | 64 | EN=7.3329, MI=3.7892, FMI=0.6774, PSNR=14.2128, Qabf=0.7093, Nabf=0.0907, AG=24.3724, SF=44.0978, SD=51.0512, CC=0.5663, SCD=1.3482, SSIM=0.5367, MS_SSIM=0.5712, VIF=0.3551, optical_strong_edge_quality=0.3328, sar_strong_edge_quality=0.8791 |
| QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-DOSE-PAPER-NATIVE-Y-E3 | LWPD-E2 E3 | diagnostic_fixed_subset | val@0 | 64 | EN=7.3349, MI=3.7778, FMI=0.6772, PSNR=14.2105, Qabf=0.7086, Nabf=0.0934, AG=24.4880, SF=44.3184, SD=51.1081, CC=0.5663, SCD=1.3510, SSIM=0.5368, MS_SSIM=0.5712, VIF=0.3543, optical_strong_edge_quality=0.3346, sar_strong_edge_quality=0.8765 |
| QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-DOSE-PAPER-NATIVE-Y-E4 | LWPD-E2 E4 | diagnostic_fixed_subset | val@0 | 64 | EN=7.3393, MI=3.7457, FMI=0.6756, PSNR=14.2045, Qabf=0.7064, Nabf=0.0991, AG=24.7326, SF=44.7893, SD=51.2279, CC=0.5662, SCD=1.3546, SSIM=0.5367, MS_SSIM=0.5711, VIF=0.3522, optical_strong_edge_quality=0.3376, sar_strong_edge_quality=0.8710 |
| QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-DOSE-PAPER-NATIVE-Y-E5 | LWPD-E2 E5 | diagnostic_fixed_subset | val@0 | 64 | EN=7.3323, MI=3.7893, FMI=0.6789, PSNR=14.2090, Qabf=0.7097, Nabf=0.0919, AG=24.3717, SF=44.0740, SD=51.0470, CC=0.5661, SCD=1.3444, SSIM=0.5363, MS_SSIM=0.5710, VIF=0.3554, optical_strong_edge_quality=0.3306, sar_strong_edge_quality=0.8816 |
| QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-DOSE-PAPER-NATIVE-Y-E6 | LWPD-E2 E6 | diagnostic_fixed_subset | val@0 | 64 | EN=7.3342, MI=3.7818, FMI=0.6786, PSNR=14.2071, Qabf=0.7092, Nabf=0.0946, AG=24.4821, SF=44.2831, SD=51.1027, CC=0.5662, SCD=1.3478, SSIM=0.5365, MS_SSIM=0.5711, VIF=0.3550, optical_strong_edge_quality=0.3325, sar_strong_edge_quality=0.8792 |

来源：

- `QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-DOSE-PAPER-NATIVE-Y-E0`：`test_result/lwpd_e2_gate_causality_v1/val64_dose_20261210/diagnosis.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。
- `QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-DOSE-PAPER-NATIVE-Y-E1`：`test_result/lwpd_e2_gate_causality_v1/val64_dose_20261210/diagnosis.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。
- `QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-DOSE-PAPER-NATIVE-Y-E2`：`test_result/lwpd_e2_gate_causality_v1/val64_dose_20261210/diagnosis.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。
- `QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-DOSE-PAPER-NATIVE-Y-E3`：`test_result/lwpd_e2_gate_causality_v1/val64_dose_20261210/diagnosis.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。
- `QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-DOSE-PAPER-NATIVE-Y-E4`：`test_result/lwpd_e2_gate_causality_v1/val64_dose_20261210/diagnosis.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。
- `QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-DOSE-PAPER-NATIVE-Y-E5`：`test_result/lwpd_e2_gate_causality_v1/val64_dose_20261210/diagnosis.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。
- `QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-DOSE-PAPER-NATIVE-Y-E6`：`test_result/lwpd_e2_gate_causality_v1/val64_dose_20261210/diagnosis.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。

## QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-MECHANISM-PAPER-NATIVE-Y

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-MECHANISM-PAPER-NATIVE-Y-E0 | LWPD-E2 E0 | diagnostic_fixed_subset | val@0 | 64 | EN=7.3310, MI=3.7969, FMI=0.6778, PSNR=14.2147, Qabf=0.7098, Nabf=0.0879, AG=24.2619, SF=43.8882, SD=50.9956, CC=0.5662, SCD=1.3448, SSIM=0.5366, MS_SSIM=0.5711, VIF=0.3555, optical_strong_edge_quality=0.3309, sar_strong_edge_quality=0.8815 |
| QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-MECHANISM-PAPER-NATIVE-Y-self_only | LWPD-E2 self_only | diagnostic_fixed_subset | val@0 | 64 | EN=7.3357, MI=3.7680, FMI=0.6759, PSNR=14.2105, Qabf=0.7075, Nabf=0.0951, AG=24.5305, SF=44.4146, SD=51.1323, CC=0.5665, SCD=1.3555, SSIM=0.5371, MS_SSIM=0.5715, VIF=0.3535, optical_strong_edge_quality=0.3364, sar_strong_edge_quality=0.8731 |
| QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-MECHANISM-PAPER-NATIVE-Y-cross_only | LWPD-E2 cross_only | diagnostic_fixed_subset | val@0 | 64 | EN=7.3230, MI=3.7508, FMI=0.6770, PSNR=14.2245, Qabf=0.7065, Nabf=0.0813, AG=23.7808, SF=43.0220, SD=50.7671, CC=0.5663, SCD=1.3402, SSIM=0.5357, MS_SSIM=0.5711, VIF=0.3522, optical_strong_edge_quality=0.3232, sar_strong_edge_quality=0.8849 |

来源：

- `QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-MECHANISM-PAPER-NATIVE-Y-E0`：`test_result/lwpd_e2_gate_causality_v1/val64_mechanism_20261210/diagnosis.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。
- `QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-MECHANISM-PAPER-NATIVE-Y-self_only`：`test_result/lwpd_e2_gate_causality_v1/val64_mechanism_20261210/diagnosis.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。
- `QXS-LWPD-E2-GATE-CAUSALITY-V1-VAL64-MECHANISM-PAPER-NATIVE-Y-cross_only`：`test_result/lwpd_e2_gate_causality_v1/val64_mechanism_20261210/diagnosis.json`；checkpoint `models/cddfuse_lwpd_replacement_v1/lwpd/epoch_016.pth`。

## QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-TRAIN-E2-FT

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-TRAIN-E2-FT | E2-FT | training_complete | train@0 | 8000 | train_loss=0.7606, train_intensity=0.1013, train_gradient=0.0659, samples=8000.0000, updates=1000.0000 |

来源：

- `QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-TRAIN-E2-FT`：`models/lwpd_e2_gradient_weight_v1/seed42/E2-FT/run_metadata.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-FT/epoch_001.pth`。

## QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-TRAIN-E2-G20

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-TRAIN-E2-G20 | E2-G20 | training_complete | train@0 | 8000 | train_loss=0.2237, train_intensity=0.0801, train_gradient=0.0718, samples=8000.0000, updates=1000.0000 |

来源：

- `QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-TRAIN-E2-G20`：`models/lwpd_e2_gradient_weight_v1/seed42/E2-G20/run_metadata.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G20/epoch_001.pth`。

## QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-TRAIN-E2-G50

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-TRAIN-E2-G50 | E2-G50 | training_complete | train@0 | 8000 | train_loss=0.4290, train_intensity=0.0945, train_gradient=0.0669, samples=8000.0000, updates=1000.0000 |

来源：

- `QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-TRAIN-E2-G50`：`models/lwpd_e2_gradient_weight_v1/seed42/E2-G50/run_metadata.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G50/epoch_001.pth`。

## QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-VAL200-OFFSET200

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-VAL200-OFFSET200-LWPD-E2-E16 | LWPD-E2-E16 | development_validation | val@200 | 200 | 0.9321 | 0.8835 | 0.0108 | 0.5299 | 0.5604 | 0.4832 |
| QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-VAL200-OFFSET200-E2-FT | E2-FT | development_validation | val@200 | 200 | 0.9224 | 0.8837 | 0.0249 | 0.5292 | 0.5592 | 0.4828 |
| QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-VAL200-OFFSET200-E2-G50 | E2-G50 | development_validation | val@200 | 200 | 0.9258 | 0.8842 | 0.0257 | 0.5281 | 0.5602 | 0.4774 |
| QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-VAL200-OFFSET200-E2-G20 | E2-G20 | development_validation | val@200 | 200 | 0.8319 | 0.8829 | 0.0195 | 0.5178 | 0.5665 | 0.4325 |

来源：

- `QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-VAL200-OFFSET200-LWPD-E2-E16`：`test_result/lwpd_e2_gradient_weight_v1/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-VAL200-OFFSET200-E2-FT`：`test_result/lwpd_e2_gradient_weight_v1/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-FT/epoch_001.pth`。
- `QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-VAL200-OFFSET200-E2-G50`：`test_result/lwpd_e2_gradient_weight_v1/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G50/epoch_001.pth`。
- `QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42-VAL200-OFFSET200-E2-G20`：`test_result/lwpd_e2_gradient_weight_v1/val200/offset200/registry_metrics.json`；checkpoint `models/lwpd_e2_gradient_weight_v1/seed42/E2-G20/epoch_001.pth`。

## QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH1-TRAIN8000-VAL64-CONTROL

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH1-TRAIN8000-VAL64-CONTROL | 原版 CDDFuse | diagnostic_fixed_subset | val@0 | 64 | shared_Base_location_recall=0.7827, shared_Base_location_precision=0.9254, shared_Base_continuous_location_recall=0.6971, shared_Base_direction_similarity=0.8779, optical_private_optical_Detail_recall=0.8380, optical_private_sar_Detail_recall=0.4023, sar_private_optical_Detail_recall=0.2998, sar_private_sar_Detail_recall=0.7242 |

来源：

- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH1-TRAIN8000-VAL64-CONTROL`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_20261212/registry_metrics.json`；checkpoint `models/cddfuse_control_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。

## QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH1-TRAIN8000-VAL64-LWPD

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH1-TRAIN8000-VAL64-LWPD | CDDFuse + LWPD-E2 | diagnostic_fixed_subset | val@0 | 64 | shared_Base_location_recall=0.9052, shared_Base_location_precision=0.9731, shared_Base_continuous_location_recall=0.8450, shared_Base_direction_similarity=0.9619, optical_private_optical_Detail_recall=0.6644, optical_private_sar_Detail_recall=0.3530, sar_private_optical_Detail_recall=0.2800, sar_private_sar_Detail_recall=0.7009 |

来源：

- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH1-TRAIN8000-VAL64-LWPD`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。

## QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-E0 | LWPD-E2 E0 | diagnostic_fixed_subset | val@0 | 63 | EN=7.3931, MI=4.6937, FMI=0.6871, PSNR=13.8724, Qabf=0.7329, Nabf=0.1172, AG=25.0798, SF=44.9261, SD=52.3395, CC=0.5574, SCD=1.2582, SSIM=0.5265, MS_SSIM=0.5617, VIF=0.3929 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-detail_shared | LWPD-E2 detail_shared | diagnostic_fixed_subset | val@0 | 63 | EN=7.3939, MI=4.6507, FMI=0.6699, PSNR=13.8743, Qabf=0.7308, Nabf=0.1164, AG=25.0349, SF=44.8091, SD=52.2969, CC=0.5574, SCD=1.2479, SSIM=0.5262, MS_SSIM=0.5618, VIF=0.3841 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-random_shared | LWPD-E2 random_shared | diagnostic_fixed_subset | val@0 | 63 | EN=7.3927, MI=4.6007, FMI=0.6748, PSNR=13.8752, Qabf=0.7303, Nabf=0.1145, AG=24.9984, SF=44.7873, SD=52.2946, CC=0.5574, SCD=1.2494, SSIM=0.5263, MS_SSIM=0.5618, VIF=0.3793 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-base_shared | LWPD-E2 base_shared | diagnostic_fixed_subset | val@0 | 63 | EN=7.4005, MI=4.5570, FMI=0.5998, PSNR=13.8483, Qabf=0.7173, Nabf=0.1236, AG=25.3577, SF=45.6356, SD=52.2193, CC=0.5522, SCD=1.1785, SSIM=0.5224, MS_SSIM=0.5593, VIF=0.3555 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-both_shared | LWPD-E2 both_shared | diagnostic_fixed_subset | val@0 | 63 | EN=7.3978, MI=4.5542, FMI=0.5915, PSNR=13.8424, Qabf=0.7162, Nabf=0.1233, AG=25.3219, SF=45.5601, SD=52.1808, CC=0.5514, SCD=1.1735, SSIM=0.5218, MS_SSIM=0.5589, VIF=0.3537 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-detail_optical_only | LWPD-E2 detail_optical_only | diagnostic_fixed_subset | val@0 | 63 | EN=7.3888, MI=4.5749, FMI=0.6820, PSNR=13.8795, Qabf=0.7283, Nabf=0.1134, AG=24.9511, SF=44.5644, SD=52.1563, CC=0.5576, SCD=1.2592, SSIM=0.5259, MS_SSIM=0.5620, VIF=0.3849 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-random_optical_only | LWPD-E2 random_optical_only | diagnostic_fixed_subset | val@0 | 63 | EN=7.3896, MI=4.5349, FMI=0.6819, PSNR=13.8757, Qabf=0.7264, Nabf=0.1100, AG=24.8451, SF=44.5250, SD=52.2354, CC=0.5576, SCD=1.2623, SSIM=0.5259, MS_SSIM=0.5619, VIF=0.3841 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-detail_sar_only | LWPD-E2 detail_sar_only | diagnostic_fixed_subset | val@0 | 63 | EN=7.4013, MI=4.2489, FMI=0.5763, PSNR=13.8924, Qabf=0.7073, Nabf=0.1159, AG=24.5122, SF=43.5626, SD=51.8263, CC=0.5558, SCD=1.2098, SSIM=0.5234, MS_SSIM=0.5618, VIF=0.3202 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-random_sar_only | LWPD-E2 random_sar_only | diagnostic_fixed_subset | val@0 | 63 | EN=7.3875, MI=3.9045, FMI=0.5999, PSNR=13.9033, Qabf=0.7053, Nabf=0.0965, AG=24.0623, SF=43.2996, SD=51.8380, CC=0.5562, SCD=1.2147, SSIM=0.5245, MS_SSIM=0.5617, VIF=0.3137 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-detail_uncertain_texture | LWPD-E2 detail_uncertain_texture | diagnostic_fixed_subset | val@0 | 63 | EN=7.3981, MI=4.4033, FMI=0.5958, PSNR=13.8984, Qabf=0.7116, Nabf=0.1141, AG=24.6134, SF=43.6363, SD=51.8102, CC=0.5560, SCD=1.2111, SSIM=0.5244, MS_SSIM=0.5618, VIF=0.3323 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-random_uncertain_texture | LWPD-E2 random_uncertain_texture | diagnostic_fixed_subset | val@0 | 63 | EN=7.3862, MI=4.0528, FMI=0.6165, PSNR=13.8934, Qabf=0.7106, Nabf=0.0973, AG=24.2995, SF=43.6552, SD=51.9473, CC=0.5566, SCD=1.2184, SSIM=0.5250, MS_SSIM=0.5618, VIF=0.3246 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-detail_weak_texture | LWPD-E2 detail_weak_texture | diagnostic_fixed_subset | val@0 | 63 | EN=7.3664, MI=3.6260, FMI=0.5943, PSNR=13.9025, Qabf=0.6931, Nabf=0.1002, AG=23.2057, SF=43.0062, SD=51.8477, CC=0.5557, SCD=1.2123, SSIM=0.5221, MS_SSIM=0.5610, VIF=0.3042 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-random_weak_texture | LWPD-E2 random_weak_texture | diagnostic_fixed_subset | val@0 | 63 | EN=7.3898, MI=3.8080, FMI=0.5762, PSNR=13.9178, Qabf=0.6997, Nabf=0.0956, AG=23.9776, SF=42.9611, SD=51.6366, CC=0.5557, SCD=1.2089, SSIM=0.5233, MS_SSIM=0.5616, VIF=0.3039 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-base_weak_texture | LWPD-E2 base_weak_texture | diagnostic_fixed_subset | val@0 | 63 | EN=7.6051, MI=2.2564, FMI=0.3279, PSNR=13.0182, Qabf=0.5413, Nabf=0.2293, AG=35.6588, SF=59.8991, SD=54.8705, CC=0.4828, SCD=0.9742, SSIM=0.3669, MS_SSIM=0.4779, VIF=0.1326 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-both_weak_texture | LWPD-E2 both_weak_texture | diagnostic_fixed_subset | val@0 | 63 | EN=7.6140, MI=2.2717, FMI=0.2902, PSNR=12.6603, Qabf=0.5293, Nabf=0.2260, AG=34.8190, SF=58.8335, SD=55.8720, CC=0.4572, SCD=0.9203, SSIM=0.3437, MS_SSIM=0.4611, VIF=0.1221 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-optical_C1 | LWPD-E2 optical_C1 | diagnostic_fixed_subset | val@0 | 63 | EN=7.3850, MI=4.5685, FMI=0.6864, PSNR=13.8782, Qabf=0.7234, Nabf=0.1050, AG=24.5441, SF=44.3930, SD=52.1856, CC=0.5578, SCD=1.2568, SSIM=0.5234, MS_SSIM=0.5616, VIF=0.3856 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-optical_C2 | LWPD-E2 optical_C2 | diagnostic_fixed_subset | val@0 | 63 | EN=7.3949, MI=4.6441, FMI=0.6857, PSNR=13.8744, Qabf=0.7297, Nabf=0.1200, AG=25.2127, SF=45.0063, SD=52.3310, CC=0.5575, SCD=1.2613, SSIM=0.5274, MS_SSIM=0.5620, VIF=0.3912 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-optical_C3 | LWPD-E2 optical_C3 | diagnostic_fixed_subset | val@0 | 63 | EN=7.3921, MI=4.6408, FMI=0.6906, PSNR=13.8764, Qabf=0.7263, Nabf=0.1182, AG=24.9922, SF=44.9391, SD=52.3227, CC=0.5578, SCD=1.2629, SSIM=0.5266, MS_SSIM=0.5621, VIF=0.3896 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-optical_C4 | LWPD-E2 optical_C4 | diagnostic_fixed_subset | val@0 | 63 | EN=7.3920, MI=4.6589, FMI=0.6921, PSNR=13.8771, Qabf=0.7277, Nabf=0.1170, AG=24.9969, SF=44.9519, SD=52.3358, CC=0.5579, SCD=1.2635, SSIM=0.5271, MS_SSIM=0.5622, VIF=0.3907 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-sar_C1 | LWPD-E2 sar_C1 | diagnostic_fixed_subset | val@0 | 63 | EN=7.3925, MI=4.6805, FMI=0.6873, PSNR=13.8769, Qabf=0.7314, Nabf=0.1157, AG=25.1773, SF=45.1013, SD=52.3614, CC=0.5576, SCD=1.2584, SSIM=0.5262, MS_SSIM=0.5617, VIF=0.3914 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-sar_C2 | LWPD-E2 sar_C2 | diagnostic_fixed_subset | val@0 | 63 | EN=7.3957, MI=4.6773, FMI=0.6856, PSNR=13.8752, Qabf=0.7322, Nabf=0.1182, AG=25.1637, SF=44.9800, SD=52.3485, CC=0.5577, SCD=1.2590, SSIM=0.5257, MS_SSIM=0.5617, VIF=0.3921 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-sar_C3 | LWPD-E2 sar_C3 | diagnostic_fixed_subset | val@0 | 63 | EN=7.3920, MI=4.6922, FMI=0.6873, PSNR=13.8735, Qabf=0.7323, Nabf=0.1162, AG=25.0410, SF=44.8996, SD=52.3231, CC=0.5575, SCD=1.2583, SSIM=0.5267, MS_SSIM=0.5618, VIF=0.3926 |
| QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-sar_C4 | LWPD-E2 sar_C4 | diagnostic_fixed_subset | val@0 | 63 | EN=7.3918, MI=4.6948, FMI=0.6874, PSNR=13.8735, Qabf=0.7324, Nabf=0.1158, AG=25.0319, SF=44.8893, SD=52.3206, CC=0.5575, SCD=1.2584, SSIM=0.5268, MS_SSIM=0.5618, VIF=0.3927 |

来源：

- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-E0`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-detail_shared`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-random_shared`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-base_shared`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-both_shared`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-detail_optical_only`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-random_optical_only`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-detail_sar_only`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-random_sar_only`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-detail_uncertain_texture`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-random_uncertain_texture`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-detail_weak_texture`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-random_weak_texture`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-base_weak_texture`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-both_weak_texture`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-optical_C1`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-optical_C2`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-optical_C3`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-optical_C4`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-sar_C1`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-sar_C2`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-sar_C3`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-INFORMATION-ATTRIBUTION-V1-BATCH2-TRAIN8000-PAPER-RGB-Y-COMMON63-sar_C4`：`test_result/lwpd_e2_information_attribution_v1/train8000_val64_batch2_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。

## QXS-LWPD-E2-LLCTX-V1-SMOKE

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| LWPD-E2-LLCTX-V1-SEED42-SMOKE | E2 + LL-context; unchanged intensity + 10*gradient + 0.1*reconstruction | engineering_smoke | val@0 | 1 | loss=0.8553 |

来源：

- `LWPD-E2-LLCTX-V1-SEED42-SMOKE`：`models/lwpd_e2_llctx_smoke_v1/seed42/dry_run_diagnostics.json`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。

## QXS-LWPD-E2-LLCTX-V1-TRAIN8000

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| LWPD-E2-LLCTX-V1-SEED42-TRAIN8000 | E2 + LL-context; unchanged intensity + 10*gradient + 0.1*reconstruction | training_complete | train@0 | 8000 | train_loss=0.6993, val_loss=0.6873 |

来源：

- `LWPD-E2-LLCTX-V1-SEED42-TRAIN8000`：`models/lwpd_e2_llctx_v1/seed42/history.csv`；checkpoint `models/lwpd_e2_llctx_v1/seed42/epoch_012.pth`。

## QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-CONTROL

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-CONTROL-E0 | 原版 CDDFuse | diagnostic_fixed_subset | val@0 | 64 | EN=7.3556, MI=4.7736, FMI=0.7419, PSNR=13.9157, Qabf=0.7367, Nabf=0.0762, AG=24.7752, SF=44.5527, SD=51.5103, CC=0.5542, SCD=1.2496, SSIM=0.5261, MS_SSIM=0.5622, VIF=0.4000, optical_strong_edge_quality=0.3693, sar_strong_edge_quality=0.8841 |

来源：

- `QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-CONTROL-E0`：`test_result/lwpd_e2_mechanism_diagnosis_v1/train8000_val64_20261211/registry_metrics.json`；checkpoint `models/cddfuse_control_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。

## QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD-E0 | LWPD-E2 原始门控 | diagnostic_fixed_subset | val@0 | 64 | EN=7.3763, MI=4.6871, FMI=0.6841, PSNR=13.9630, Qabf=0.7336, Nabf=0.1175, AG=24.9363, SF=44.6299, SD=51.8446, CC=0.5580, SCD=1.2630, SSIM=0.5270, MS_SSIM=0.5634, VIF=0.3942, optical_strong_edge_quality=0.3673, sar_strong_edge_quality=0.8841 |
| QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD-E1 | LWPD-E2 仅光学 Self | diagnostic_fixed_subset | val@0 | 64 | EN=7.3793, MI=4.3580, FMI=0.6757, PSNR=13.9746, Qabf=0.7238, Nabf=0.1148, AG=25.0976, SF=44.8848, SD=51.8788, CC=0.5601, SCD=1.3093, SSIM=0.5306, MS_SSIM=0.5654, VIF=0.3831, optical_strong_edge_quality=0.3714, sar_strong_edge_quality=0.8671 |
| QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD-E2 | LWPD-E2 仅 SAR Self | diagnostic_fixed_subset | val@0 | 64 | EN=7.3776, MI=4.6455, FMI=0.6819, PSNR=13.9739, Qabf=0.7315, Nabf=0.1120, AG=25.0016, SF=44.6766, SD=51.8234, CC=0.5583, SCD=1.2628, SSIM=0.5261, MS_SSIM=0.5633, VIF=0.3920, optical_strong_edge_quality=0.3640, sar_strong_edge_quality=0.8868 |
| QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD-E3 | LWPD-E2 仅光学 Cross | diagnostic_fixed_subset | val@0 | 64 | EN=7.3706, MI=4.6151, FMI=0.6849, PSNR=13.9666, Qabf=0.7316, Nabf=0.1068, AG=24.5839, SF=44.0214, SD=51.6965, CC=0.5582, SCD=1.2675, SSIM=0.5265, MS_SSIM=0.5634, VIF=0.3913, optical_strong_edge_quality=0.3629, sar_strong_edge_quality=0.8869 |
| QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD-E4 | LWPD-E2 仅 SAR Cross | diagnostic_fixed_subset | val@0 | 64 | EN=7.3561, MI=3.5691, FMI=0.5876, PSNR=14.0872, Qabf=0.7081, Nabf=0.0622, AG=21.8280, SF=39.1604, SD=50.3535, CC=0.5572, SCD=1.2133, SSIM=0.5284, MS_SSIM=0.5641, VIF=0.3294, optical_strong_edge_quality=0.3740, sar_strong_edge_quality=0.8660 |
| QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD-base_bypass | LWPD-E2 旁路低频调制 | diagnostic_fixed_subset | val@0 | 64 | EN=7.3671, MI=4.2045, FMI=0.6935, PSNR=14.0355, Qabf=0.7302, Nabf=0.0882, AG=24.8189, SF=44.3908, SD=50.6764, CC=0.5588, SCD=1.2631, SSIM=0.5274, MS_SSIM=0.5646, VIF=0.3856, optical_strong_edge_quality=0.3694, sar_strong_edge_quality=0.8797 |
| QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD-detail_bypass | LWPD-E2 旁路高频门控 | diagnostic_fixed_subset | val@0 | 64 | EN=7.3939, MI=4.0855, FMI=0.6657, PSNR=13.9495, Qabf=0.7177, Nabf=0.1431, AG=26.1166, SF=46.5379, SD=52.2848, CC=0.5601, SCD=1.3057, SSIM=0.5278, MS_SSIM=0.5647, VIF=0.3725, optical_strong_edge_quality=0.3677, sar_strong_edge_quality=0.8670 |
| QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD-both_bypass | LWPD-E2 同时旁路低频调制和高频门控 | diagnostic_fixed_subset | val@0 | 64 | EN=7.3886, MI=3.7607, FMI=0.6742, PSNR=14.0195, Qabf=0.7131, Nabf=0.1275, AG=26.0368, SF=46.3529, SD=51.1444, CC=0.5607, SCD=1.2999, SSIM=0.5280, MS_SSIM=0.5656, VIF=0.3595, optical_strong_edge_quality=0.3704, sar_strong_edge_quality=0.8616 |

来源：

- `QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD-E0`：`test_result/lwpd_e2_mechanism_diagnosis_v1/train8000_val64_20261211/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD-E1`：`test_result/lwpd_e2_mechanism_diagnosis_v1/train8000_val64_20261211/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD-E2`：`test_result/lwpd_e2_mechanism_diagnosis_v1/train8000_val64_20261211/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD-E3`：`test_result/lwpd_e2_mechanism_diagnosis_v1/train8000_val64_20261211/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD-E4`：`test_result/lwpd_e2_mechanism_diagnosis_v1/train8000_val64_20261211/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD-base_bypass`：`test_result/lwpd_e2_mechanism_diagnosis_v1/train8000_val64_20261211/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD-detail_bypass`：`test_result/lwpd_e2_mechanism_diagnosis_v1/train8000_val64_20261211/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-E2-MECHANISM-TRAIN8000-VAL64-PAPER-RGB-Y-LWPD-both_bypass`：`test_result/lwpd_e2_mechanism_diagnosis_v1/train8000_val64_20261211/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。

## QXS-LWPD-E2-ROUND3-A-TRAIN8000-VAL64-PAPER-RGB-Y

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E2-ROUND3-A-TRAIN8000-VAL64-PAPER-RGB-Y | LWPD-E2 Detail边界、纹理及剂量诊断 | diagnostic_fixed_subset | val@0 | 64 | SAR_proxy_hard_FMI_loss=0.0260, SAR_proxy_soft_FMI_loss=0.0268, SAR_proxy_vs_matched_local_edge_loss=0.0028, SAR_continuous_texture_equal_dose_FMI_loss=0.0023, SAR_weak_texture_equal_dose_local_edge_loss=0.0032, weak_texture_VIF_interaction_0.25=-0.0102, weak_texture_VIF_interaction_0.5=-0.0347, weak_texture_VIF_interaction_0.75=-0.0584, weak_texture_VIF_interaction_1=-0.0790 |

来源：

- `QXS-LWPD-E2-ROUND3-A-TRAIN8000-VAL64-PAPER-RGB-Y`：`test_result/lwpd_e2_round3_v1/train8000_val64_A_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。

## QXS-LWPD-E2-ROUND3-B-TRAIN8000-VAL64-PAPER-RGB-Y

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E2-ROUND3-B-TRAIN8000-VAL64-PAPER-RGB-Y | LWPD-E2 Cross空间条件诊断 | diagnostic_fixed_subset | val@0 | 64 | optical_shift1_Qabf_delta=-0.0007, optical_shift2_Qabf_delta=-0.0019, optical_block_Qabf_delta=-0.0056, optical_point_Qabf_delta=-0.0044, sar_shift1_Qabf_delta=-0.0000, sar_shift2_Qabf_delta=-0.0001, sar_block_Qabf_delta=-0.0005, sar_point_Qabf_delta=-0.0004, optical_shift1_shared_minus_private_gate_change=0.0181, sar_shift1_shared_minus_private_gate_change=0.0040 |

来源：

- `QXS-LWPD-E2-ROUND3-B-TRAIN8000-VAL64-PAPER-RGB-Y`：`test_result/lwpd_e2_round3_v1/train8000_val64_B_20261212/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。

## QXS-LWPD-E3A-DIAGNOSTIC-full8000_e016_seed42_v1_p0_val64

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-DIAGNOSTIC-full8000_e016_seed42_v1_p0_val64-bg-a1_learned | LWPD-E3-A bg-a1 bg-a1_learned | validation_complete | val@0 | 64 | EN=7.3637, MI=4.6733, FMI=0.7286, PSNR=13.9993, Qabf=0.7340, Nabf=0.0914, AG=24.8118, SF=44.6081, SD=51.8038, CC=0.5572, SCD=1.2704, SSIM=0.5287, MS_SSIM=0.5634, VIF=0.3990 |
| QXS-LWPD-E3A-DIAGNOSTIC-full8000_e016_seed42_v1_p0_val64-bg-a2_learned | LWPD-E3-A bg-a2 bg-a2_learned | validation_complete | val@0 | 64 | EN=7.3644, MI=4.6915, FMI=0.7178, PSNR=14.0029, Qabf=0.7340, Nabf=0.0914, AG=24.8278, SF=44.6374, SD=51.7977, CC=0.5571, SCD=1.2625, SSIM=0.5285, MS_SSIM=0.5633, VIF=0.3988 |
| QXS-LWPD-E3A-DIAGNOSTIC-full8000_e016_seed42_v1_p0_val64-e2 | LWPD-E3-A E2 e2 | validation_complete | val@0 | 64 | EN=7.3763, MI=4.6871, FMI=0.6841, PSNR=13.9630, Qabf=0.7336, Nabf=0.1175, AG=24.9363, SF=44.6299, SD=51.8446, CC=0.5580, SCD=1.2630, SSIM=0.5270, MS_SSIM=0.5634, VIF=0.3942 |

来源：

- `QXS-LWPD-E3A-DIAGNOSTIC-full8000_e016_seed42_v1_p0_val64-bg-a1_learned`：`test_result/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1_p0_val64/registry_metrics.json`；checkpoint `models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a1_full8000_e016_seed42_v1/epoch_016.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-full8000_e016_seed42_v1_p0_val64-bg-a2_learned`：`test_result/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1_p0_val64/registry_metrics.json`；checkpoint `models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a2_full8000_e016_seed42_v1/epoch_016.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-full8000_e016_seed42_v1_p0_val64-e2`：`test_result/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1_p0_val64/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。

## QXS-LWPD-E3A-DIAGNOSTIC-pilot1024_seed42_2026-12-11T103112905347_val64

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-DIAGNOSTIC-pilot1024_seed42_2026-12-11T103112905347_val64-bg-a1_learned | LWPD-E3-A bg-a1 bg-a1_learned | validation_complete | val@0 | 64 | EN=7.3758, MI=4.6946, FMI=0.7070, PSNR=13.9880, Qabf=0.7339, Nabf=0.1159, AG=24.9215, SF=44.6304, SD=51.8846, CC=0.5578, SCD=1.2644, SSIM=0.5276, MS_SSIM=0.5633, VIF=0.3956 |
| QXS-LWPD-E3A-DIAGNOSTIC-pilot1024_seed42_2026-12-11T103112905347_val64-bg-a2_learned | LWPD-E3-A bg-a2 bg-a2_learned | validation_complete | val@0 | 64 | EN=7.3757, MI=4.6975, FMI=0.7065, PSNR=13.9895, Qabf=0.7339, Nabf=0.1154, AG=24.9149, SF=44.6209, SD=51.8848, CC=0.5578, SCD=1.2645, SSIM=0.5277, MS_SSIM=0.5632, VIF=0.3958 |
| QXS-LWPD-E3A-DIAGNOSTIC-pilot1024_seed42_2026-12-11T103112905347_val64-bg-a3_learned | LWPD-E3-A bg-a3 bg-a3_learned | validation_complete | val@0 | 64 | EN=7.3751, MI=4.7021, FMI=0.7032, PSNR=14.0114, Qabf=0.7340, Nabf=0.1131, AG=24.8983, SF=44.6196, SD=51.9170, CC=0.5575, SCD=1.2659, SSIM=0.5282, MS_SSIM=0.5631, VIF=0.3970 |
| QXS-LWPD-E3A-DIAGNOSTIC-pilot1024_seed42_2026-12-11T103112905347_val64-bg-dir_learned | LWPD-E3-A bg-dir bg-dir_learned | validation_complete | val@0 | 64 | EN=7.3750, MI=4.7023, FMI=0.7025, PSNR=14.0119, Qabf=0.7340, Nabf=0.1129, AG=24.8971, SF=44.6189, SD=51.9179, CC=0.5575, SCD=1.2660, SSIM=0.5283, MS_SSIM=0.5631, VIF=0.3971 |
| QXS-LWPD-E3A-DIAGNOSTIC-pilot1024_seed42_2026-12-11T103112905347_val64-bg-joint_learned | LWPD-E3-A bg-joint bg-joint_learned | validation_complete | val@0 | 64 | EN=7.3750, MI=4.7023, FMI=0.7024, PSNR=14.0119, Qabf=0.7340, Nabf=0.1129, AG=24.8972, SF=44.6191, SD=51.9179, CC=0.5575, SCD=1.2660, SSIM=0.5283, MS_SSIM=0.5631, VIF=0.3971 |
| QXS-LWPD-E3A-DIAGNOSTIC-pilot1024_seed42_2026-12-11T103112905347_val64-e2 | LWPD-E3-A E2 e2 | validation_complete | val@0 | 64 | EN=7.3763, MI=4.6871, FMI=0.6841, PSNR=13.9630, Qabf=0.7336, Nabf=0.1175, AG=24.9363, SF=44.6299, SD=51.8446, CC=0.5580, SCD=1.2630, SSIM=0.5270, MS_SSIM=0.5634, VIF=0.3942 |

来源：

- `QXS-LWPD-E3A-DIAGNOSTIC-pilot1024_seed42_2026-12-11T103112905347_val64-bg-a1_learned`：`test_result/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347_val64/registry_metrics.json`；checkpoint `models/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347/bg-a1_pilot1024_seed42_2026-12-11T103112905347/epoch_001.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-pilot1024_seed42_2026-12-11T103112905347_val64-bg-a2_learned`：`test_result/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347_val64/registry_metrics.json`；checkpoint `models/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347/bg-a2_pilot1024_seed42_2026-12-11T103112905347/epoch_001.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-pilot1024_seed42_2026-12-11T103112905347_val64-bg-a3_learned`：`test_result/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347_val64/registry_metrics.json`；checkpoint `models/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347/bg-a3_pilot1024_seed42_2026-12-11T103112905347/epoch_001.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-pilot1024_seed42_2026-12-11T103112905347_val64-bg-dir_learned`：`test_result/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347_val64/registry_metrics.json`；checkpoint `models/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347/bg-dir_pilot1024_seed42_2026-12-11T103112905347/epoch_001.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-pilot1024_seed42_2026-12-11T103112905347_val64-bg-joint_learned`：`test_result/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347_val64/registry_metrics.json`；checkpoint `models/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347/bg-joint_pilot1024_seed42_2026-12-11T103112905347/epoch_001.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-pilot1024_seed42_2026-12-11T103112905347_val64-e2`：`test_result/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347_val64/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。

## QXS-LWPD-E3A-DIAGNOSTIC-val64_full8000_confidence_20261211-024914-446283

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-DIAGNOSTIC-val64_full8000_confidence_20261211-024914-446283-e3-3_learned | LWPD-E3-A e3-3 e3-3_learned | validation_complete | val@0 | 64 | EN=7.3643, MI=4.7080, FMI=0.7209, PSNR=13.9969, Qabf=0.7343, Nabf=0.0904, AG=24.8276, SF=44.6355, SD=51.8271, CC=0.5572, SCD=1.2612, SSIM=0.5284, MS_SSIM=0.5633, VIF=0.3991 |
| QXS-LWPD-E3A-DIAGNOSTIC-val64_full8000_confidence_20261211-024914-446283-e3-3_one | LWPD-E3-A e3-3 e3-3_one | validation_complete | val@0 | 64 | EN=7.3609, MI=4.7054, FMI=0.7425, PSNR=14.0023, Qabf=0.7343, Nabf=0.0809, AG=24.7928, SF=44.6314, SD=51.8147, CC=0.5570, SCD=1.2598, SSIM=0.5286, MS_SSIM=0.5633, VIF=0.3993 |
| QXS-LWPD-E3A-DIAGNOSTIC-val64_full8000_confidence_20261211-024914-446283-e3-3_zero | LWPD-E3-A e3-3 e3-3_zero | validation_complete | val@0 | 64 | EN=7.3763, MI=4.6871, FMI=0.6841, PSNR=13.9630, Qabf=0.7336, Nabf=0.1175, AG=24.9363, SF=44.6299, SD=51.8446, CC=0.5580, SCD=1.2630, SSIM=0.5270, MS_SSIM=0.5634, VIF=0.3942 |
| QXS-LWPD-E3A-DIAGNOSTIC-val64_full8000_confidence_20261211-024914-446283-e3-3_shuffle | LWPD-E3-A e3-3 e3-3_shuffle | validation_complete | val@0 | 64 | EN=7.3644, MI=4.7089, FMI=0.7211, PSNR=13.9966, Qabf=0.7343, Nabf=0.0905, AG=24.8283, SF=44.6365, SD=51.8289, CC=0.5572, SCD=1.2614, SSIM=0.5284, MS_SSIM=0.5633, VIF=0.3991 |
| QXS-LWPD-E3A-DIAGNOSTIC-val64_full8000_confidence_20261211-024914-446283-e2 | LWPD-E3-A E2 e2 | validation_complete | val@0 | 64 | EN=7.3763, MI=4.6871, FMI=0.6841, PSNR=13.9630, Qabf=0.7336, Nabf=0.1175, AG=24.9363, SF=44.6299, SD=51.8446, CC=0.5580, SCD=1.2630, SSIM=0.5270, MS_SSIM=0.5634, VIF=0.3942 |

来源：

- `QXS-LWPD-E3A-DIAGNOSTIC-val64_full8000_confidence_20261211-024914-446283-e3-3_learned`：`test_result/lwpd_e3a_overnight_v1/20261211-024914-446283/val64_full8000_confidence_20261211-024914-446283/registry_metrics.json`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-3_full8000_seed42_20261211-024914-446283/epoch_016.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-val64_full8000_confidence_20261211-024914-446283-e3-3_one`：`test_result/lwpd_e3a_overnight_v1/20261211-024914-446283/val64_full8000_confidence_20261211-024914-446283/registry_metrics.json`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-3_full8000_seed42_20261211-024914-446283/epoch_016.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-val64_full8000_confidence_20261211-024914-446283-e3-3_zero`：`test_result/lwpd_e3a_overnight_v1/20261211-024914-446283/val64_full8000_confidence_20261211-024914-446283/registry_metrics.json`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-3_full8000_seed42_20261211-024914-446283/epoch_016.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-val64_full8000_confidence_20261211-024914-446283-e3-3_shuffle`：`test_result/lwpd_e3a_overnight_v1/20261211-024914-446283/val64_full8000_confidence_20261211-024914-446283/registry_metrics.json`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-3_full8000_seed42_20261211-024914-446283/epoch_016.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-val64_full8000_confidence_20261211-024914-446283-e2`：`test_result/lwpd_e3a_overnight_v1/20261211-024914-446283/val64_full8000_confidence_20261211-024914-446283/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。

## QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_e3-3_confidence_20261211-024914-446283

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_e3-3_confidence_20261211-024914-446283-e3-3_learned | LWPD-E3-A e3-3 e3-3_learned | validation_complete | val@0 | 64 | EN=7.3762, MI=4.6895, FMI=0.6918, PSNR=13.9697, Qabf=0.7337, Nabf=0.1171, AG=24.9319, SF=44.6290, SD=51.8541, CC=0.5580, SCD=1.2632, SSIM=0.5271, MS_SSIM=0.5633, VIF=0.3946 |
| QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_e3-3_confidence_20261211-024914-446283-e3-3_one | LWPD-E3-A e3-3 e3-3_one | validation_complete | val@0 | 64 | EN=7.3761, MI=4.6908, FMI=0.6948, PSNR=13.9736, Qabf=0.7337, Nabf=0.1169, AG=24.9301, SF=44.6299, SD=51.8620, CC=0.5579, SCD=1.2635, SSIM=0.5272, MS_SSIM=0.5633, VIF=0.3948 |
| QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_e3-3_confidence_20261211-024914-446283-e3-3_zero | LWPD-E3-A e3-3 e3-3_zero | validation_complete | val@0 | 64 | EN=7.3763, MI=4.6871, FMI=0.6841, PSNR=13.9630, Qabf=0.7336, Nabf=0.1175, AG=24.9363, SF=44.6299, SD=51.8446, CC=0.5580, SCD=1.2630, SSIM=0.5270, MS_SSIM=0.5634, VIF=0.3942 |
| QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_e3-3_confidence_20261211-024914-446283-e3-3_shuffle | LWPD-E3-A e3-3 e3-3_shuffle | validation_complete | val@0 | 64 | EN=7.3762, MI=4.6893, FMI=0.6918, PSNR=13.9696, Qabf=0.7337, Nabf=0.1172, AG=24.9326, SF=44.6298, SD=51.8556, CC=0.5580, SCD=1.2632, SSIM=0.5271, MS_SSIM=0.5633, VIF=0.3946 |
| QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_e3-3_confidence_20261211-024914-446283-e2 | LWPD-E3-A E2 e2 | validation_complete | val@0 | 64 | EN=7.3763, MI=4.6871, FMI=0.6841, PSNR=13.9630, Qabf=0.7336, Nabf=0.1175, AG=24.9363, SF=44.6299, SD=51.8446, CC=0.5580, SCD=1.2630, SSIM=0.5270, MS_SSIM=0.5634, VIF=0.3942 |

来源：

- `QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_e3-3_confidence_20261211-024914-446283-e3-3_learned`：`test_result/lwpd_e3a_overnight_v1/20261211-024914-446283/val64_pilot_e3-3_confidence_20261211-024914-446283/registry_metrics.json`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-3_pilot1024_seed42_20261211-024914-446283/epoch_001.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_e3-3_confidence_20261211-024914-446283-e3-3_one`：`test_result/lwpd_e3a_overnight_v1/20261211-024914-446283/val64_pilot_e3-3_confidence_20261211-024914-446283/registry_metrics.json`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-3_pilot1024_seed42_20261211-024914-446283/epoch_001.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_e3-3_confidence_20261211-024914-446283-e3-3_zero`：`test_result/lwpd_e3a_overnight_v1/20261211-024914-446283/val64_pilot_e3-3_confidence_20261211-024914-446283/registry_metrics.json`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-3_pilot1024_seed42_20261211-024914-446283/epoch_001.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_e3-3_confidence_20261211-024914-446283-e3-3_shuffle`：`test_result/lwpd_e3a_overnight_v1/20261211-024914-446283/val64_pilot_e3-3_confidence_20261211-024914-446283/registry_metrics.json`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-3_pilot1024_seed42_20261211-024914-446283/epoch_001.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_e3-3_confidence_20261211-024914-446283-e2`：`test_result/lwpd_e3a_overnight_v1/20261211-024914-446283/val64_pilot_e3-3_confidence_20261211-024914-446283/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。

## QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_matched_20261211-024914-446283

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_matched_20261211-024914-446283-e3-3_learned | LWPD-E3-A e3-3 e3-3_learned | validation_complete | val@0 | 64 | EN=7.3762, MI=4.6895, FMI=0.6918, PSNR=13.9697, Qabf=0.7337, Nabf=0.1171, AG=24.9319, SF=44.6290, SD=51.8541, CC=0.5580, SCD=1.2632, SSIM=0.5271, MS_SSIM=0.5633, VIF=0.3946 |
| QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_matched_20261211-024914-446283-e3-1_learned | LWPD-E3-A e3-1 e3-1_learned | validation_complete | val@0 | 64 | EN=7.3761, MI=4.6912, FMI=0.6948, PSNR=13.9738, Qabf=0.7337, Nabf=0.1168, AG=24.9288, SF=44.6280, SD=51.8612, CC=0.5579, SCD=1.2636, SSIM=0.5273, MS_SSIM=0.5633, VIF=0.3948 |
| QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_matched_20261211-024914-446283-e3-2_learned | LWPD-E3-A e3-2 e3-2_learned | validation_complete | val@0 | 64 | EN=7.3762, MI=4.6899, FMI=0.6918, PSNR=13.9699, Qabf=0.7337, Nabf=0.1171, AG=24.9313, SF=44.6283, SD=51.8543, CC=0.5580, SCD=1.2632, SSIM=0.5271, MS_SSIM=0.5633, VIF=0.3946 |
| QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_matched_20261211-024914-446283-match-only_learned | LWPD-E3-A match-only match-only_learned | validation_complete | val@0 | 64 | EN=7.3762, MI=4.6887, FMI=0.6895, PSNR=13.9676, Qabf=0.7337, Nabf=0.1172, AG=24.9334, SF=44.6294, SD=51.8505, CC=0.5580, SCD=1.2631, SSIM=0.5271, MS_SSIM=0.5634, VIF=0.3944 |
| QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_matched_20261211-024914-446283-cycle-only_learned | LWPD-E3-A cycle-only cycle-only_learned | validation_complete | val@0 | 64 | EN=7.3762, MI=4.6889, FMI=0.6905, PSNR=13.9681, Qabf=0.7337, Nabf=0.1172, AG=24.9332, SF=44.6295, SD=51.8517, CC=0.5580, SCD=1.2631, SSIM=0.5271, MS_SSIM=0.5633, VIF=0.3945 |
| QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_matched_20261211-024914-446283-e2 | LWPD-E3-A E2 e2 | validation_complete | val@0 | 64 | EN=7.3763, MI=4.6871, FMI=0.6841, PSNR=13.9630, Qabf=0.7336, Nabf=0.1175, AG=24.9363, SF=44.6299, SD=51.8446, CC=0.5580, SCD=1.2630, SSIM=0.5270, MS_SSIM=0.5634, VIF=0.3942 |

来源：

- `QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_matched_20261211-024914-446283-e3-3_learned`：`test_result/lwpd_e3a_overnight_v1/20261211-024914-446283/val64_pilot_matched_20261211-024914-446283/registry_metrics.json`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-3_pilot1024_seed42_20261211-024914-446283/epoch_001.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_matched_20261211-024914-446283-e3-1_learned`：`test_result/lwpd_e3a_overnight_v1/20261211-024914-446283/val64_pilot_matched_20261211-024914-446283/registry_metrics.json`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-1_pilot1024_seed42_20261211-024914-446283/epoch_001.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_matched_20261211-024914-446283-e3-2_learned`：`test_result/lwpd_e3a_overnight_v1/20261211-024914-446283/val64_pilot_matched_20261211-024914-446283/registry_metrics.json`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-2_pilot1024_seed42_20261211-024914-446283/epoch_001.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_matched_20261211-024914-446283-match-only_learned`：`test_result/lwpd_e3a_overnight_v1/20261211-024914-446283/val64_pilot_matched_20261211-024914-446283/registry_metrics.json`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/match-only_pilot1024_seed42_20261211-024914-446283/epoch_001.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_matched_20261211-024914-446283-cycle-only_learned`：`test_result/lwpd_e3a_overnight_v1/20261211-024914-446283/val64_pilot_matched_20261211-024914-446283/registry_metrics.json`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/cycle-only_pilot1024_seed42_20261211-024914-446283/epoch_001.pth`。
- `QXS-LWPD-E3A-DIAGNOSTIC-val64_pilot_matched_20261211-024914-446283-e2`：`test_result/lwpd_e3a_overnight_v1/20261211-024914-446283/val64_pilot_matched_20261211-024914-446283/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。

## QXS-LWPD-E3A-TRAINING-bg-a1_full8000_e016_seed42_v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-TRAINING-bg-a1_full8000_e016_seed42_v1 | LWPD-E3-A bg-a1 | training_complete | train@0 | 8000 |  |

来源：

- `QXS-LWPD-E3A-TRAINING-bg-a1_full8000_e016_seed42_v1`：`models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a1_full8000_e016_seed42_v1/history.csv`；checkpoint `models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a1_full8000_e016_seed42_v1/epoch_016.pth`。

## QXS-LWPD-E3A-TRAINING-bg-a1_pilot1024_seed42_2026-12-11T103112905347

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-TRAINING-bg-a1_pilot1024_seed42_2026-12-11T103112905347 | LWPD-E3-A bg-a1 | training_complete | train@0 | 1024 |  |

来源：

- `QXS-LWPD-E3A-TRAINING-bg-a1_pilot1024_seed42_2026-12-11T103112905347`：`models/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347/bg-a1_pilot1024_seed42_2026-12-11T103112905347/history.csv`；checkpoint `models/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347/bg-a1_pilot1024_seed42_2026-12-11T103112905347/epoch_001.pth`。

## QXS-LWPD-E3A-TRAINING-bg-a2_full8000_e016_seed42_v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-TRAINING-bg-a2_full8000_e016_seed42_v1 | LWPD-E3-A bg-a2 | training_complete | train@0 | 8000 |  |

来源：

- `QXS-LWPD-E3A-TRAINING-bg-a2_full8000_e016_seed42_v1`：`models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a2_full8000_e016_seed42_v1/history.csv`；checkpoint `models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a2_full8000_e016_seed42_v1/epoch_016.pth`。

## QXS-LWPD-E3A-TRAINING-bg-a2_pilot1024_seed42_2026-12-11T103112905347

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-TRAINING-bg-a2_pilot1024_seed42_2026-12-11T103112905347 | LWPD-E3-A bg-a2 | training_complete | train@0 | 1024 |  |

来源：

- `QXS-LWPD-E3A-TRAINING-bg-a2_pilot1024_seed42_2026-12-11T103112905347`：`models/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347/bg-a2_pilot1024_seed42_2026-12-11T103112905347/history.csv`；checkpoint `models/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347/bg-a2_pilot1024_seed42_2026-12-11T103112905347/epoch_001.pth`。

## QXS-LWPD-E3A-TRAINING-bg-a3_full8000_e016_seed42_v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-TRAINING-bg-a3_full8000_e016_seed42_v1 | LWPD-E3-A bg-a3 | training_complete | train@0 | 8000 |  |

来源：

- `QXS-LWPD-E3A-TRAINING-bg-a3_full8000_e016_seed42_v1`：`models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a3_full8000_e016_seed42_v1/history.csv`；checkpoint `models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a3_full8000_e016_seed42_v1/epoch_016.pth`。

## QXS-LWPD-E3A-TRAINING-bg-a3_pilot1024_seed42_2026-12-11T103112905347

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-TRAINING-bg-a3_pilot1024_seed42_2026-12-11T103112905347 | LWPD-E3-A bg-a3 | training_complete | train@0 | 1024 |  |

来源：

- `QXS-LWPD-E3A-TRAINING-bg-a3_pilot1024_seed42_2026-12-11T103112905347`：`models/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347/bg-a3_pilot1024_seed42_2026-12-11T103112905347/history.csv`；checkpoint `models/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347/bg-a3_pilot1024_seed42_2026-12-11T103112905347/epoch_001.pth`。

## QXS-LWPD-E3A-TRAINING-bg-dir_pilot1024_seed42_2026-12-11T103112905347

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-TRAINING-bg-dir_pilot1024_seed42_2026-12-11T103112905347 | LWPD-E3-A bg-dir | training_complete | train@0 | 1024 |  |

来源：

- `QXS-LWPD-E3A-TRAINING-bg-dir_pilot1024_seed42_2026-12-11T103112905347`：`models/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347/bg-dir_pilot1024_seed42_2026-12-11T103112905347/history.csv`；checkpoint `models/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347/bg-dir_pilot1024_seed42_2026-12-11T103112905347/epoch_001.pth`。

## QXS-LWPD-E3A-TRAINING-bg-joint_pilot1024_seed42_2026-12-11T103112905347

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-TRAINING-bg-joint_pilot1024_seed42_2026-12-11T103112905347 | LWPD-E3-A bg-joint | training_complete | train@0 | 1024 |  |

来源：

- `QXS-LWPD-E3A-TRAINING-bg-joint_pilot1024_seed42_2026-12-11T103112905347`：`models/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347/bg-joint_pilot1024_seed42_2026-12-11T103112905347/history.csv`；checkpoint `models/lwpd_structure_ab_v1/pilot1024_seed42_2026-12-11T103112905347/bg-joint_pilot1024_seed42_2026-12-11T103112905347/epoch_001.pth`。

## QXS-LWPD-E3A-TRAINING-cycle-only_pilot1024_seed42_20261211-024914-446283

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-TRAINING-cycle-only_pilot1024_seed42_20261211-024914-446283 | LWPD-E3-A cycle-only | training_complete | train@0 | 1024 |  |

来源：

- `QXS-LWPD-E3A-TRAINING-cycle-only_pilot1024_seed42_20261211-024914-446283`：`models/lwpd_e3a_overnight_v1/20261211-024914-446283/cycle-only_pilot1024_seed42_20261211-024914-446283/history.csv`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/cycle-only_pilot1024_seed42_20261211-024914-446283/epoch_001.pth`。

## QXS-LWPD-E3A-TRAINING-e3-1_pilot1024_seed42_20261211-024914-446283

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-TRAINING-e3-1_pilot1024_seed42_20261211-024914-446283 | LWPD-E3-A e3-1 | training_complete | train@0 | 1024 |  |

来源：

- `QXS-LWPD-E3A-TRAINING-e3-1_pilot1024_seed42_20261211-024914-446283`：`models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-1_pilot1024_seed42_20261211-024914-446283/history.csv`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-1_pilot1024_seed42_20261211-024914-446283/epoch_001.pth`。

## QXS-LWPD-E3A-TRAINING-e3-2_pilot1024_seed42_20261211-024914-446283

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-TRAINING-e3-2_pilot1024_seed42_20261211-024914-446283 | LWPD-E3-A e3-2 | training_complete | train@0 | 1024 |  |

来源：

- `QXS-LWPD-E3A-TRAINING-e3-2_pilot1024_seed42_20261211-024914-446283`：`models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-2_pilot1024_seed42_20261211-024914-446283/history.csv`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-2_pilot1024_seed42_20261211-024914-446283/epoch_001.pth`。

## QXS-LWPD-E3A-TRAINING-e3-3_full8000_seed42_20261211-024914-446283

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-TRAINING-e3-3_full8000_seed42_20261211-024914-446283 | LWPD-E3-A e3-3 | training_complete | train@0 | 8000 |  |

来源：

- `QXS-LWPD-E3A-TRAINING-e3-3_full8000_seed42_20261211-024914-446283`：`models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-3_full8000_seed42_20261211-024914-446283/history.csv`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-3_full8000_seed42_20261211-024914-446283/epoch_016.pth`。

## QXS-LWPD-E3A-TRAINING-e3-3_pilot1024_seed42_20261211-024914-446283

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-TRAINING-e3-3_pilot1024_seed42_20261211-024914-446283 | LWPD-E3-A e3-3 | training_complete | train@0 | 1024 |  |

来源：

- `QXS-LWPD-E3A-TRAINING-e3-3_pilot1024_seed42_20261211-024914-446283`：`models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-3_pilot1024_seed42_20261211-024914-446283/history.csv`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/e3-3_pilot1024_seed42_20261211-024914-446283/epoch_001.pth`。

## QXS-LWPD-E3A-TRAINING-match-only_pilot1024_seed42_20261211-024914-446283

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-E3A-TRAINING-match-only_pilot1024_seed42_20261211-024914-446283 | LWPD-E3-A match-only | training_complete | train@0 | 1024 |  |

来源：

- `QXS-LWPD-E3A-TRAINING-match-only_pilot1024_seed42_20261211-024914-446283`：`models/lwpd_e3a_overnight_v1/20261211-024914-446283/match-only_pilot1024_seed42_20261211-024914-446283/history.csv`；checkpoint `models/lwpd_e3a_overnight_v1/20261211-024914-446283/match-only_pilot1024_seed42_20261211-024914-446283/epoch_001.pth`。

## QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-plain | 普通联合融合后端 | training_complete | train@0 | 1024 |  |
| QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-joint | 多尺度加权联合求解后端 | training_complete | train@0 | 1024 |  |
| QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-source | 分源证据联合成图后端 | training_complete | train@0 | 1024 |  |

来源：

- `QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-plain`：`models/lwpd_fusion_backends_v1/plain/history.csv`；checkpoint `models/lwpd_fusion_backends_v1/plain/epoch_004.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-joint`：`models/lwpd_fusion_backends_v1/joint/history.csv`；checkpoint `models/lwpd_fusion_backends_v1/joint/epoch_004.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-source`：`models/lwpd_fusion_backends_v1/source/history.csv`；checkpoint `models/lwpd_fusion_backends_v1/source/epoch_004.pth`。

## QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-EPOCH008

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-plain-EPOCH008 | 普通联合融合后端 | training_complete | train@0 | 1024 |  |
| QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-joint-EPOCH008 | 多尺度加权联合求解后端 | training_complete | train@0 | 1024 |  |
| QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-source-EPOCH008 | 分源证据联合成图后端 | training_complete | train@0 | 1024 |  |

来源：

- `QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-plain-EPOCH008`：`models/lwpd_fusion_backends_v1/plain/history_epoch_008.csv`；checkpoint `models/lwpd_fusion_backends_v1/plain/epoch_008.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-joint-EPOCH008`：`models/lwpd_fusion_backends_v1/joint/history_epoch_008.csv`；checkpoint `models/lwpd_fusion_backends_v1/joint/epoch_008.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-source-EPOCH008`：`models/lwpd_fusion_backends_v1/source/history_epoch_008.csv`；checkpoint `models/lwpd_fusion_backends_v1/source/epoch_008.pth`。

## QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-EPOCH020

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-plain-EPOCH020 | 普通联合融合后端 | training_complete | train@0 | 1024 |  |
| QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-joint-EPOCH020 | 多尺度加权联合求解后端 | training_complete | train@0 | 1024 |  |
| QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-source-EPOCH020 | 分源证据联合成图后端 | training_complete | train@0 | 1024 |  |

来源：

- `QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-plain-EPOCH020`：`models/lwpd_fusion_backends_v1/plain/history_epoch_020.csv`；checkpoint `models/lwpd_fusion_backends_v1/plain/epoch_020.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-joint-EPOCH020`：`models/lwpd_fusion_backends_v1/joint/history_epoch_020.csv`；checkpoint `models/lwpd_fusion_backends_v1/joint/epoch_020.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024-source-EPOCH020`：`models/lwpd_fusion_backends_v1/source/history_epoch_020.csv`；checkpoint `models/lwpd_fusion_backends_v1/source/epoch_020.pth`。

## QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-frozen_lwpd | 仅替换 LWPD，原版融合与解码 | development_validation | val@0 | 64 | 0.6872 | 0.7340 | 0.1186 | 0.5270 | 0.5634 | 0.3982 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-plain | 普通联合融合后端 | development_validation | val@0 | 64 | 0.5052 | 0.6389 | 0.1139 | 0.3389 | 0.4333 | 0.2059 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-joint | 多尺度加权联合求解后端 | development_validation | val@0 | 64 | 0.5360 | 0.6471 | 0.1143 | 0.5205 | 0.5655 | 0.2404 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-joint_one_step | 联合后端同权重单步求解 | development_validation | val@0 | 64 | 0.5436 | 0.6324 | 0.2306 | 0.5075 | 0.5629 | 0.2389 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-source | 分源证据联合成图后端 | development_validation | val@0 | 64 | 0.4549 | 0.5820 | 0.1235 | 0.4488 | 0.4887 | 0.1906 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-source_no_common | 分源后端同权重关闭共有成图路径 | development_validation | val@0 | 64 | 0.1453 | 0.0900 | 0.0089 | 0.3395 | 0.2144 | 0.0911 |

来源：

- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-frozen_lwpd`：`test_result/lwpd_fusion_backends_v1/val64_paper/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-plain`：`test_result/lwpd_fusion_backends_v1/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/plain/epoch_004.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-joint`：`test_result/lwpd_fusion_backends_v1/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/joint/epoch_004.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-joint_one_step`：`test_result/lwpd_fusion_backends_v1/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/joint/epoch_004.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-source`：`test_result/lwpd_fusion_backends_v1/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/source/epoch_004.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-source_no_common`：`test_result/lwpd_fusion_backends_v1/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/source/epoch_004.pth`。

## QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-EPOCH002

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-frozen_lwpd-EPOCH002 | 仅替换 LWPD，原版融合与解码 | development_validation | val@0 | 64 | 0.6872 | 0.7340 | 0.1186 | 0.5270 | 0.5634 | 0.3982 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-plain-EPOCH002 | 普通联合融合后端 | development_validation | val@0 | 64 | 0.3860 | 0.4793 | 0.1616 | 0.3661 | 0.4206 | 0.1370 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-joint-EPOCH002 | 多尺度加权联合求解后端 | development_validation | val@0 | 64 | 0.2874 | 0.4017 | 0.1422 | 0.4542 | 0.5439 | 0.1494 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-joint_one_step-EPOCH002 | 联合后端同权重单步求解 | development_validation | val@0 | 64 | 0.3063 | 0.3890 | 0.2636 | 0.4459 | 0.5243 | 0.1505 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-source-EPOCH002 | 分源证据联合成图后端 | development_validation | val@0 | 64 | 0.2191 | 0.4092 | 0.1364 | 0.3492 | 0.4104 | 0.1262 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-source_no_common-EPOCH002 | 分源后端同权重关闭共有成图路径 | development_validation | val@0 | 64 | 0.0488 | 0.0368 | 0.0098 | 0.3056 | 0.2581 | 0.0615 |

来源：

- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-frozen_lwpd-EPOCH002`：`test_result/lwpd_fusion_backends_v1/epoch_002/val64_paper/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-plain-EPOCH002`：`test_result/lwpd_fusion_backends_v1/epoch_002/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/plain/epoch_002.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-joint-EPOCH002`：`test_result/lwpd_fusion_backends_v1/epoch_002/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/joint/epoch_002.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-joint_one_step-EPOCH002`：`test_result/lwpd_fusion_backends_v1/epoch_002/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/joint/epoch_002.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-source-EPOCH002`：`test_result/lwpd_fusion_backends_v1/epoch_002/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/source/epoch_002.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-source_no_common-EPOCH002`：`test_result/lwpd_fusion_backends_v1/epoch_002/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/source/epoch_002.pth`。

## QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-EPOCH008

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-frozen_lwpd-EPOCH008 | 仅替换 LWPD，原版融合与解码 | development_validation | val@0 | 64 | 0.6872 | 0.7340 | 0.1186 | 0.5270 | 0.5634 | 0.3982 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-plain-EPOCH008 | 普通联合融合后端 | development_validation | val@0 | 64 | 0.5244 | 0.6663 | 0.1147 | 0.3403 | 0.4398 | 0.2408 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-joint-EPOCH008 | 多尺度加权联合求解后端 | development_validation | val@0 | 64 | 0.6373 | 0.6851 | 0.1132 | 0.5274 | 0.5700 | 0.3086 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-joint_one_step-EPOCH008 | 联合后端同权重单步求解 | development_validation | val@0 | 64 | 0.5357 | 0.6586 | 0.2077 | 0.4973 | 0.5592 | 0.2799 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-source-EPOCH008 | 分源证据联合成图后端 | development_validation | val@0 | 64 | 0.6024 | 0.6705 | 0.1129 | 0.5225 | 0.5597 | 0.2817 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-source_no_common-EPOCH008 | 分源后端同权重关闭共有成图路径 | development_validation | val@0 | 64 | 0.1343 | 0.0379 | 0.0039 | 0.2344 | 0.2755 | 0.1079 |

来源：

- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-frozen_lwpd-EPOCH008`：`test_result/lwpd_fusion_backends_v1/epoch_008/val64_paper/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-plain-EPOCH008`：`test_result/lwpd_fusion_backends_v1/epoch_008/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/plain/epoch_008.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-joint-EPOCH008`：`test_result/lwpd_fusion_backends_v1/epoch_008/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/joint/epoch_008.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-joint_one_step-EPOCH008`：`test_result/lwpd_fusion_backends_v1/epoch_008/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/joint/epoch_008.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-source-EPOCH008`：`test_result/lwpd_fusion_backends_v1/epoch_008/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/source/epoch_008.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-source_no_common-EPOCH008`：`test_result/lwpd_fusion_backends_v1/epoch_008/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/source/epoch_008.pth`。

## QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-EPOCH020

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-frozen_lwpd-EPOCH020 | 仅替换 LWPD，原版融合与解码 | development_validation | val@0 | 64 | 0.6872 | 0.7340 | 0.1186 | 0.5270 | 0.5634 | 0.3982 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-plain-EPOCH020 | 普通联合融合后端 | development_validation | val@0 | 64 | 0.6087 | 0.6870 | 0.1027 | 0.3499 | 0.4505 | 0.2867 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-joint-EPOCH020 | 多尺度加权联合求解后端 | development_validation | val@0 | 64 | 0.6847 | 0.7007 | 0.0918 | 0.5321 | 0.5676 | 0.3453 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-joint_one_step-EPOCH020 | 联合后端同权重单步求解 | development_validation | val@0 | 64 | 0.5475 | 0.6762 | 0.1911 | 0.5011 | 0.5570 | 0.2984 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-source-EPOCH020 | 分源证据联合成图后端 | development_validation | val@0 | 64 | 0.6712 | 0.6968 | 0.0901 | 0.5296 | 0.5652 | 0.3323 |
| QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-source_no_common-EPOCH020 | 分源后端同权重关闭共有成图路径 | development_validation | val@0 | 64 | 0.0948 | 0.0183 | 0.0018 | 0.1559 | 0.2634 | 0.0904 |

来源：

- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-frozen_lwpd-EPOCH020`：`test_result/lwpd_fusion_backends_v1/epoch_020/val64_paper/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-plain-EPOCH020`：`test_result/lwpd_fusion_backends_v1/epoch_020/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/plain/epoch_020.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-joint-EPOCH020`：`test_result/lwpd_fusion_backends_v1/epoch_020/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/joint/epoch_020.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-joint_one_step-EPOCH020`：`test_result/lwpd_fusion_backends_v1/epoch_020/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/joint/epoch_020.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-source-EPOCH020`：`test_result/lwpd_fusion_backends_v1/epoch_020/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/source/epoch_020.pth`。
- `QXS-LWPD-FUSION-BACKENDS-V1-VAL64-paper-source_no_common-EPOCH020`：`test_result/lwpd_fusion_backends_v1/epoch_020/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/source/epoch_020.pth`。

## QXS-LWPD-JOINT-TRAIN8000-U2560-V1-TRAIN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-JOINT-TRAIN8000-U2560-V1-TRAIN | 联合求解，训练池 8,000 对 | training_complete | train@0 | 8000 |  |

来源：

- `QXS-LWPD-JOINT-TRAIN8000-U2560-V1-TRAIN`：`models/lwpd_joint_train8000_u2560_v1/joint/history.csv`；checkpoint `models/lwpd_joint_train8000_u2560_v1/joint/epoch_003.pth`。

## QXS-LWPD-JOINT-TRAIN8000-U2560-V1-VAL64-PAPER

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-LWPD-JOINT-TRAIN8000-U2560-V1-VAL64-PAPER-frozen_lwpd | 仅替换 LWPD，原版融合与解码 | development_validation | val@0 | 64 | 0.6872 | 0.7340 | 0.1186 | 0.5270 | 0.5634 | 0.3982 |
| QXS-LWPD-JOINT-TRAIN8000-U2560-V1-VAL64-PAPER-joint1024 | 联合求解，训练池 1,024 对 | development_validation | val@0 | 64 | 0.6847 | 0.7007 | 0.0918 | 0.5321 | 0.5676 | 0.3453 |
| QXS-LWPD-JOINT-TRAIN8000-U2560-V1-VAL64-PAPER-joint8000 | 联合求解，训练池 8,000 对 | development_validation | val@0 | 64 | 0.6863 | 0.7012 | 0.0942 | 0.5320 | 0.5678 | 0.3456 |

来源：

- `QXS-LWPD-JOINT-TRAIN8000-U2560-V1-VAL64-PAPER-frozen_lwpd`：`test_result/lwpd_joint_train8000_u2560_v1/val64_paper/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-JOINT-TRAIN8000-U2560-V1-VAL64-PAPER-joint1024`：`test_result/lwpd_joint_train8000_u2560_v1/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_fusion_backends_v1/joint/epoch_020.pth`。
- `QXS-LWPD-JOINT-TRAIN8000-U2560-V1-VAL64-PAPER-joint8000`：`test_result/lwpd_joint_train8000_u2560_v1/val64_paper/registry_metrics.json`；checkpoint `models/lwpd_joint_train8000_u2560_v1/joint/epoch_003.pth`。

## QXS-LWPD-STRUCTURE-A3-RGB-PAPER-VAL1000-full8000_e016_seed42_v1_a3_val1000_rgb_paper_v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-LWPD-STRUCTURE-A3-RGB-PAPER-VAL1000-full8000_e016_seed42_v1_a3_val1000_rgb_paper_v1-e2 | e2 | validation_complete | val@0 | 1000 | 0.6724 | 0.7286 | 0.1178 | 0.5263 | 0.5669 | 0.3921 |
| QXS-LWPD-STRUCTURE-A3-RGB-PAPER-VAL1000-full8000_e016_seed42_v1_a3_val1000_rgb_paper_v1-bg-a1 | bg-a1 | validation_complete | val@0 | 1000 | 0.7061 | 0.7289 | 0.0918 | 0.5280 | 0.5666 | 0.3971 |
| QXS-LWPD-STRUCTURE-A3-RGB-PAPER-VAL1000-full8000_e016_seed42_v1_a3_val1000_rgb_paper_v1-bg-a2 | bg-a2 | validation_complete | val@0 | 1000 | 0.7023 | 0.7288 | 0.0917 | 0.5279 | 0.5665 | 0.3969 |
| QXS-LWPD-STRUCTURE-A3-RGB-PAPER-VAL1000-full8000_e016_seed42_v1_a3_val1000_rgb_paper_v1-bg-a3 | bg-a3 | validation_complete | val@0 | 1000 | 0.7041 | 0.7290 | 0.0908 | 0.5277 | 0.5664 | 0.3972 |

来源：

- `QXS-LWPD-STRUCTURE-A3-RGB-PAPER-VAL1000-full8000_e016_seed42_v1_a3_val1000_rgb_paper_v1-e2`：`test_result/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1_a3_val1000_rgb_paper_v1/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-STRUCTURE-A3-RGB-PAPER-VAL1000-full8000_e016_seed42_v1_a3_val1000_rgb_paper_v1-bg-a1`：`test_result/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1_a3_val1000_rgb_paper_v1/registry_metrics.json`；checkpoint `models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a1_full8000_e016_seed42_v1/epoch_016.pth`。
- `QXS-LWPD-STRUCTURE-A3-RGB-PAPER-VAL1000-full8000_e016_seed42_v1_a3_val1000_rgb_paper_v1-bg-a2`：`test_result/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1_a3_val1000_rgb_paper_v1/registry_metrics.json`；checkpoint `models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a2_full8000_e016_seed42_v1/epoch_016.pth`。
- `QXS-LWPD-STRUCTURE-A3-RGB-PAPER-VAL1000-full8000_e016_seed42_v1_a3_val1000_rgb_paper_v1-bg-a3`：`test_result/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1_a3_val1000_rgb_paper_v1/registry_metrics.json`；checkpoint `models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a3_full8000_e016_seed42_v1/epoch_016.pth`。

## QXS-LWPD-STRUCTURE-CORRECTION-ATTRIBUTION-val1000_seed42

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-LWPD-STRUCTURE-CORRECTION-ATTRIBUTION-val1000_seed42-bg-a1 | bg-a1 regional Detail correction | diagnostic_fixed_subset | val@0 | 1000 |  |
| QXS-LWPD-STRUCTURE-CORRECTION-ATTRIBUTION-val1000_seed42-bg-a2 | bg-a2 regional Detail correction | diagnostic_fixed_subset | val@0 | 1000 |  |

来源：

- `QXS-LWPD-STRUCTURE-CORRECTION-ATTRIBUTION-val1000_seed42-bg-a1`：`test_result/lwpd_structure_correction_attribution_v1/val1000_seed42/regional_corrections.csv`；checkpoint `models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a1_full8000_e016_seed42_v1/epoch_016.pth`。
- `QXS-LWPD-STRUCTURE-CORRECTION-ATTRIBUTION-val1000_seed42-bg-a2`：`test_result/lwpd_structure_correction_attribution_v1/val1000_seed42/regional_corrections.csv`；checkpoint `models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a2_full8000_e016_seed42_v1/epoch_016.pth`。

## QXS-LWPD-STRUCTURE-P0-RGB-PAPER-TEST1000-full8000_e016_seed42_v1_p0_test1000_rgb_paper_v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-LWPD-STRUCTURE-P0-RGB-PAPER-TEST1000-full8000_e016_seed42_v1_p0_test1000_rgb_paper_v1-e2 | e2 | archived_test_comparison | test@0 | 1000 | 0.6643 | 0.7239 | 0.1200 | 0.5251 | 0.5708 | 0.3894 |
| QXS-LWPD-STRUCTURE-P0-RGB-PAPER-TEST1000-full8000_e016_seed42_v1_p0_test1000_rgb_paper_v1-bg-a1 | bg-a1 | formal_test_complete | test@0 | 1000 | 0.6891 | 0.7242 | 0.0936 | 0.5267 | 0.5704 | 0.3943 |
| QXS-LWPD-STRUCTURE-P0-RGB-PAPER-TEST1000-full8000_e016_seed42_v1_p0_test1000_rgb_paper_v1-bg-a2 | bg-a2 | formal_test_complete | test@0 | 1000 | 0.6867 | 0.7241 | 0.0936 | 0.5266 | 0.5703 | 0.3941 |

来源：

- `QXS-LWPD-STRUCTURE-P0-RGB-PAPER-TEST1000-full8000_e016_seed42_v1_p0_test1000_rgb_paper_v1-e2`：`test_result/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1_p0_test1000_rgb_paper_v1/registry_metrics.json`；checkpoint `models/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/seed42/epoch_016.pth`。
- `QXS-LWPD-STRUCTURE-P0-RGB-PAPER-TEST1000-full8000_e016_seed42_v1_p0_test1000_rgb_paper_v1-bg-a1`：`test_result/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1_p0_test1000_rgb_paper_v1/registry_metrics.json`；checkpoint `models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a1_full8000_e016_seed42_v1/epoch_016.pth`。
- `QXS-LWPD-STRUCTURE-P0-RGB-PAPER-TEST1000-full8000_e016_seed42_v1_p0_test1000_rgb_paper_v1-bg-a2`：`test_result/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1_p0_test1000_rgb_paper_v1/registry_metrics.json`；checkpoint `models/lwpd_structure_ab_full_v1/full8000_e016_seed42_v1/bg-a2_full8000_e016_seed42_v1/epoch_016.pth`。

## QXS-OPTICAL-BASE-E2-B1-GDFN-READOUT-V1-VAL800

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-OPTICAL-BASE-E2-B1-GDFN-READOUT-V1-VAL800-Baseline | Baseline | validation_complete | val@0 | 800 | EN=7.3303, MI=4.4360, FMI=0.6801, PSNR=13.7204, Qabf=0.8133, Nabf=0.0195, AG=18.4644, SF=43.8690, SD=52.0077, CC=0.5645, SCD=1.2787, SSIM=0.5274, MS_SSIM=0.5875, VIF=0.3896 |
| QXS-OPTICAL-BASE-E2-B1-GDFN-READOUT-V1-VAL800-Fixed075 | Fixed075 | validation_complete | val@0 | 800 | EN=7.3248, MI=3.9998, FMI=0.6428, PSNR=13.8860, Qabf=0.8101, Nabf=0.0151, AG=17.7955, SF=41.9940, SD=51.5412, CC=0.5722, SCD=1.3843, SSIM=0.5316, MS_SSIM=0.5944, VIF=0.3708 |
| QXS-OPTICAL-BASE-E2-B1-GDFN-READOUT-V1-VAL800-Adaptive | Adaptive | validation_complete | val@0 | 800 | EN=7.3239, MI=4.0639, FMI=0.6417, PSNR=13.8287, Qabf=0.8123, Nabf=0.0175, AG=17.8934, SF=42.3224, SD=51.4887, CC=0.5686, SCD=1.3639, SSIM=0.5292, MS_SSIM=0.5904, VIF=0.3733 |

来源：

- `QXS-OPTICAL-BASE-E2-B1-GDFN-READOUT-V1-VAL800-Baseline`：`test_result/e2_frozen_mechanisms_v3/readout_val800/Baseline/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-OPTICAL-BASE-E2-B1-GDFN-READOUT-V1-VAL800-Fixed075`：`test_result/e2_frozen_mechanisms_v3/readout_val800/Fixed075/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-OPTICAL-BASE-E2-B1-GDFN-READOUT-V1-VAL800-Adaptive`：`test_result/e2_frozen_mechanisms_v3/readout_val800/Adaptive/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-OPTICAL-BASE-E2-B1-GDFN-REVERSE-REPLAY-V1-VAL800

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-OPTICAL-BASE-E2-B1-GDFN-REVERSE-REPLAY-V1-VAL800-Baseline | Baseline | validation_complete | val@0 | 800 | EN=7.3303, MI=4.4360, FMI=0.6801, PSNR=13.7204, Qabf=0.8133, Nabf=0.0195, AG=18.4644, SF=43.8690, SD=52.0077, CC=0.5645, SCD=1.2787, SSIM=0.5274, MS_SSIM=0.5875, VIF=0.3896 |
| QXS-OPTICAL-BASE-E2-B1-GDFN-REVERSE-REPLAY-V1-VAL800-Fixed075 | Fixed075 | validation_complete | val@0 | 800 | EN=7.3248, MI=3.9998, FMI=0.6428, PSNR=13.8860, Qabf=0.8101, Nabf=0.0151, AG=17.7955, SF=41.9940, SD=51.5412, CC=0.5722, SCD=1.3843, SSIM=0.5316, MS_SSIM=0.5944, VIF=0.3708 |
| QXS-OPTICAL-BASE-E2-B1-GDFN-REVERSE-REPLAY-V1-VAL800-Adaptive | Adaptive | validation_complete | val@0 | 800 | EN=7.3239, MI=4.0639, FMI=0.6417, PSNR=13.8287, Qabf=0.8123, Nabf=0.0175, AG=17.8934, SF=42.3224, SD=51.4887, CC=0.5686, SCD=1.3639, SSIM=0.5292, MS_SSIM=0.5904, VIF=0.3733 |
| QXS-OPTICAL-BASE-E2-B1-GDFN-REVERSE-REPLAY-V1-VAL800-ReverseAdaptive | ReverseAdaptive | validation_complete | val@0 | 800 | EN=7.3308, MI=4.3716, FMI=0.6806, PSNR=13.7780, Qabf=0.8111, Nabf=0.0171, AG=18.3724, SF=43.5587, SD=52.0544, CC=0.5680, SCD=1.2986, SSIM=0.5299, MS_SSIM=0.5914, VIF=0.3869 |

来源：

- `QXS-OPTICAL-BASE-E2-B1-GDFN-REVERSE-REPLAY-V1-VAL800-Baseline`：`test_result/e2_frozen_mechanisms_v4/reverse_readout_val800/Baseline/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-OPTICAL-BASE-E2-B1-GDFN-REVERSE-REPLAY-V1-VAL800-Fixed075`：`test_result/e2_frozen_mechanisms_v4/reverse_readout_val800/Fixed075/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-OPTICAL-BASE-E2-B1-GDFN-REVERSE-REPLAY-V1-VAL800-Adaptive`：`test_result/e2_frozen_mechanisms_v4/reverse_readout_val800/Adaptive/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-OPTICAL-BASE-E2-B1-GDFN-REVERSE-REPLAY-V1-VAL800-ReverseAdaptive`：`test_result/e2_frozen_mechanisms_v4/reverse_readout_val800/ReverseAdaptive/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-OPTICAL-BASE-E2-CP-PRS-V12-stage0_val32-1a309d0e54e2

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-OPTICAL-BASE-E2-CP-PRS-V12-stage0_val32-1a309d0e54e2 | CP-PRS V1.2 PRESS | diagnostic_fixed_subset | val@0 | 32 |  |

来源：

- `QXS-OPTICAL-BASE-E2-CP-PRS-V12-stage0_val32-1a309d0e54e2`：`test_result/e2_cp_prs_v12/stage0_val32/prediction.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-PDCF-P1-PREDICTABILITY-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| PDCF-P1-PREDICTABILITY-QXS-TRAIN-SEED42 | PDCF P1 frozen-C0 bidirectional cross-modal predictor | development_positive | train+val@0 | 9000 | predictor_loss=0.5217, linear_loss=0.5476, o2s_base_nrmse=0.8140, o2s_detail_nrmse=0.9316, s2o_base_nrmse=0.6808, s2o_detail_nrmse=0.5962 |

来源：

- `PDCF-P1-PREDICTABILITY-QXS-TRAIN-SEED42`：`models/pdcf_p1/predictability_seed42/history.csv`；checkpoint `models/pdcf_p1/predictability_seed42/best.pth`。

## QXS-PDCF-P2-PILOT1000-INVALID-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| PDCF-P2-PREDICTABLE-PILOT1000-SEED42-NAN-INVALID | PDCF P2 predictable-residual single-path pilot before zero-gradient fix | invalid | train+val@0 | 1200 | — | — | — | — | — | — |

来源：

- `PDCF-P2-PREDICTABLE-PILOT1000-SEED42-NAN-INVALID`：`models/pdcf_p2/predictable_residual_seed42_pilot1000/history.csv`；checkpoint `models/pdcf_p2/predictable_residual_seed42_pilot1000/last.pth`。

## QXS-RDDR-FIXED-V1-CF1-E04-VAL200-FIRST200-REF-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-RDDR-FIXED-V1-CF1-E04-VAL200-FIRST200-REF-FMI-R0 | CF1 第 4 轮 | development_validation | val@0 | 200 | 0.9388 | 0.8551 | 0.0066 | 0.5286 | 0.5589 | 0.4855 |
| QXS-RDDR-FIXED-V1-CF1-E04-VAL200-FIRST200-REF-FMI-R1 | 温和协调 | development_validation | val@0 | 200 | 0.8505 | 0.8512 | 0.0039 | 0.5331 | 0.5823 | 0.3979 |
| QXS-RDDR-FIXED-V1-CF1-E04-VAL200-FIRST200-REF-FMI-R2 | 中等协调 | development_validation | val@0 | 200 | 0.7744 | 0.8374 | 0.0040 | 0.5341 | 0.6002 | 0.3218 |
| QXS-RDDR-FIXED-V1-CF1-E04-VAL200-FIRST200-REF-FMI-R3 | 完全协调 | development_validation | val@0 | 200 | 0.6275 | 0.7603 | 0.0050 | 0.5284 | 0.6185 | 0.2205 |

来源：

- `QXS-RDDR-FIXED-V1-CF1-E04-VAL200-FIRST200-REF-FMI-R0`：`test_result/e2_rddr_fixed_v1/val200/first200/registry_metrics.json`；checkpoint `models/e2_cfdr_v21_frozen/seed42/to_epoch_004/CF1/epoch_004.pth`。
- `QXS-RDDR-FIXED-V1-CF1-E04-VAL200-FIRST200-REF-FMI-R1`：`test_result/e2_rddr_fixed_v1/val200/first200/registry_metrics.json`；checkpoint `models/e2_cfdr_v21_frozen/seed42/to_epoch_004/CF1/epoch_004.pth`。
- `QXS-RDDR-FIXED-V1-CF1-E04-VAL200-FIRST200-REF-FMI-R2`：`test_result/e2_rddr_fixed_v1/val200/first200/registry_metrics.json`；checkpoint `models/e2_cfdr_v21_frozen/seed42/to_epoch_004/CF1/epoch_004.pth`。
- `QXS-RDDR-FIXED-V1-CF1-E04-VAL200-FIRST200-REF-FMI-R3`：`test_result/e2_rddr_fixed_v1/val200/first200/registry_metrics.json`；checkpoint `models/e2_cfdr_v21_frozen/seed42/to_epoch_004/CF1/epoch_004.pth`。

## QXS-RESIDUAL-EXCHANGE-NABF-REGIONS-V1-FIRST

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-RESIDUAL-EXCHANGE-NABF-REGIONS-V1-FIRST | Regional decomposition of archived residual-exchange NAB/F | diagnostic_single_scene | val@0 | 1 | e2=0.0118, candidate=0.0291, delta=0.0173 |

来源：

- `QXS-RESIDUAL-EXCHANGE-NABF-REGIONS-V1-FIRST`：`test_result/e2_residual_exchange_artifact_regions_v1/first/summary.json`；checkpoint `models/e2_residual_local_exchange_full_v1/seed42/epoch_016.pth`。

## QXS-RESIDUAL-EXCHANGE-ROUTING-V1-FIRST

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-RESIDUAL-EXCHANGE-ROUTING-V1-FIRST | Frozen residual exchange write and support-matched uniform control, NAB/F | diagnostic_single_scene | val@0 | 1 | e2=0.0118, on=0.0291, off=0.0291, uniform=0.0292 |

来源：

- `QXS-RESIDUAL-EXCHANGE-ROUTING-V1-FIRST`：`test_result/e2_residual_exchange_routing_v1/first/summary.json`；checkpoint `models/e2_residual_local_exchange_full_v1/seed42/epoch_016.pth`。

## QXS-RESIDUAL-EXCHANGE-ROUTING-V1-VAL64

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-RESIDUAL-EXCHANGE-ROUTING-V1-VAL64 | Frozen residual exchange write and support-matched uniform control, NAB/F | diagnostic_fixed_subset | val@0 | 64 | e2=0.0188, on=0.0261, off=0.0261, uniform=0.0261 |

来源：

- `QXS-RESIDUAL-EXCHANGE-ROUTING-V1-VAL64`：`test_result/e2_residual_exchange_routing_v1/val64/summary.json`；checkpoint `models/e2_residual_local_exchange_full_v1/seed42/epoch_016.pth`。

## QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-ROUTES-VAL64-DENSE

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-ROUTES-VAL64-DENSE-dense | S2 pilot dense | development_validation | val@0 | 64 | route_entropy=1.0938, cos_opt_sar=0.0107, cos_opt_col=0.1477, cos_sar_col=0.1447, optical_selected_fraction=1.0000, optical_top1_fraction=0.0000, optical_weight_mean=0.3001, sar_selected_fraction=1.0000, sar_top1_fraction=0.0000, sar_weight_mean=0.3223, cooperative_selected_fraction=1.0000, cooperative_top1_fraction=1.0000, cooperative_weight_mean=0.3776 |

来源：

- `QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-ROUTES-VAL64-DENSE-dense`：`test_result/s2_expert_pilot_v2/dense_seed42_routes_val64/summary.json`；checkpoint `models/s2_expert_pilot_v2/dense_seed42/final.pth`。

## QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-ROUTES-VAL64-TOP2

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-ROUTES-VAL64-TOP2-top2 | S2 pilot top2 | development_validation | val@0 | 64 | route_entropy=0.6916, cos_opt_sar=0.0065, cos_opt_col=0.0596, cos_sar_col=0.0963, optical_selected_fraction=0.0641, optical_top1_fraction=0.0000, optical_weight_mean=0.0304, sar_selected_fraction=0.9359, sar_top1_fraction=0.0000, sar_weight_mean=0.4421, cooperative_selected_fraction=1.0000, cooperative_top1_fraction=1.0000, cooperative_weight_mean=0.5274 |

来源：

- `QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-ROUTES-VAL64-TOP2-top2`：`test_result/s2_expert_pilot_v2/top2_seed42_routes_val64/summary.json`；checkpoint `models/s2_expert_pilot_v2/top2_seed42/final.pth`。

## QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-TRAIN-CONV

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-TRAIN-CONV-conv | S2 pilot conv | training_complete | train@0 | 1024 | train_loss=0.8120, val_loss=0.7742 |

来源：

- `QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-TRAIN-CONV-conv`：`models/s2_expert_pilot_v2/conv_seed42/history.csv`；checkpoint `models/s2_expert_pilot_v2/conv_seed42/final.pth`。

## QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-TRAIN-DENSE

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-TRAIN-DENSE-dense | S2 pilot dense | training_complete | train@0 | 1024 | train_loss=0.7662, val_loss=0.7454 |

来源：

- `QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-TRAIN-DENSE-dense`：`models/s2_expert_pilot_v2/dense_seed42/history.csv`；checkpoint `models/s2_expert_pilot_v2/dense_seed42/final.pth`。

## QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-TRAIN-E2_FT

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-TRAIN-E2_FT-e2_ft | S2 pilot e2_ft | training_complete | train@0 | 1024 | train_loss=0.7211, val_loss=0.7112 |

来源：

- `QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-TRAIN-E2_FT-e2_ft`：`models/s2_expert_pilot_v2/e2_ft_seed42/history.csv`；checkpoint `models/s2_expert_pilot_v2/e2_ft_seed42/final.pth`。

## QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-TRAIN-TOP2

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-TRAIN-TOP2-top2 | S2 pilot top2 | training_complete | train@0 | 1024 | train_loss=0.7619, val_loss=0.7416 |

来源：

- `QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-TRAIN-TOP2-top2`：`models/s2_expert_pilot_v2/top2_seed42/history.csv`；checkpoint `models/s2_expert_pilot_v2/top2_seed42/final.pth`。

## QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-VAL64-CONV

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-VAL64-CONV-conv | S2 pilot conv | development_validation | val@0 | 64 | — | — | — | — | — | — |

来源：

- `QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-VAL64-CONV-conv`：`test_result/s2_expert_pilot_v2/conv_seed42_val64/metrics.csv`；checkpoint `models/s2_expert_pilot_v2/conv_seed42/final.pth`。

## QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-VAL64-DENSE

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-VAL64-DENSE-dense | S2 pilot dense | development_validation | val@0 | 64 | — | — | — | — | — | — |

来源：

- `QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-VAL64-DENSE-dense`：`test_result/s2_expert_pilot_v2/dense_seed42_val64/metrics.csv`；checkpoint `models/s2_expert_pilot_v2/dense_seed42/final.pth`。

## QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-VAL64-E2_FT

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-VAL64-E2_FT-e2_ft | S2 pilot e2_ft | development_validation | val@0 | 64 | — | — | — | — | — | — |

来源：

- `QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-VAL64-E2_FT-e2_ft`：`test_result/s2_expert_pilot_v2/e2_ft_seed42_val64/metrics.csv`；checkpoint `models/s2_expert_pilot_v2/e2_ft_seed42/final.pth`。

## QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-VAL64-TOP2

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-VAL64-TOP2-top2 | S2 pilot top2 | development_validation | val@0 | 64 | — | — | — | — | — | — |

来源：

- `QXS-S2-EXPERT-PILOT-V2-SEED42-5329e07c38db-VAL64-TOP2-top2`：`test_result/s2_expert_pilot_v2/top2_seed42_val64/metrics.csv`；checkpoint `models/s2_expert_pilot_v2/top2_seed42/final.pth`。

## QXS-SCFR-MATCHED-matched_adamw_restart-E2-SCFR-J-Continue

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-SCFR-MATCHED-matched_adamw_restart-E2-SCFR-J-Continue | SCFR-J-Continue | training_complete | train@0 | 8000 | intensity=0.1039, weighted_gradient=0.6568, weighted_relation=0.0071, total=0.7678, recovery_O=0.0164, recovery_S=0.0221, optimized_total=1.1572 |

来源：

- `QXS-SCFR-MATCHED-matched_adamw_restart-E2-SCFR-J-Continue`：`models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_002/SCFR-J-Continue/run_metadata.json`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_002/SCFR-J-Continue/epoch_002.pth`。

## QXS-SCFR-MATCHED-matched_adamw_restart-E2-V2-H-Continue

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-SCFR-MATCHED-matched_adamw_restart-E2-V2-H-Continue | V2-H-Continue | training_complete | train@0 | 8000 | intensity=0.1032, weighted_gradient=0.6557, weighted_relation=0.0068, total=0.7657, recovery_O=0.0000, recovery_S=0.0000, optimized_total=0.7657 |

来源：

- `QXS-SCFR-MATCHED-matched_adamw_restart-E2-V2-H-Continue`：`models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_002/V2-H-Continue/run_metadata.json`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_002/V2-H-Continue/epoch_002.pth`。

## QXS-SCFR-MATCHED-matched_adamw_restart-E2-VAL200

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-SCFR-MATCHED-matched_adamw_restart-E2-VAL200-V2-H | V2-H | validation_complete | val@0 | 200 | EN=7.3228, MI=4.5796, FMI=0.7548, PSNR=13.7518, Qabf=0.8239, Nabf=0.0287, AG=18.7661, SF=44.6305, SD=53.9839, CC=0.5568, SCD=1.5388, SSIM=0.5310, MS_SSIM=0.5818, VIF=0.4163 |
| QXS-SCFR-MATCHED-matched_adamw_restart-E2-VAL200-SCFR-J | SCFR-J | validation_complete | val@0 | 200 | EN=7.3142, MI=4.5784, FMI=0.7470, PSNR=13.7809, Qabf=0.8240, Nabf=0.0180, AG=18.5631, SF=44.1940, SD=53.4224, CC=0.5571, SCD=1.5135, SSIM=0.5327, MS_SSIM=0.5830, VIF=0.4172 |
| QXS-SCFR-MATCHED-matched_adamw_restart-E2-VAL200-V2-H-Continue | V2-H-Continue | validation_complete | val@0 | 200 | EN=7.3324, MI=4.6026, FMI=0.7469, PSNR=13.7564, Qabf=0.8243, Nabf=0.0266, AG=18.7289, SF=44.5050, SD=53.7567, CC=0.5569, SCD=1.5401, SSIM=0.5311, MS_SSIM=0.5820, VIF=0.4181 |
| QXS-SCFR-MATCHED-matched_adamw_restart-E2-VAL200-SCFR-J-Continue | SCFR-J-Continue | validation_complete | val@0 | 200 | EN=7.3169, MI=4.5699, FMI=0.7555, PSNR=13.8120, Qabf=0.8241, Nabf=0.0166, AG=18.5662, SF=44.1488, SD=53.3054, CC=0.5575, SCD=1.5155, SSIM=0.5318, MS_SSIM=0.5831, VIF=0.4156 |

来源：

- `QXS-SCFR-MATCHED-matched_adamw_restart-E2-VAL200-V2-H`：`test_result/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_002/val200/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-SCFR-MATCHED-matched_adamw_restart-E2-VAL200-SCFR-J`：`test_result/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_002/val200/registry_metrics.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-J/epoch_001.pth`。
- `QXS-SCFR-MATCHED-matched_adamw_restart-E2-VAL200-V2-H-Continue`：`test_result/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_002/val200/registry_metrics.json`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_002/V2-H-Continue/epoch_002.pth`。
- `QXS-SCFR-MATCHED-matched_adamw_restart-E2-VAL200-SCFR-J-Continue`：`test_result/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_002/val200/registry_metrics.json`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_002/SCFR-J-Continue/epoch_002.pth`。

## QXS-SCFR-MATCHED-matched_adamw_restart-E3-SCFR-J-Continue

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-SCFR-MATCHED-matched_adamw_restart-E3-SCFR-J-Continue | SCFR-J-Continue | training_complete | train@0 | 8000 | intensity=0.1040, weighted_gradient=0.6511, weighted_relation=0.0067, total=0.7619, recovery_O=0.0156, recovery_S=0.0212, optimized_total=1.1336 |

来源：

- `QXS-SCFR-MATCHED-matched_adamw_restart-E3-SCFR-J-Continue`：`models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_003/SCFR-J-Continue/run_metadata.json`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_003/SCFR-J-Continue/epoch_003.pth`。

## QXS-SCFR-MATCHED-matched_adamw_restart-E3-V2-H-Continue

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-SCFR-MATCHED-matched_adamw_restart-E3-V2-H-Continue | V2-H-Continue | training_complete | train@0 | 8000 | intensity=0.1031, weighted_gradient=0.6508, weighted_relation=0.0066, total=0.7605, recovery_O=0.0000, recovery_S=0.0000, optimized_total=0.7605 |

来源：

- `QXS-SCFR-MATCHED-matched_adamw_restart-E3-V2-H-Continue`：`models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_003/V2-H-Continue/run_metadata.json`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_003/V2-H-Continue/epoch_003.pth`。

## QXS-SCFR-MATCHED-matched_adamw_restart-E3-VAL200

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-SCFR-MATCHED-matched_adamw_restart-E3-VAL200-V2-H | V2-H | validation_complete | val@0 | 200 | EN=7.3228, MI=4.5796, FMI=0.7548, PSNR=13.7518, Qabf=0.8239, Nabf=0.0287, AG=18.7661, SF=44.6305, SD=53.9839, CC=0.5568, SCD=1.5388, SSIM=0.5310, MS_SSIM=0.5812, VIF=0.4163 |
| QXS-SCFR-MATCHED-matched_adamw_restart-E3-VAL200-SCFR-J | SCFR-J | validation_complete | val@0 | 200 | EN=7.3142, MI=4.5784, FMI=0.7470, PSNR=13.7809, Qabf=0.8240, Nabf=0.0180, AG=18.5631, SF=44.1940, SD=53.4224, CC=0.5571, SCD=1.5135, SSIM=0.5327, MS_SSIM=0.5826, VIF=0.4172 |
| QXS-SCFR-MATCHED-matched_adamw_restart-E3-VAL200-V2-H-Continue | V2-H-Continue | validation_complete | val@0 | 200 | EN=7.3204, MI=4.5862, FMI=0.7371, PSNR=13.8223, Qabf=0.8247, Nabf=0.0244, AG=18.7269, SF=44.4662, SD=53.6090, CC=0.5571, SCD=1.5312, SSIM=0.5304, MS_SSIM=0.5817, VIF=0.4169 |
| QXS-SCFR-MATCHED-matched_adamw_restart-E3-VAL200-SCFR-J-Continue | SCFR-J-Continue | validation_complete | val@0 | 200 | EN=7.3211, MI=4.5218, FMI=0.7587, PSNR=13.7665, Qabf=0.8239, Nabf=0.0250, AG=18.7118, SF=44.5301, SD=53.7880, CC=0.5571, SCD=1.5519, SSIM=0.5319, MS_SSIM=0.5815, VIF=0.4155 |

来源：

- `QXS-SCFR-MATCHED-matched_adamw_restart-E3-VAL200-V2-H`：`test_result/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_003/val200/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-SCFR-MATCHED-matched_adamw_restart-E3-VAL200-SCFR-J`：`test_result/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_003/val200/registry_metrics.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-J/epoch_001.pth`。
- `QXS-SCFR-MATCHED-matched_adamw_restart-E3-VAL200-V2-H-Continue`：`test_result/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_003/val200/registry_metrics.json`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_003/V2-H-Continue/epoch_003.pth`。
- `QXS-SCFR-MATCHED-matched_adamw_restart-E3-VAL200-SCFR-J-Continue`：`test_result/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_003/val200/registry_metrics.json`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_003/SCFR-J-Continue/epoch_003.pth`。

## QXS-SCFR-MATCHED-matched_adamw_restart-E4-SCFR-J-Continue

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-SCFR-MATCHED-matched_adamw_restart-E4-SCFR-J-Continue | SCFR-J-Continue | training_complete | train@0 | 8000 | intensity=0.1041, weighted_gradient=0.6465, weighted_relation=0.0066, total=0.7572, recovery_O=0.0153, recovery_S=0.0207, optimized_total=1.1205 |

来源：

- `QXS-SCFR-MATCHED-matched_adamw_restart-E4-SCFR-J-Continue`：`models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/SCFR-J-Continue/run_metadata.json`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/SCFR-J-Continue/epoch_004.pth`。

## QXS-SCFR-MATCHED-matched_adamw_restart-E4-V2-H-Continue

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-SCFR-MATCHED-matched_adamw_restart-E4-V2-H-Continue | V2-H-Continue | training_complete | train@0 | 8000 | intensity=0.1031, weighted_gradient=0.6461, weighted_relation=0.0065, total=0.7557, recovery_O=0.0000, recovery_S=0.0000, optimized_total=0.7557 |

来源：

- `QXS-SCFR-MATCHED-matched_adamw_restart-E4-V2-H-Continue`：`models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/V2-H-Continue/run_metadata.json`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/V2-H-Continue/epoch_004.pth`。

## QXS-SCFR-MATCHED-matched_adamw_restart-E4-VAL200

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-SCFR-MATCHED-matched_adamw_restart-E4-VAL200-V2-H | V2-H | validation_complete | val@0 | 200 | EN=7.3228, MI=4.5796, FMI=0.7548, PSNR=13.7518, Qabf=0.8239, Nabf=0.0287, AG=18.7661, SF=44.6305, SD=53.9839, CC=0.5568, SCD=1.5388, SSIM=0.5310, MS_SSIM=0.5812, VIF=0.4163 |
| QXS-SCFR-MATCHED-matched_adamw_restart-E4-VAL200-SCFR-J | SCFR-J | validation_complete | val@0 | 200 | EN=7.3142, MI=4.5784, FMI=0.7470, PSNR=13.7809, Qabf=0.8240, Nabf=0.0180, AG=18.5631, SF=44.1940, SD=53.4224, CC=0.5571, SCD=1.5135, SSIM=0.5327, MS_SSIM=0.5826, VIF=0.4172 |
| QXS-SCFR-MATCHED-matched_adamw_restart-E4-VAL200-V2-H-Continue | V2-H-Continue | validation_complete | val@0 | 200 | EN=7.3274, MI=4.6197, FMI=0.7557, PSNR=13.7887, Qabf=0.8246, Nabf=0.0197, AG=18.6159, SF=44.3107, SD=53.5486, CC=0.5566, SCD=1.5466, SSIM=0.5322, MS_SSIM=0.5817, VIF=0.4201 |
| QXS-SCFR-MATCHED-matched_adamw_restart-E4-VAL200-SCFR-J-Continue | SCFR-J-Continue | validation_complete | val@0 | 200 | EN=7.3208, MI=4.5654, FMI=0.7649, PSNR=13.7822, Qabf=0.8240, Nabf=0.0245, AG=18.7170, SF=44.5305, SD=53.7526, CC=0.5572, SCD=1.5494, SSIM=0.5310, MS_SSIM=0.5820, VIF=0.4164 |

来源：

- `QXS-SCFR-MATCHED-matched_adamw_restart-E4-VAL200-V2-H`：`test_result/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/val200/registry_metrics.json`；checkpoint `models/e2_mcrl_v2/seed42/V2-H/epoch_001.pth`。
- `QXS-SCFR-MATCHED-matched_adamw_restart-E4-VAL200-SCFR-J`：`test_result/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/val200/registry_metrics.json`；checkpoint `models/e2_scfr_v1/seed42/SCFR-J/epoch_001.pth`。
- `QXS-SCFR-MATCHED-matched_adamw_restart-E4-VAL200-V2-H-Continue`：`test_result/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/val200/registry_metrics.json`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/V2-H-Continue/epoch_004.pth`。
- `QXS-SCFR-MATCHED-matched_adamw_restart-E4-VAL200-SCFR-J-Continue`：`test_result/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/val200/registry_metrics.json`；checkpoint `models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/SCFR-J-Continue/epoch_004.pth`。

## QXS-SPIE-ANALYTIC-V1-VAL1000-REFERENCE-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-SPIE-ANALYTIC-V1-VAL1000-REFERENCE-FMI-P0 | LWPD E2 光学 Base 锚定 | development_validation | val@0 | 1000 | 0.6888 | 0.8158 | 0.0189 | 0.5280 | 0.5860 | 0.3933 |
| QXS-SPIE-ANALYTIC-V1-VAL1000-REFERENCE-FMI-P1 | 有效区域双源平均 | development_validation | val@0 | 1000 | 0.3342 | 0.4335 | 0.0000 | 0.5305 | 0.6399 | 0.2320 |
| QXS-SPIE-ANALYTIC-V1-VAL1000-REFERENCE-FMI-P2 | SPIE 强度参考场 | development_validation | val@0 | 1000 | 0.2372 | 0.2568 | 0.0001 | 0.5330 | 0.6256 | 0.2329 |
| QXS-SPIE-ANALYTIC-V1-VAL1000-REFERENCE-FMI-P3 | SPIE 筛泊松解析融合 | development_validation | val@0 | 1000 | 0.2753 | 0.2759 | 0.0010 | 0.5335 | 0.6198 | 0.2571 |

来源：

- `QXS-SPIE-ANALYTIC-V1-VAL1000-REFERENCE-FMI-P0`：`test_result/spie_analytic_v1/val1000/registry_metrics.json`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-SPIE-ANALYTIC-V1-VAL1000-REFERENCE-FMI-P1`：`test_result/spie_analytic_v1/val1000/registry_metrics.json`。
- `QXS-SPIE-ANALYTIC-V1-VAL1000-REFERENCE-FMI-P2`：`test_result/spie_analytic_v1/val1000/registry_metrics.json`。
- `QXS-SPIE-ANALYTIC-V1-VAL1000-REFERENCE-FMI-P3`：`test_result/spie_analytic_v1/val1000/registry_metrics.json`。

## QXS-TEST1000-C01-AND-CLAMP-ARCHIVES-REF-FMI-V1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-TEST1000-C01-AND-CLAMP-ARCHIVES-REF-FMI-V1-c01 | C01 train8000 | archived_test_comparison | test@0 | 1000 | 0.6907 | 0.8126 | 0.0308 | 0.5277 | 0.5888 | 0.3958 |
| QXS-TEST1000-C01-AND-CLAMP-ARCHIVES-REF-FMI-V1-lwpd_e2_scratch | LWPD E2 从头训练 + 光学 Base 锚定 | archived_test_comparison | test@0 | 1000 | 0.6783 | 0.8130 | 0.0196 | 0.5267 | 0.5891 | 0.3909 |
| QXS-TEST1000-C01-AND-CLAMP-ARCHIVES-REF-FMI-V1-lwpd_e2 | LWPD E2 | archived_test_comparison | test@0 | 1000 | 0.7011 | 0.8129 | 0.0200 | 0.5273 | 0.5893 | 0.3982 |
| QXS-TEST1000-C01-AND-CLAMP-ARCHIVES-REF-FMI-V1-lwpd_e4 | LWPD E4 | archived_test_comparison | test@0 | 1000 | 0.7028 | 0.8120 | 0.0317 | 0.5268 | 0.5865 | 0.3992 |
| QXS-TEST1000-C01-AND-CLAMP-ARCHIVES-REF-FMI-V1-cddfuse_zero_shot | CDDFuse 零样本 | archived_test_comparison | test@0 | 1000 | 0.3974 | 0.6730 | 0.0203 | 0.5434 | 0.6192 | 0.2712 |

来源：

- `QXS-TEST1000-C01-AND-CLAMP-ARCHIVES-REF-FMI-V1-c01`：`test_result/tr0_v1_train8000/seed42/test1000-c01-clamp-comparison-v1/comparison_14_metrics.json`；checkpoint `D:/#imageInfusion/CDDFuse/models/tr0_v1_train8000/seed42/C01/epoch_020.pth`。
- `QXS-TEST1000-C01-AND-CLAMP-ARCHIVES-REF-FMI-V1-lwpd_e2_scratch`：`test_result/tr0_v1_train8000/seed42/test1000-c01-clamp-comparison-v1/comparison_14_metrics.json`；checkpoint `D:/#imageInfusion/CDDFuse/models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `QXS-TEST1000-C01-AND-CLAMP-ARCHIVES-REF-FMI-V1-lwpd_e2`：`test_result/tr0_v1_train8000/seed42/test1000-c01-clamp-comparison-v1/comparison_14_metrics.json`；checkpoint `D:/#imageInfusion/CDDFuse/models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-TEST1000-C01-AND-CLAMP-ARCHIVES-REF-FMI-V1-lwpd_e4`：`test_result/tr0_v1_train8000/seed42/test1000-c01-clamp-comparison-v1/comparison_14_metrics.json`；checkpoint `D:/#imageInfusion/CDDFuse/models/lwpd_qxs_full_v1/e4_seed42/epoch_016.pth`。
- `QXS-TEST1000-C01-AND-CLAMP-ARCHIVES-REF-FMI-V1-cddfuse_zero_shot`：`test_result/tr0_v1_train8000/seed42/test1000-c01-clamp-comparison-v1/comparison_14_metrics.json`；checkpoint `models/CDDFuse_IVF.pth`。

## QXS-TEST1000-PAPER-CLAMP-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0-QXS-TEST1000-PAPER-CLAMP | B0 original CDDFuse | formal_test | test@0 | 1000 | 0.6946 | 0.7138 | 0.1145 | 0.5312 | 0.5737 | 0.3948 |
| B1V5-QXS-TEST1000-PAPER-CLAMP | B1-v5 noise-suppression baseline | formal_test | test@0 | 1000 | 0.2976 | 0.3825 | 0.0522 | 0.5012 | 0.5811 | 0.2359 |
| C0-MINIMAX-QXS-TEST1000-PAPER-CLAMP | C0 frequency-minimax epoch 5 | formal_test | test@0 | 1000 | 0.4358 | 0.5905 | 0.0585 | 0.5145 | 0.5931 | 0.2503 |
| SPD-E1IMAGE-QXS-TEST1000-PAPER-CLAMP | E1 SPD image preprocessing | formal_test | test@0 | 1000 | 0.2532 | 0.3104 | 0.0454 | 0.4791 | 0.5894 | 0.2077 |
| SPD-E2FEATURE-QXS-TEST1000-PAPER-CLAMP | E2 SPD feature purification | formal_test | test@0 | 1000 | 0.4307 | 0.6007 | 0.0556 | 0.5204 | 0.5985 | 0.2516 |
| SPD-E2ADAPT-QXS-TEST1000-PAPER-CLAMP | E2-Adapt full 8000/1000 | formal_test_negative | test@0 | 1000 | 0.4112 | 0.5634 | 0.0633 | 0.5101 | 0.5925 | 0.2409 |
| SPD-E2FEATURE-ON-B0-QXS-TEST1000-PAPER-CLAMP | B0 + E2 SPD feature purification | formal_test | test@0 | 1000 | 0.6553 | 0.7015 | 0.0813 | 0.5355 | 0.5810 | 0.3554 |
| SPD-DETAILONLY-ON-B0-QXS-TEST1000-PAPER-CLAMP | B0 + SPD Detail-only (alpha_B=0, alpha_D=1) | formal_test_selected | test@0 | 1000 | 0.6960 | 0.7141 | 0.0933 | 0.5326 | 0.5729 | 0.3958 |
| SPD-DETAILONLY-RETRAINED-ON-B0-QXS-TEST1000-PAPER-CLAMP | B0 + retrained SPD Detail-only | formal_test_main | test@0 | 1000 | 0.6954 | 0.7137 | 0.0946 | 0.5323 | 0.5730 | 0.3953 |
| LWPD-E4-QXS-TEST1000-SEED42 | Complete LWPD E4: directional Haar gating, controlled SAR recovery and phase symmetry | formal_test_main | test@0 | 1000 | 0.7028 | 0.7274 | 0.0984 | 0.5268 | 0.5692 | 0.3992 |
| PAC-MAMBA-QXS-TEST1000-SEED42 | LWPD E4 + phase-antisymmetry-conditioned bi-axial selective SSM | formal_test_main | test@0 | 1000 | 0.7074 | 0.7315 | 0.0740 | 0.5259 | 0.5700 | 0.4047 |
| LWPD-E2-QXS-TEST1000-SEED42 | LWPD E2: fixed Haar with directional context gating | formal_test_supplement | test@0 | 1000 | 0.7011 | 0.7279 | 0.0660 | 0.5273 | 0.5718 | 0.3982 |
| E2-PAC-MAMBA-V1-SEED42-TEST1000 | E2 + PAC-Mamba; unchanged intensity + 10*gradient + 0.1*reconstruction | formal_test_supplement | test@0 | 1000 | 0.7065 | 0.7314 | 0.0797 | 0.5258 | 0.5697 | 0.4048 |

来源：

- `B0-QXS-TEST1000-PAPER-CLAMP`：`test_result/reliability_v4/B0_clamp/metrics.csv`；checkpoint `models/qxslab_saropt_from_ivf/CDDFuse_OS_20260924_012025/best.pth`。
- `B1V5-QXS-TEST1000-PAPER-CLAMP`：`test_result/reliability_v4/B1_v5_seed42/metrics.csv`；checkpoint `models/reliability_v4/B1_v5_seed42/best.pth`。
- `C0-MINIMAX-QXS-TEST1000-PAPER-CLAMP`：`test_result/reliability_v5/frequency_minimax_seed42/metrics.csv`；checkpoint `models/reliability_v5/frequency_minimax_seed42/epoch_005.pth`。
- `SPD-E1IMAGE-QXS-TEST1000-PAPER-CLAMP`：`test_result/v21_softmask/spd_nomask_fusion_test1000_c0full/summary.json`；checkpoint `models/v21_softmask/spd_nomask_seed42/best.pth`。
- `SPD-E2FEATURE-QXS-TEST1000-PAPER-CLAMP`：`test_result/v21_softmask/spd_nomask_fusion_test1000_c0full/summary.json`；checkpoint `models/v21_softmask/spd_nomask_seed42/best.pth`。
- `SPD-E2ADAPT-QXS-TEST1000-PAPER-CLAMP`：`test_result/v21_softmask/e2_adapt_full_seed42_test1000/summary.json`；checkpoint `models/v21_softmask/spd_nomask_seed42/best.pth`。
- `SPD-E2FEATURE-ON-B0-QXS-TEST1000-PAPER-CLAMP`：`test_result/v21_softmask/spd_nomask_on_b0_test1000/summary.json`；checkpoint `models/v21_softmask/spd_nomask_seed42/best.pth`。
- `SPD-DETAILONLY-ON-B0-QXS-TEST1000-PAPER-CLAMP`：`test_result/v21_softmask/spd_detail_only_on_b0_test1000/summary.json`；checkpoint `models/v21_softmask/spd_nomask_seed42/best.pth`。
- `SPD-DETAILONLY-RETRAINED-ON-B0-QXS-TEST1000-PAPER-CLAMP`：`test_result/v21_softmask/spd_detail_only_retrained_on_b0_test1000/summary.json`；checkpoint `models/v21_softmask/spd_detail_only_seed42/best.pth`。
- `LWPD-E4-QXS-TEST1000-SEED42`：`test_result/lwpd_qxs_full_v1/e4_seed42_test1000/metrics.csv`；checkpoint `models/lwpd_qxs_full_v1/e4_seed42/epoch_016.pth`。
- `PAC-MAMBA-QXS-TEST1000-SEED42`：`test_result/pac_mamba_qxs_full_v1/seed42_test1000/metrics.csv`；checkpoint `models/pac_mamba_qxs_full_v1/seed42/epoch_012.pth`。
- `LWPD-E2-QXS-TEST1000-SEED42`：`test_result/lwpd_qxs_full_v1/e2_seed42_test1000/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `E2-PAC-MAMBA-V1-SEED42-TEST1000`：`test_result/e2_pac_mamba_v1/test1000/seed42/metrics.csv`；checkpoint `models/e2_pac_mamba_v1/seed42/epoch_012.pth`。

## QXS-TEST1000-REFERENCE-V2-CANDIDATE-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-TEST1000-REFERENCE-V2-CANDIDATE-v1-wavelet | Wavelet | reference_candidate_test | test@0 | 1000 | 0.3015 | 0.4387 | 0.0020 | 0.4859 | — | 0.1566 |
| QXS-TEST1000-REFERENCE-V2-CANDIDATE-v1-u2fusion | U2Fusion（多曝光权重，零样本） | reference_candidate_test | test@0 | 1000 | 0.4516 | 0.4243 | 0.0000 | 0.5290 | — | 0.2292 |
| QXS-TEST1000-REFERENCE-V2-CANDIDATE-v1-laplacian | Laplacian | reference_candidate_test | test@0 | 1000 | 0.4139 | 0.6960 | 0.0450 | 0.4991 | — | 0.2093 |
| QXS-TEST1000-REFERENCE-V2-CANDIDATE-v1-cddfuse_zero_shot | CDDFuse 零样本（clamp） | reference_candidate_test | test@0 | 1000 | 0.3856 | 0.6730 | 0.0203 | 0.5434 | — | 0.2712 |
| QXS-TEST1000-REFERENCE-V2-CANDIDATE-v1-lwpd_e4 | LWPD E4 | reference_candidate_test | test@0 | 1000 | 0.4381 | 0.8120 | 0.0317 | 0.5268 | — | 0.3992 |
| QXS-TEST1000-REFERENCE-V2-CANDIDATE-v1-lwpd_e2 | LWPD E2 | reference_candidate_test | test@0 | 1000 | 0.4401 | 0.8129 | 0.0200 | 0.5273 | — | 0.3982 |
| QXS-TEST1000-REFERENCE-V2-CANDIDATE-v1-lwpd_e2_scratch | LWPD E2 从头训练（光学 Base，零初始化修正） | reference_candidate_test | test@0 | 1000 | 0.4347 | 0.8130 | 0.0196 | 0.5267 | — | 0.3909 |

来源：

- `QXS-TEST1000-REFERENCE-V2-CANDIDATE-v1-wavelet`：`test_result/qxs_reference_v2_candidate_test1000_v1/wavelet/metrics.csv`。
- `QXS-TEST1000-REFERENCE-V2-CANDIDATE-v1-u2fusion`：`test_result/qxs_reference_v2_candidate_test1000_v1/u2fusion/metrics.csv`；checkpoint `../comparation/U2Fusion-main/model/model.pth`。
- `QXS-TEST1000-REFERENCE-V2-CANDIDATE-v1-laplacian`：`test_result/qxs_reference_v2_candidate_test1000_v1/laplacian/metrics.csv`。
- `QXS-TEST1000-REFERENCE-V2-CANDIDATE-v1-cddfuse_zero_shot`：`test_result/qxs_reference_v2_candidate_test1000_v1/cddfuse_zero_shot/metrics.csv`；checkpoint `models/CDDFuse_IVF.pth`。
- `QXS-TEST1000-REFERENCE-V2-CANDIDATE-v1-lwpd_e4`：`test_result/qxs_reference_v2_candidate_test1000_v1/lwpd_e4/metrics.csv`；checkpoint `D:/#imageInfusion/CDDFuse/models/lwpd_qxs_full_v1/e4_seed42/epoch_016.pth`。
- `QXS-TEST1000-REFERENCE-V2-CANDIDATE-v1-lwpd_e2`：`test_result/qxs_reference_v2_candidate_test1000_v1/lwpd_e2/metrics.csv`；checkpoint `D:/#imageInfusion/CDDFuse/models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-TEST1000-REFERENCE-V2-CANDIDATE-v1-lwpd_e2_scratch`：`test_result/qxs_reference_v2_candidate_test1000_v1/lwpd_e2_scratch/metrics.csv`；checkpoint `D:/#imageInfusion/CDDFuse/models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-TEST1000-REFERENCE-V2-LEGACY-FMI-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-TEST1000-REFERENCE-V2-LEGACY-FMI-v1-wavelet | Wavelet | reference_candidate_test | test@0 | 1000 | 0.3125 | 0.4387 | 0.0020 | 0.4859 | — | 0.1566 |
| QXS-TEST1000-REFERENCE-V2-LEGACY-FMI-v1-u2fusion | U2Fusion（多曝光权重，零样本） | reference_candidate_test | test@0 | 1000 | 0.3355 | 0.4243 | 0.0000 | 0.5290 | — | 0.2292 |
| QXS-TEST1000-REFERENCE-V2-LEGACY-FMI-v1-laplacian | Laplacian | reference_candidate_test | test@0 | 1000 | 0.4964 | 0.6960 | 0.0450 | 0.4991 | — | 0.2093 |
| QXS-TEST1000-REFERENCE-V2-LEGACY-FMI-v1-cddfuse_zero_shot | CDDFuse 零样本（clamp） | reference_candidate_test | test@0 | 1000 | 0.3974 | 0.6730 | 0.0203 | 0.5434 | — | 0.2712 |
| QXS-TEST1000-REFERENCE-V2-LEGACY-FMI-v1-lwpd_e4 | LWPD E4 | reference_candidate_test | test@0 | 1000 | 0.7028 | 0.8120 | 0.0317 | 0.5268 | — | 0.3992 |
| QXS-TEST1000-REFERENCE-V2-LEGACY-FMI-v1-lwpd_e2 | LWPD E2 | reference_candidate_test | test@0 | 1000 | 0.7011 | 0.8129 | 0.0200 | 0.5273 | — | 0.3982 |
| QXS-TEST1000-REFERENCE-V2-LEGACY-FMI-v1-lwpd_e2_scratch | LWPD E2 从头训练（光学 Base，零初始化修正） | reference_candidate_test | test@0 | 1000 | 0.6783 | 0.8130 | 0.0196 | 0.5267 | — | 0.3909 |

来源：

- `QXS-TEST1000-REFERENCE-V2-LEGACY-FMI-v1-wavelet`：`test_result/qxs_reference_v2_legacy_fmi_test1000_v1/wavelet/metrics.csv`。
- `QXS-TEST1000-REFERENCE-V2-LEGACY-FMI-v1-u2fusion`：`test_result/qxs_reference_v2_legacy_fmi_test1000_v1/u2fusion/metrics.csv`；checkpoint `../comparation/U2Fusion-main/model/model.pth`。
- `QXS-TEST1000-REFERENCE-V2-LEGACY-FMI-v1-laplacian`：`test_result/qxs_reference_v2_legacy_fmi_test1000_v1/laplacian/metrics.csv`。
- `QXS-TEST1000-REFERENCE-V2-LEGACY-FMI-v1-cddfuse_zero_shot`：`test_result/qxs_reference_v2_legacy_fmi_test1000_v1/cddfuse_zero_shot/metrics.csv`；checkpoint `models/CDDFuse_IVF.pth`。
- `QXS-TEST1000-REFERENCE-V2-LEGACY-FMI-v1-lwpd_e4`：`test_result/qxs_reference_v2_legacy_fmi_test1000_v1/lwpd_e4/metrics.csv`；checkpoint `D:/#imageInfusion/CDDFuse/models/lwpd_qxs_full_v1/e4_seed42/epoch_016.pth`。
- `QXS-TEST1000-REFERENCE-V2-LEGACY-FMI-v1-lwpd_e2`：`test_result/qxs_reference_v2_legacy_fmi_test1000_v1/lwpd_e2/metrics.csv`；checkpoint `D:/#imageInfusion/CDDFuse/models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `QXS-TEST1000-REFERENCE-V2-LEGACY-FMI-v1-lwpd_e2_scratch`：`test_result/qxs_reference_v2_legacy_fmi_test1000_v1/lwpd_e2_scratch/metrics.csv`；checkpoint `D:/#imageInfusion/CDDFuse/models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。

## QXS-TR0-V1-seed42-C00-TRAIN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-TR0-V1-seed42-C00-TRAIN | TR0 C00 | training_complete | train@0 | 1024 | train_loss=1.0216, val_loss=0.9973, train_optical_reconstruction=0.0305, train_sar_reconstruction=0.0398 |

来源：

- `QXS-TR0-V1-seed42-C00-TRAIN`：`models/tr0_v1/seed42/C00/history.csv`；checkpoint `models/tr0_v1/seed42/C00/epoch_020.pth`。

## QXS-TR0-V1-seed42-C01-TRAIN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-TR0-V1-seed42-C01-TRAIN | TR0 C01 | training_complete | train@0 | 1024 | train_loss=1.0141, val_loss=1.0092, train_optical_reconstruction=0.0247, train_sar_reconstruction=0.0368 |

来源：

- `QXS-TR0-V1-seed42-C01-TRAIN`：`models/tr0_v1/seed42/C01/history.csv`；checkpoint `models/tr0_v1/seed42/C01/epoch_020.pth`。

## QXS-TR0-V1-seed42-C02-TRAIN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-TR0-V1-seed42-C02-TRAIN | TR0 C02 | training_complete | train@0 | 1024 | train_loss=1.0509, val_loss=1.0429, train_optical_reconstruction=0.0274, train_sar_reconstruction=0.0391 |

来源：

- `QXS-TR0-V1-seed42-C02-TRAIN`：`models/tr0_v1/seed42/C02/history.csv`；checkpoint `models/tr0_v1/seed42/C02/epoch_020.pth`。

## QXS-TR0-V1-seed42-C03-H-TRAIN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-TR0-V1-seed42-C03-H-TRAIN | TR0 C03-H | training_complete | train@0 | 1024 | train_loss=1.0149, val_loss=0.9919, train_optical_reconstruction=0.0291, train_sar_reconstruction=0.0411 |

来源：

- `QXS-TR0-V1-seed42-C03-H-TRAIN`：`models/tr0_v1/seed42/C03-H/history.csv`；checkpoint `models/tr0_v1/seed42/C03-H/epoch_020.pth`。

## QXS-TR0-V1-seed42-C05-F-TRAIN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-TR0-V1-seed42-C05-F-TRAIN | TR0 C05-F | training_complete | train@0 | 1024 | train_loss=1.0054, val_loss=0.9867, train_optical_reconstruction=0.0308, train_sar_reconstruction=0.0410 |

来源：

- `QXS-TR0-V1-seed42-C05-F-TRAIN`：`models/tr0_fpcl_v1/seed42/C05-F/history.csv`；checkpoint `models/tr0_fpcl_v1/seed42/C05-F/epoch_020.pth`。

## QXS-TR0-V1-seed42-C10-TRAIN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-TR0-V1-seed42-C10-TRAIN | TR0 C10 | training_complete | train@0 | 1024 | train_loss=1.0644, val_loss=1.0529, train_optical_reconstruction=0.0811, train_sar_reconstruction=0.1000 |

来源：

- `QXS-TR0-V1-seed42-C10-TRAIN`：`models/tr0_v1/seed42/C10/history.csv`；checkpoint `models/tr0_v1/seed42/C10/epoch_020.pth`。

## QXS-TR0-V1-seed42-C11-TRAIN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-TR0-V1-seed42-C11-TRAIN | TR0 C11 | training_complete | train@0 | 1024 | train_loss=1.0104, val_loss=0.9869, train_optical_reconstruction=0.0525, train_sar_reconstruction=0.0833 |

来源：

- `QXS-TR0-V1-seed42-C11-TRAIN`：`models/tr0_v1/seed42/C11/history.csv`；checkpoint `models/tr0_v1/seed42/C11/epoch_020.pth`。

## QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-B0 | TR0 B0 | development_validation | val@0 | 128 | 0.6266 | 0.7885 | 0.0319 | 0.5270 | 0.5887 | 0.3356 |
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C00 | TR0 C00 | development_validation | val@0 | 128 | 0.6486 | 0.7909 | 0.0261 | 0.5324 | 0.5887 | 0.3493 |
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C01 | TR0 C01 | development_validation | val@0 | 128 | 0.6645 | 0.7901 | 0.0282 | 0.5355 | 0.5891 | 0.3525 |
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C02 | TR0 C02 | development_validation | val@0 | 128 | 0.6297 | 0.7922 | 0.0341 | 0.5280 | 0.5862 | 0.3398 |
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C03-H | TR0 C03-H | development_validation | val@0 | 128 | 0.6534 | 0.7904 | 0.0262 | 0.5335 | 0.5893 | 0.3525 |
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C05-F | TR0 C05-F | development_validation | val@0 | 128 | 0.6616 | 0.7908 | 0.0287 | 0.5337 | 0.5881 | 0.3542 |

来源：

- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-B0`：`test_result/tr0_fpcl_v1/seed42/confirm-fpcl-paired-v1/comparison-B0-C00-C01-C02-C03-H-C05-F/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C00`：`test_result/tr0_fpcl_v1/seed42/confirm-fpcl-paired-v1/comparison-B0-C00-C01-C02-C03-H-C05-F/summary.json`；checkpoint `models/tr0_v1/seed42/C00/epoch_020.pth`。
- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C01`：`test_result/tr0_fpcl_v1/seed42/confirm-fpcl-paired-v1/comparison-B0-C00-C01-C02-C03-H-C05-F/summary.json`；checkpoint `models/tr0_v1/seed42/C01/epoch_020.pth`。
- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C02`：`test_result/tr0_fpcl_v1/seed42/confirm-fpcl-paired-v1/comparison-B0-C00-C01-C02-C03-H-C05-F/summary.json`；checkpoint `models/tr0_v1/seed42/C02/epoch_020.pth`。
- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C03-H`：`test_result/tr0_fpcl_v1/seed42/confirm-fpcl-paired-v1/comparison-B0-C00-C01-C02-C03-H-C05-F/summary.json`；checkpoint `models/tr0_v1/seed42/C03-H/epoch_020.pth`。
- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C05-F`：`test_result/tr0_fpcl_v1/seed42/confirm-fpcl-paired-v1/comparison-B0-C00-C01-C02-C03-H-C05-F/summary.json`；checkpoint `models/tr0_fpcl_v1/seed42/C05-F/epoch_020.pth`。

## QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-B0 | TR0 B0 | development_validation | val@0 | 128 | 0.6266 | 0.7885 | 0.0319 | 0.5270 | 0.5887 | 0.3356 |
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-C00 | TR0 C00 | development_validation | val@0 | 128 | 0.6486 | 0.7909 | 0.0261 | 0.5324 | 0.5887 | 0.3493 |
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-C01 | TR0 C01 | development_validation | val@0 | 128 | 0.6645 | 0.7901 | 0.0282 | 0.5355 | 0.5891 | 0.3525 |
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-C02 | TR0 C02 | development_validation | val@0 | 128 | 0.6297 | 0.7922 | 0.0341 | 0.5280 | 0.5862 | 0.3398 |
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-C03-H | TR0 C03-H | development_validation | val@0 | 128 | 0.6534 | 0.7904 | 0.0262 | 0.5335 | 0.5893 | 0.3525 |

来源：

- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-B0`：`test_result/tr0_v1/seed42/confirm-hcsl-paired-v1/comparison-B0-C00-C01-C02-C03-H/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-C00`：`test_result/tr0_v1/seed42/confirm-hcsl-paired-v1/comparison-B0-C00-C01-C02-C03-H/summary.json`；checkpoint `models/tr0_v1/seed42/C00/epoch_020.pth`。
- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-C01`：`test_result/tr0_v1/seed42/confirm-hcsl-paired-v1/comparison-B0-C00-C01-C02-C03-H/summary.json`；checkpoint `models/tr0_v1/seed42/C01/epoch_020.pth`。
- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-C02`：`test_result/tr0_v1/seed42/confirm-hcsl-paired-v1/comparison-B0-C00-C01-C02-C03-H/summary.json`；checkpoint `models/tr0_v1/seed42/C02/epoch_020.pth`。
- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-C03-H`：`test_result/tr0_v1/seed42/confirm-hcsl-paired-v1/comparison-B0-C00-C01-C02-C03-H/summary.json`；checkpoint `models/tr0_v1/seed42/C03-H/epoch_020.pth`。

## QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1-B0 | TR0 B0 | development_validation | val@0 | 128 | 0.6266 | 0.7885 | 0.0319 | 0.5270 | 0.5887 | 0.3356 |
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1-C00 | TR0 C00 | development_validation | val@0 | 128 | 0.6486 | 0.7909 | 0.0261 | 0.5324 | 0.5887 | 0.3493 |
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1-C01 | TR0 C01 | development_validation | val@0 | 128 | 0.6645 | 0.7901 | 0.0282 | 0.5355 | 0.5891 | 0.3525 |
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1-C02 | TR0 C02 | development_validation | val@0 | 128 | 0.6297 | 0.7922 | 0.0341 | 0.5280 | 0.5862 | 0.3398 |

来源：

- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1-B0`：`test_result/tr0_v1/seed42/confirm-c02-paired-v1/comparison-B0-C00-C01-C02/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1-C00`：`test_result/tr0_v1/seed42/confirm-c02-paired-v1/comparison-B0-C00-C01-C02/summary.json`；checkpoint `models/tr0_v1/seed42/C00/epoch_020.pth`。
- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1-C01`：`test_result/tr0_v1/seed42/confirm-c02-paired-v1/comparison-B0-C00-C01-C02/summary.json`；checkpoint `models/tr0_v1/seed42/C01/epoch_020.pth`。
- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1-C02`：`test_result/tr0_v1/seed42/confirm-c02-paired-v1/comparison-B0-C00-C01-C02/summary.json`；checkpoint `models/tr0_v1/seed42/C02/epoch_020.pth`。

## QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-REF-FMI-T1-PAIRED-V1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-REF-FMI-T1-PAIRED-V1-B0 | TR0 B0 | development_validation | val@0 | 128 | 0.6266 | 0.7885 | 0.0319 | 0.5270 | 0.5887 | 0.3356 |
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-REF-FMI-T1-PAIRED-V1-C00 | TR0 C00 | development_validation | val@0 | 128 | 0.6486 | 0.7909 | 0.0261 | 0.5324 | 0.5887 | 0.3493 |
| QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-REF-FMI-T1-PAIRED-V1-C01 | TR0 C01 | development_validation | val@0 | 128 | 0.6645 | 0.7901 | 0.0282 | 0.5355 | 0.5891 | 0.3525 |

来源：

- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-REF-FMI-T1-PAIRED-V1-B0`：`test_result/tr0_v1/seed42/confirm-t1-paired-v1/comparison-B0-C00-C01/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-REF-FMI-T1-PAIRED-V1-C00`：`test_result/tr0_v1/seed42/confirm-t1-paired-v1/comparison-B0-C00-C01/summary.json`；checkpoint `models/tr0_v1/seed42/C00/epoch_020.pth`。
- `QXS-TR0-V1-seed42-CONFIRM-B0-C00-C01-REF-FMI-T1-PAIRED-V1-C01`：`test_result/tr0_v1/seed42/confirm-t1-paired-v1/comparison-B0-C00-C01/summary.json`；checkpoint `models/tr0_v1/seed42/C01/epoch_020.pth`。

## QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-B0 | TR0 B0 | development_validation | val@0 | 64 | 0.6306 | 0.7890 | 0.0319 | 0.5293 | 0.5894 | 0.3353 |
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C00 | TR0 C00 | development_validation | val@0 | 64 | 0.6792 | 0.7902 | 0.0261 | 0.5347 | 0.5893 | 0.3469 |
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C01 | TR0 C01 | development_validation | val@0 | 64 | 0.6821 | 0.7894 | 0.0280 | 0.5379 | 0.5908 | 0.3487 |
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C02 | TR0 C02 | development_validation | val@0 | 64 | 0.6324 | 0.7923 | 0.0344 | 0.5294 | 0.5872 | 0.3401 |
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C03-H | TR0 C03-H | development_validation | val@0 | 64 | 0.6731 | 0.7900 | 0.0264 | 0.5355 | 0.5906 | 0.3496 |
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C05-F | TR0 C05-F | development_validation | val@0 | 64 | 0.6699 | 0.7899 | 0.0285 | 0.5360 | 0.5898 | 0.3503 |

来源：

- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-B0`：`test_result/tr0_fpcl_v1/seed42/screen-fpcl-paired-v1/comparison-B0-C00-C01-C02-C03-H-C05-F/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C00`：`test_result/tr0_fpcl_v1/seed42/screen-fpcl-paired-v1/comparison-B0-C00-C01-C02-C03-H-C05-F/summary.json`；checkpoint `models/tr0_v1/seed42/C00/epoch_020.pth`。
- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C01`：`test_result/tr0_fpcl_v1/seed42/screen-fpcl-paired-v1/comparison-B0-C00-C01-C02-C03-H-C05-F/summary.json`；checkpoint `models/tr0_v1/seed42/C01/epoch_020.pth`。
- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C02`：`test_result/tr0_fpcl_v1/seed42/screen-fpcl-paired-v1/comparison-B0-C00-C01-C02-C03-H-C05-F/summary.json`；checkpoint `models/tr0_v1/seed42/C02/epoch_020.pth`。
- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C03-H`：`test_result/tr0_fpcl_v1/seed42/screen-fpcl-paired-v1/comparison-B0-C00-C01-C02-C03-H-C05-F/summary.json`；checkpoint `models/tr0_v1/seed42/C03-H/epoch_020.pth`。
- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-C05-F-REF-FMI-FPCL-PAIRED-V1-C05-F`：`test_result/tr0_fpcl_v1/seed42/screen-fpcl-paired-v1/comparison-B0-C00-C01-C02-C03-H-C05-F/summary.json`；checkpoint `models/tr0_fpcl_v1/seed42/C05-F/epoch_020.pth`。

## QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-B0 | TR0 B0 | development_validation | val@0 | 64 | 0.6306 | 0.7890 | 0.0319 | 0.5293 | 0.5894 | 0.3353 |
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-C00 | TR0 C00 | development_validation | val@0 | 64 | 0.6792 | 0.7902 | 0.0261 | 0.5347 | 0.5893 | 0.3469 |
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-C01 | TR0 C01 | development_validation | val@0 | 64 | 0.6821 | 0.7894 | 0.0280 | 0.5379 | 0.5908 | 0.3487 |
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-C02 | TR0 C02 | development_validation | val@0 | 64 | 0.6324 | 0.7923 | 0.0344 | 0.5294 | 0.5872 | 0.3401 |
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-C03-H | TR0 C03-H | development_validation | val@0 | 64 | 0.6731 | 0.7900 | 0.0264 | 0.5355 | 0.5906 | 0.3496 |

来源：

- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-B0`：`test_result/tr0_v1/seed42/screen-hcsl-paired-v1/comparison-B0-C00-C01-C02-C03-H/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-C00`：`test_result/tr0_v1/seed42/screen-hcsl-paired-v1/comparison-B0-C00-C01-C02-C03-H/summary.json`；checkpoint `models/tr0_v1/seed42/C00/epoch_020.pth`。
- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-C01`：`test_result/tr0_v1/seed42/screen-hcsl-paired-v1/comparison-B0-C00-C01-C02-C03-H/summary.json`；checkpoint `models/tr0_v1/seed42/C01/epoch_020.pth`。
- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-C02`：`test_result/tr0_v1/seed42/screen-hcsl-paired-v1/comparison-B0-C00-C01-C02-C03-H/summary.json`；checkpoint `models/tr0_v1/seed42/C02/epoch_020.pth`。
- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-C03-H-REF-FMI-HCSL-PAIRED-V1-C03-H`：`test_result/tr0_v1/seed42/screen-hcsl-paired-v1/comparison-B0-C00-C01-C02-C03-H/summary.json`；checkpoint `models/tr0_v1/seed42/C03-H/epoch_020.pth`。

## QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1-B0 | TR0 B0 | development_validation | val@0 | 64 | 0.6306 | 0.7890 | 0.0319 | 0.5293 | 0.5894 | 0.3353 |
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1-C00 | TR0 C00 | development_validation | val@0 | 64 | 0.6792 | 0.7902 | 0.0261 | 0.5347 | 0.5893 | 0.3469 |
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1-C01 | TR0 C01 | development_validation | val@0 | 64 | 0.6821 | 0.7894 | 0.0280 | 0.5379 | 0.5908 | 0.3487 |
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1-C02 | TR0 C02 | development_validation | val@0 | 64 | 0.6324 | 0.7923 | 0.0344 | 0.5294 | 0.5872 | 0.3401 |

来源：

- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1-B0`：`test_result/tr0_v1/seed42/screen-c02-paired-v1/comparison-B0-C00-C01-C02/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1-C00`：`test_result/tr0_v1/seed42/screen-c02-paired-v1/comparison-B0-C00-C01-C02/summary.json`；checkpoint `models/tr0_v1/seed42/C00/epoch_020.pth`。
- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1-C01`：`test_result/tr0_v1/seed42/screen-c02-paired-v1/comparison-B0-C00-C01-C02/summary.json`；checkpoint `models/tr0_v1/seed42/C01/epoch_020.pth`。
- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C02-REF-FMI-C02-PAIRED-V1-C02`：`test_result/tr0_v1/seed42/screen-c02-paired-v1/comparison-B0-C00-C01-C02/summary.json`；checkpoint `models/tr0_v1/seed42/C02/epoch_020.pth`。

## QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C10-C11-REF-FMI

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C10-C11-REF-FMI-B0 | TR0 B0 | development_validation | val@0 | 64 | 0.6306 | 0.7890 | 0.0319 | 0.5293 | 0.5904 | 0.3353 |
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C10-C11-REF-FMI-C00 | TR0 C00 | development_validation | val@0 | 64 | 0.6792 | 0.7902 | 0.0261 | 0.5347 | 0.5905 | 0.3469 |
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C10-C11-REF-FMI-C01 | TR0 C01 | development_validation | val@0 | 64 | 0.6821 | 0.7894 | 0.0280 | 0.5379 | 0.5919 | 0.3487 |
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C10-C11-REF-FMI-C10 | TR0 C10 | development_validation | val@0 | 64 | 0.6393 | 0.7853 | 0.0306 | 0.5303 | 0.5910 | 0.3435 |
| QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C10-C11-REF-FMI-C11 | TR0 C11 | development_validation | val@0 | 64 | 0.6820 | 0.7918 | 0.0275 | 0.5341 | 0.5891 | 0.3518 |

来源：

- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C10-C11-REF-FMI-B0`：`test_result/tr0_v1/seed42/screen/comparison-B0-C00-C01-C10-C11/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C10-C11-REF-FMI-C00`：`test_result/tr0_v1/seed42/screen/comparison-B0-C00-C01-C10-C11/summary.json`；checkpoint `models/tr0_v1/seed42/C00/epoch_020.pth`。
- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C10-C11-REF-FMI-C01`：`test_result/tr0_v1/seed42/screen/comparison-B0-C00-C01-C10-C11/summary.json`；checkpoint `models/tr0_v1/seed42/C01/epoch_020.pth`。
- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C10-C11-REF-FMI-C10`：`test_result/tr0_v1/seed42/screen/comparison-B0-C00-C01-C10-C11/summary.json`；checkpoint `models/tr0_v1/seed42/C10/epoch_020.pth`。
- `QXS-TR0-V1-seed42-SCREEN-B0-C00-C01-C10-C11-REF-FMI-C11`：`test_result/tr0_v1/seed42/screen/comparison-B0-C00-C01-C10-C11/summary.json`；checkpoint `models/tr0_v1/seed42/C11/epoch_020.pth`。

## QXS-TR0-V1-train8000-seed42-C01-TRAIN

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| QXS-TR0-V1-train8000-seed42-C01-TRAIN | TR0 C01 | training_complete | train@0 | 8000 | train_loss=0.7357, val_loss=0.7075, train_optical_reconstruction=0.0135, train_sar_reconstruction=0.0109 |

来源：

- `QXS-TR0-V1-train8000-seed42-C01-TRAIN`：`models/tr0_v1_train8000/seed42/C01/history.csv`；checkpoint `models/tr0_v1_train8000/seed42/C01/epoch_020.pth`。

## QXS-TR0-V1-train8000-seed42-TEST1000-C01-REF-FMI-V1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| QXS-TR0-V1-train8000-seed42-TEST1000-C01-REF-FMI-V1 | TR0 C01 train8000 seed42 | formal_test | test@0 | 1000 | 0.6907 | 0.8126 | 0.0308 | 0.5277 | 0.5872 | 0.3958 |

来源：

- `QXS-TR0-V1-train8000-seed42-TEST1000-C01-REF-FMI-V1`：`test_result/tr0_v1_train8000/seed42/test1000-reference-fmi-v1/C01/summary.json`；checkpoint `models/tr0_v1_train8000/seed42/C01/epoch_020.pth`。

## QXS-VAL-FIRST200-PDCF-P1-INTERVENTION-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| PDCF-P1-RESIDUAL-AUDIT-QXS-VAL200 | PDCF P1 prediction-residual intervention audit | development_positive_conditional | val@0 | 200 | c0_FMI=0.4805, c0_Qabf=0.6230, c0_Nabf=0.0489, c0_MS_SSIM=0.5777, c0_VIF=0.2410, original_output_deviation_rms=0.0000, zero_sar_delta_Qabf=-0.5390, spatial_shuffle_delta_Qabf=-0.5244, batch_swap_delta_Qabf=-0.5275, rms_noise_delta_Qabf=-0.5342 |

来源：

- `PDCF-P1-RESIDUAL-AUDIT-QXS-VAL200`：`test_result/pdcf_p1/predictability_seed42_val200/summary.json`；checkpoint `models/pdcf_p1/predictability_seed42/best.pth`。

## QXS-VAL-FIRST200-PDCF-P2-MATCHED-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| PDCF-P2-PREDICTABLE-SINGLEPATH-QXS-VAL200 | PDCF P2 Predictable/Residual single-path pilot | development_negative | val@0 | 200 | 0.3496 | 0.4091 | 0.0748 | 0.4661 | 0.5863 | 0.1719 |
| PDCF-P2-RAW-EVIDENCE-SINGLEPATH-QXS-VAL200 | PDCF P2 capacity-matched Raw Evidence single-path control | development_negative | val@0 | 200 | 0.3377 | 0.3700 | 0.0827 | 0.4579 | 0.5833 | 0.1652 |

来源：

- `PDCF-P2-PREDICTABLE-SINGLEPATH-QXS-VAL200`：`test_result/pdcf_p2/matched_pilots_seed42_val200_gradfix/summary.json`；checkpoint `models/pdcf_p2/predictable_residual_seed42_pilot1000_gradfix/best.pth`。
- `PDCF-P2-RAW-EVIDENCE-SINGLEPATH-QXS-VAL200`：`test_result/pdcf_p2/matched_pilots_seed42_val200_gradfix/summary.json`；checkpoint `models/pdcf_p2/raw_evidence_seed42_pilot1000_gradfix/best.pth`。

## QXS-VAL-FIRST200-PDCF-P2-SCALE-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| PDCF-P2-SCALE-DIAGNOSTIC-QXS-VAL200 | PDCF P2 no-training correction-scale diagnostic | development_negative_terminal | val@0 | 200 | FMI=0.4693, Qabf=0.6130, Nabf=0.0496, SSIM=0.5055, MS_SSIM=0.5789, VIF=0.2368 |

来源：

- `PDCF-P2-SCALE-DIAGNOSTIC-QXS-VAL200`：`test_result/pdcf_p2/scale_diagnostic_seed42_val200/summary.json`；checkpoint `models/pdcf_p2/predictable_residual_seed42_pilot1000_gradfix/best.pth`。

## QXS-VAL-FIRST200-PDCF-P2-SIGNED-SCALE-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| PDCF-P2-SIGNED-C0-QXS-VAL200 | C0 identity in PDCF signed-scale diagnostic | diagnostic_baseline | val@0 | 200 | 0.4805 | 0.6231 | 0.0489 | 0.5063 | 0.5777 | 0.2410 |
| PDCF-P2-SIGNED-PREDICTABLE-NEG010-QXS-VAL200 | PDCF P2 predictable signed correction alpha=-0.1 | development_positive_conditional | val@0 | 200 | 0.5040 | 0.6420 | 0.0480 | 0.5074 | 0.5758 | 0.2496 |
| PDCF-P2-SIGNED-PREDICTABLE-NEG005-QXS-VAL200 | PDCF P2 predictable signed correction alpha=-0.05 | development_positive_conditional | val@0 | 200 | 0.4922 | 0.6327 | 0.0484 | 0.5069 | 0.5767 | 0.2453 |
| PDCF-P2-SIGNED-RAW-NEG010-QXS-VAL200 | PDCF P2 raw signed correction alpha=-0.1 | development_positive_conditional | val@0 | 200 | 0.5033 | 0.6450 | 0.0476 | 0.5076 | 0.5761 | 0.2504 |
| PDCF-P2-SIGNED-RAW-NEG005-QXS-VAL200 | PDCF P2 raw signed correction alpha=-0.05 | development_positive_conditional | val@0 | 200 | 0.4924 | 0.6343 | 0.0482 | 0.5070 | 0.5768 | 0.2457 |

来源：

- `PDCF-P2-SIGNED-C0-QXS-VAL200`：`test_result/pdcf_p2/signed_scale_diagnostic_seed42_val200/summary.json`；checkpoint `models/reliability_v5/frequency_minimax_seed42/best.pth`。
- `PDCF-P2-SIGNED-PREDICTABLE-NEG010-QXS-VAL200`：`test_result/pdcf_p2/signed_scale_diagnostic_seed42_val200/summary.json`；checkpoint `models/pdcf_p2/predictable_residual_seed42_pilot1000_gradfix/best.pth`。
- `PDCF-P2-SIGNED-PREDICTABLE-NEG005-QXS-VAL200`：`test_result/pdcf_p2/signed_scale_diagnostic_seed42_val200/summary.json`；checkpoint `models/pdcf_p2/predictable_residual_seed42_pilot1000_gradfix/best.pth`。
- `PDCF-P2-SIGNED-RAW-NEG010-QXS-VAL200`：`test_result/pdcf_p2/signed_scale_diagnostic_seed42_val200/summary.json`；checkpoint `models/pdcf_p2/raw_evidence_seed42_pilot1000_gradfix/best.pth`。
- `PDCF-P2-SIGNED-RAW-NEG005-QXS-VAL200`：`test_result/pdcf_p2/signed_scale_diagnostic_seed42_val200/summary.json`；checkpoint `models/pdcf_p2/raw_evidence_seed42_pilot1000_gradfix/best.pth`。

## QXS-VAL-FIRST200-SPD-COMPARISON-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| SPD-C0RAW-QXS-VAL200 | C0 raw path in SPD comparison | development | val@0 | 200 | 0.6571 | 0.7387 | 0.0368 | 0.5303 | 0.5775 | 0.3269 |
| SPD-E1IMAGE-QXS-VAL200 | E1 SPD image preprocessing | development | val@0 | 200 | 0.2402 | 0.2610 | 0.0087 | 0.4933 | 0.6034 | 0.1766 |
| SPD-E2FEATURE-QXS-VAL200 | E2 SPD feature purification | development | val@0 | 200 | 0.6513 | 0.7389 | 0.0249 | 0.5333 | 0.5862 | 0.3271 |

来源：

- `SPD-C0RAW-QXS-VAL200`：`test_result/v21_softmask/spd_nomask_fusion_val200/summary.json`；checkpoint `models/reliability_v5/frequency_minimax_baseline_pilot/epoch_005.pth`。
- `SPD-E1IMAGE-QXS-VAL200`：`test_result/v21_softmask/spd_nomask_fusion_val200/summary.json`；checkpoint `models/v21_softmask/spd_nomask_seed42/best.pth`。
- `SPD-E2FEATURE-QXS-VAL200`：`test_result/v21_softmask/spd_nomask_fusion_val200/summary.json`；checkpoint `models/v21_softmask/spd_nomask_seed42/best.pth`。

## QXS-VAL-OFFSET200-LIMIT800-PAPER-CLAMP-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0-QXS-VAL800-PAPER-CLAMP | B0 original CDDFuse | confirmation | val@200 | 800 | 0.6621 | 0.7024 | 0.1163 | 0.5332 | 0.5760 | 0.3785 |
| B1V5-QXS-VAL800-PAPER-CLAMP | B1-v5 noise-suppression baseline | confirmation | val@200 | 800 | 0.3129 | 0.4015 | 0.0554 | 0.5049 | 0.5761 | 0.2492 |

来源：

- `B0-QXS-VAL800-PAPER-CLAMP`：`test_result/reliability_v5/confirmation_val800/B0/metrics.csv`；checkpoint `models/qxslab_saropt_from_ivf/CDDFuse_OS_20260924_012025/best.pth`。
- `B1V5-QXS-VAL800-PAPER-CLAMP`：`test_result/reliability_v5/confirmation_val800/B1_v5/metrics.csv`；checkpoint `models/reliability_v4/B1_v5_seed42/best.pth`。

## QXS-VAL-SCENE4-PRL-INTERVENTION-20261101-E2-FP32

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| LWPD-PRL-DIAG-SCENE4-20261101-E2-FP32 | e2_fp32 | diagnostic_single_scene | val@0 | 1 | 1.1271 | 0.7525 | 0.0511 | 0.5249 | 0.5421 | 0.4762 |

来源：

- `LWPD-PRL-DIAG-SCENE4-20261101-E2-FP32`：`test_result/lwpd_prl_diagnosis_v1/scene4_20261101/e2_fp32/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。

## QXS-VAL-SCENE4-PRL-INTERVENTION-20261101-PRL-AMP

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| LWPD-PRL-DIAG-SCENE4-20261101-PRL-AMP | prl_amp | diagnostic_single_scene | val@0 | 1 | 1.1286 | 0.7524 | 0.0897 | 0.5243 | 0.5406 | 0.4765 |
| LWPD-PRL-DIAG-SCENE4-20261101-PRL-HAAR-AMP | prl_haar_amp | diagnostic_single_scene | val@0 | 1 | 1.1286 | 0.7523 | 0.0899 | 0.5243 | 0.5406 | 0.4765 |

来源：

- `LWPD-PRL-DIAG-SCENE4-20261101-PRL-AMP`：`test_result/lwpd_prl_diagnosis_v1/scene4_20261101/prl_amp/metrics.csv`；checkpoint `models/lwpd_qxs_prl_v1/e2_prl_seed42/epoch_016.pth`。
- `LWPD-PRL-DIAG-SCENE4-20261101-PRL-HAAR-AMP`：`test_result/lwpd_prl_diagnosis_v1/scene4_20261101/prl_haar_amp/metrics.csv`；checkpoint `models/lwpd_qxs_prl_v1/e2_prl_seed42/epoch_016.pth`。

## QXS-VAL-SCENE4-PRL-INTERVENTION-20261101-PRL-FP32

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| LWPD-PRL-DIAG-SCENE4-20261101-PRL-FP32 | prl_fp32 | diagnostic_single_scene | val@0 | 1 | 1.1301 | 0.7524 | 0.0903 | 0.5244 | 0.5406 | 0.4767 |
| LWPD-PRL-DIAG-SCENE4-20261101-PRL-HAAR-FP32 | prl_haar_fp32 | diagnostic_single_scene | val@0 | 1 | 1.1307 | 0.7524 | 0.0903 | 0.5244 | 0.5406 | 0.4766 |

来源：

- `LWPD-PRL-DIAG-SCENE4-20261101-PRL-FP32`：`test_result/lwpd_prl_diagnosis_v1/scene4_20261101/prl_fp32/metrics.csv`；checkpoint `models/lwpd_qxs_prl_v1/e2_prl_seed42/epoch_016.pth`。
- `LWPD-PRL-DIAG-SCENE4-20261101-PRL-HAAR-FP32`：`test_result/lwpd_prl_diagnosis_v1/scene4_20261101/prl_haar_fp32/metrics.csv`；checkpoint `models/lwpd_qxs_prl_v1/e2_prl_seed42/epoch_016.pth`。

## QXS-VAL1000-DIRECT-LWPD-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| DIRECT-R3-QXS-VAL1000-EPOCH9-LWPD-REFERENCE | Direct Fusion R3 epoch 9 reference for LWPD | development_comparison | val@0 | 1000 | 0.7033 | 0.7223 | 0.1084 | 0.5325 | 0.5680 | 0.3927 |
| LWPD-E4-QXS-VAL1000-SEED42 | Complete LWPD E4: directional Haar gating, controlled SAR recovery and phase symmetry | development_positive_conditional | val@0 | 1000 | 0.7092 | 0.7318 | 0.0971 | 0.5280 | 0.5655 | 0.4018 |
| LWPD-E2-QXS-VAL1000-SEED42 | LWPD E2: fixed Haar with directional context gating | development_baseline | val@0 | 1000 | 0.7104 | 0.7324 | 0.0646 | 0.5286 | 0.5678 | 0.4009 |
| LWPD-E2-PRL-QXS-VAL1000-SEED42 | LWPD E2-PRL: Haar-initialized learnable perfect-reconstruction lifting | development_screen_failed | val@0 | 1000 | 0.7110 | 0.7322 | 0.0959 | 0.5279 | 0.5653 | 0.4033 |
| LWPD-E2-LLCTX-V1-SEED42-VAL1000 | E2 + LL-context; unchanged intensity + 10*gradient + 0.1*reconstruction | development_validation | val@0 | 1000 | 0.7072 | 0.7365 | 0.0820 | 0.5266 | 0.5639 | 0.4072 |
| E2-PAC-MAMBA-V1-SEED42-VAL1000 | E2 + PAC-Mamba; unchanged intensity + 10*gradient + 0.1*reconstruction | development_validation | val@0 | 1000 | 0.7119 | 0.7356 | 0.0782 | 0.5272 | 0.5659 | 0.4074 |
| E2-MATCHED-NO-PAC-V1-SEED42-VAL1000 | E2 matched continuation; PAC frozen with exactly zero output | development_validation | val@0 | 1000 | 0.7140 | 0.7353 | 0.0982 | 0.5261 | 0.5656 | 0.4066 |
| E2-PAC-OVERSHOOT-V1-SEED42-E01-VAL1000 | E2 + PAC with L2 Sobel overshoot penalty (2.5), warmup epoch 1 | development_validation | val@0 | 1000 | 0.7120 | 0.7333 | 0.0882 | 0.5289 | 0.5664 | 0.4053 |
| E2-PAC-OVERSHOOT-V1-SEED42-E02-VAL1000 | E2 + PAC with L2 Sobel overshoot penalty (2.5), warmup epoch 2 | development_validation | val@0 | 1000 | 0.7115 | 0.7337 | 0.0741 | 0.5287 | 0.5671 | 0.4057 |
| E2-SCRATCH-TWOSTAGE-V1-SEED42-VAL1000 | Scratch LWPD E2, 4 reconstruction + 12 fusion epochs, original losses | development_validation | val@0 | 1000 | 0.6748 | 0.7237 | 0.1198 | 0.3542 | 0.4424 | 0.3377 |
| E2-SCRATCH-BASE-ANCHOR-V1-SEED42-VAL1000 | Scratch LWPD E2 with optical Base anchor and zero-initialized correction | development_validation | val@0 | 1000 | 0.6888 | 0.7321 | 0.0601 | 0.5280 | 0.5674 | 0.3933 |
| E2-SCRATCH-BASE-ANCHOR-PAC-V1-SEED42-VAL1000 | Scratch optical Base anchored LWPD E2 with PAC-Mamba Detail | development_validation | val@0 | 1000 | 0.6863 | 0.7329 | 0.1239 | 0.5247 | 0.5660 | 0.3924 |
| E2-SCRATCH-STRUCT-JOINT-V1-SEED42-VAL1000 | Scratch LWPD E2 with structure-guided Base–Detail joint fusion | development_validation | val@0 | 1000 | 0.6712 | 0.7301 | 0.1067 | 0.5246 | 0.5668 | 0.3811 |
| E2-SCRATCH-BASE-ANCHOR-V1-SEED42-VAL1000-EPOCH015 | Scratch LWPD E2 with optical Base anchor and zero-initialized correction | development_validation | val@0 | 1000 | 0.6925 | 0.7309 | 0.1016 | 0.5257 | 0.5669 | 0.3905 |

来源：

- `DIRECT-R3-QXS-VAL1000-EPOCH9-LWPD-REFERENCE`：`test_result/direct_fusion_qxs/qxs_direct_seed42_v1/val_extended/r3_epoch_009/metrics.csv`；checkpoint `models/direct_fusion_qxs/qxs_direct_seed42_v1/r3/epoch_009.pth`。
- `LWPD-E4-QXS-VAL1000-SEED42`：`test_result/lwpd_qxs_full_v1/e4_seed42_val1000/metrics.csv`；checkpoint `models/lwpd_qxs_full_v1/e4_seed42/epoch_016.pth`。
- `LWPD-E2-QXS-VAL1000-SEED42`：`test_result/lwpd_qxs_ablation_v1/val1000/e2_seed42/metrics.csv`；checkpoint `models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth`。
- `LWPD-E2-PRL-QXS-VAL1000-SEED42`：`test_result/lwpd_qxs_prl_v1/e2_prl_seed42_val1000/metrics.csv`；checkpoint `models/lwpd_qxs_prl_v1/e2_prl_seed42/epoch_016.pth`。
- `LWPD-E2-LLCTX-V1-SEED42-VAL1000`：`test_result/lwpd_e2_llctx_v1/val1000/seed42/metrics.csv`；checkpoint `models/lwpd_e2_llctx_v1/seed42/epoch_012.pth`。
- `E2-PAC-MAMBA-V1-SEED42-VAL1000`：`test_result/e2_pac_mamba_v1/val1000/seed42/metrics.csv`；checkpoint `models/e2_pac_mamba_v1/seed42/epoch_012.pth`。
- `E2-MATCHED-NO-PAC-V1-SEED42-VAL1000`：`test_result/e2_matched_no_pac_v1/val1000/seed42/metrics.csv`；checkpoint `models/e2_matched_no_pac_v1/seed42/epoch_012.pth`。
- `E2-PAC-OVERSHOOT-V1-SEED42-E01-VAL1000`：`test_result/e2_pac_overshoot_v1/val1000/epoch_001/metrics.csv`；checkpoint `models/e2_pac_overshoot_v1/seed42/epoch_001.pth`。
- `E2-PAC-OVERSHOOT-V1-SEED42-E02-VAL1000`：`test_result/e2_pac_overshoot_v1/val1000/epoch_002/metrics.csv`；checkpoint `models/e2_pac_overshoot_v1/seed42/epoch_002.pth`。
- `E2-SCRATCH-TWOSTAGE-V1-SEED42-VAL1000`：`test_result/e2_scratch_twostage_v1/val1000/seed42/metrics.csv`；checkpoint `models/e2_scratch_twostage_v1/seed42/epoch_016.pth`。
- `E2-SCRATCH-BASE-ANCHOR-V1-SEED42-VAL1000`：`test_result/e2_scratch_base_anchor_v1/val1000/seed42/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_016.pth`。
- `E2-SCRATCH-BASE-ANCHOR-PAC-V1-SEED42-VAL1000`：`test_result/e2_scratch_base_anchor_pac_v1/val1000/seed42/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_pac_v1/seed42/epoch_016.pth`。
- `E2-SCRATCH-STRUCT-JOINT-V1-SEED42-VAL1000`：`test_result/e2_scratch_struct_joint_v1/val1000/seed42/metrics.csv`；checkpoint `models/e2_scratch_struct_joint_v1/seed42/epoch_016.pth`。
- `E2-SCRATCH-BASE-ANCHOR-V1-SEED42-VAL1000-EPOCH015`：`test_result/e2_scratch_base_anchor_v1/val1000/seed42_epoch_015/metrics.csv`；checkpoint `models/e2_scratch_base_anchor_v1/seed42/epoch_015.pth`。

## QXS-VAL1000-E2-GENERAL-LOSS-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| E2-GENERAL-LOSS-V1-B-SEED42-VAL1000 | E2 loss b: grad=10.0, structure=0.0 | development_validation | val@0 | 1000 | 0.7110 | 0.7326 | 0.0657 | 0.5292 | 0.5665 | 0.4025 |
| E2-GENERAL-LOSS-V1-S-SEED42-VAL1000 | E2 loss s: grad=10.0, structure=0.5 | development_validation | val@0 | 1000 | 0.7164 | 0.7322 | 0.0780 | 0.5309 | 0.5678 | 0.4034 |
| E2-G1-V1-G1-SEED42-VAL1000 | E2-G1 PA directional gradient (10), reconstruction (0.1) | development_validation | val@0 | 1000 | 0.3623 | 0.3244 | 0.0266 | 0.5298 | 0.5490 | 0.4953 |

来源：

- `E2-GENERAL-LOSS-V1-B-SEED42-VAL1000`：`test_result/e2_general_loss_v1/val1000/b_seed42/metrics.csv`；checkpoint `models/e2_general_loss_v1/b_seed42/epoch_016.pth`。
- `E2-GENERAL-LOSS-V1-S-SEED42-VAL1000`：`test_result/e2_general_loss_v1/val1000/s_seed42/metrics.csv`；checkpoint `models/e2_general_loss_v1/s_seed42/epoch_016.pth`。
- `E2-G1-V1-G1-SEED42-VAL1000`：`test_result/e2_g1_v1/val1000/g1_seed42/metrics.csv`；checkpoint `models/e2_g1_v1/g1_seed42/epoch_016.pth`。

## QXS-VAL1000-SPD-SCALE-SWEEP-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0-QXS-VAL1000-SPD-SCALE-SWEEP | B0 scale-sweep identity | development_selection | val@0 | 1000 | 0.7122 | 0.7192 | 0.1119 | 0.5324 | 0.5696 | 0.3985 |
| SPD-DETAILONLY-QXS-VAL1000-SCALE-SWEEP | B0 + SPD Detail-only (alpha_B=0, alpha_D=1) | development_selected | val@0 | 1000 | 0.7095 | 0.7195 | 0.0906 | 0.5338 | 0.5688 | 0.3994 |
| SPD-DETAILONLY-RETRAINED-QXS-VAL1000 | B0 + retrained SPD Detail-only | development_comparison | val@0 | 1000 | 0.7104 | 0.7191 | 0.0916 | 0.5335 | 0.5689 | 0.3989 |
| SPD-DETAILONLY-ML-W010-QXS-VAL1000 | B0 + SPD Detail-only + high-confidence M_L (lambda_L=0.10) | development_negative | val@0 | 1000 | 0.7101 | 0.7191 | 0.0926 | 0.5335 | 0.5688 | 0.3990 |
| SPD-LINEGATE-P025-QXS-VAL1000 | B0 + SPD Detail-only + continuity-filtered line gate (p=0.25) | development_negative | val@0 | 1000 | 0.7104 | 0.7191 | 0.0916 | 0.5335 | 0.5689 | 0.3989 |
| SPD-LINEGATE-P050-QXS-VAL1000 | B0 + SPD Detail-only + continuity-filtered line gate (p=0.50) | development_negative | val@0 | 1000 | 0.7106 | 0.7191 | 0.0917 | 0.5335 | 0.5689 | 0.3989 |
| SPD-LINEGATE-P100-QXS-VAL1000 | B0 + SPD Detail-only + continuity-filtered line gate (p=1.00) | development_negative | val@0 | 1000 | 0.7107 | 0.7190 | 0.0918 | 0.5335 | 0.5690 | 0.3988 |
| P1-STABLE-DETAIL-QXS-VAL1000 | B0 + P1 provenance-preserving stable-SAR Detail router | development_negative | val@0 | 1000 | 0.7119 | 0.7191 | 0.1128 | 0.5323 | 0.5696 | 0.3983 |
| P2A-SOURCE-PRESERVING-QXS-VAL1000 | B0 + P2-A source-preserving pseudo-sensing Detail adapter | development_negative | val@0 | 1000 | 0.7073 | 0.7180 | 0.1001 | 0.5330 | 0.5702 | 0.3964 |
| P2A-SCALE025-QXS-VAL1000 | B0 + P2-A source-preserving residual (alpha=0.25) | development_selected | val@0 | 1000 | 0.7111 | 0.7190 | 0.1084 | 0.5326 | 0.5697 | 0.3983 |
| P2A-SCALE050-QXS-VAL1000 | B0 + P2-A source-preserving residual (alpha=0.50) | development_negative | val@0 | 1000 | 0.7097 | 0.7187 | 0.1051 | 0.5327 | 0.5698 | 0.3980 |
| P2A-SCALE075-QXS-VAL1000 | B0 + P2-A source-preserving residual (alpha=0.75) | development_negative | val@0 | 1000 | 0.7084 | 0.7184 | 0.1023 | 0.5329 | 0.5700 | 0.3973 |
| OCAF-V2-INDEPENDENT-AMPLITUDE-QXS-VAL1000 | OCAF-v2 independent additive gates and explicit amplitude | development_negative | val@0 | 1000 | 0.3761 | 0.3263 | 0.0076 | 0.5320 | 0.5463 | 0.5022 |
| OCAF-V1-COUNTERFACTUAL-IDENTITY-QXS-VAL1000 | OCAF-v1 optical-identity counterfactual SAR injection | development_negative | val@0 | 1000 | 0.3836 | 0.3269 | 0.0009 | 0.5320 | 0.5462 | 0.5038 |
| CSR-V2-CALIBRATED-ROUTING-QXS-VAL1000 | Detail-only SPD + calibrated competitive structure routing v2 | development_negative | val@0 | 1000 | 0.7097 | 0.7190 | 0.0870 | 0.5337 | 0.5690 | 0.3984 |
| CSR-V1-DETAIL-SPD-QXS-VAL1000 | Detail-only SPD + competitive visible-structure routing v1 | development_negative | val@0 | 1000 | 0.7103 | 0.7190 | 0.0907 | 0.5335 | 0.5689 | 0.3989 |
| OPTICAL-RESCUE-DETAIL-SPD-QXS-VAL1000 | Detail-only SPD + feature-space Optical Rescue | development_negative | val@0 | 1000 | 0.7100 | 0.7190 | 0.0907 | 0.5335 | 0.5689 | 0.3989 |
| MFFA-V1-PHASE2-QXS-VAL1000 | MFFA v1 frequency-factorized provenance-preserving fusion | development_negative | val@0 | 1000 | 0.3419 | 0.4167 | 0.1150 | 0.4938 | 0.5944 | 0.1882 |

来源：

- `B0-QXS-VAL1000-SPD-SCALE-SWEEP`：`test_result/v21_softmask/spd_scale_sweep_b0_val1000/summary.json`；checkpoint `models/qxslab_saropt_from_ivf/CDDFuse_OS_20260924_012025/best.pth`。
- `SPD-DETAILONLY-QXS-VAL1000-SCALE-SWEEP`：`test_result/v21_softmask/spd_scale_sweep_b0_val1000/summary.json`；checkpoint `models/v21_softmask/spd_nomask_seed42/best.pth`。
- `SPD-DETAILONLY-RETRAINED-QXS-VAL1000`：`test_result/v21_softmask/spd_detail_only_retrained_on_b0_val1000/summary.json`；checkpoint `models/v21_softmask/spd_detail_only_seed42/best.pth`。
- `SPD-DETAILONLY-ML-W010-QXS-VAL1000`：`test_result/v21_softmask/spd_detail_only_ml_w010_on_b0_val1000/summary.json`；checkpoint `models/v21_softmask/spd_detail_only_ml_w010_seed42/best.pth`。
- `SPD-LINEGATE-P025-QXS-VAL1000`：`test_result/v21_softmask/spd_line_gated_detail_val1000/summary.json`；checkpoint `models/v21_softmask/spd_detail_only_seed42/best.pth`。
- `SPD-LINEGATE-P050-QXS-VAL1000`：`test_result/v21_softmask/spd_line_gated_detail_val1000/summary.json`；checkpoint `models/v21_softmask/spd_detail_only_seed42/best.pth`。
- `SPD-LINEGATE-P100-QXS-VAL1000`：`test_result/v21_softmask/spd_line_gated_detail_val1000/summary.json`；checkpoint `models/v21_softmask/spd_detail_only_seed42/best.pth`。
- `P1-STABLE-DETAIL-QXS-VAL1000`：`test_result/fusion_p1/stable_detail_seed42_val1000/summary.json`；checkpoint `models/fusion_p1/stable_detail_seed42/best.pth`。
- `P2A-SOURCE-PRESERVING-QXS-VAL1000`：`test_result/fusion_p2a/source_preserving_seed42_val1000/summary.json`；checkpoint `models/fusion_p2a/source_preserving_seed42/best.pth`。
- `P2A-SCALE025-QXS-VAL1000`：`test_result/fusion_p2a/source_preserving_scale_sweep_val1000/summary.json`；checkpoint `models/fusion_p2a/source_preserving_seed42/best.pth`。
- `P2A-SCALE050-QXS-VAL1000`：`test_result/fusion_p2a/source_preserving_scale_sweep_val1000/summary.json`；checkpoint `models/fusion_p2a/source_preserving_seed42/best.pth`。
- `P2A-SCALE075-QXS-VAL1000`：`test_result/fusion_p2a/source_preserving_scale_sweep_val1000/summary.json`；checkpoint `models/fusion_p2a/source_preserving_seed42/best.pth`。
- `OCAF-V2-INDEPENDENT-AMPLITUDE-QXS-VAL1000`：`test_result/ocaf_v2/independent_amplitude_seed42_val1000/summary.json`；checkpoint `models/ocaf_v2/independent_amplitude_seed42/best.pth`。
- `OCAF-V1-COUNTERFACTUAL-IDENTITY-QXS-VAL1000`：`test_result/ocaf_v1/counterfactual_identity_seed42_val1000/summary.json`；checkpoint `models/ocaf_v1/counterfactual_identity_seed42/best.pth`。
- `CSR-V2-CALIBRATED-ROUTING-QXS-VAL1000`：`test_result/csr_v2/calibrated_routing_seed42_val1000/summary.json`；checkpoint `models/csr_v2/calibrated_routing_seed42/best.pth`。
- `CSR-V1-DETAIL-SPD-QXS-VAL1000`：`test_result/csr_v1/detail_spd_seed42_val1000/summary.json`；checkpoint `models/csr_v1/detail_spd_seed42/best.pth`。
- `OPTICAL-RESCUE-DETAIL-SPD-QXS-VAL1000`：`test_result/optical_rescue/detail_spd_gradfix_seed42_val1000/summary.json`；checkpoint `models/optical_rescue/detail_spd_gradfix_seed42/best.pth`。
- `MFFA-V1-PHASE2-QXS-VAL1000`：`test_result/mffa_v1/phase2_seed42_val1000_evalfix/summary.json`；checkpoint `models/mffa_v1/phase2_seed42/best.pth`。

## RCT-PREDICTIVE_TRANSFER_AUDIT-F3CAA433EDC84FED

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| RCT-PREDICTIVE_TRANSFER_AUDIT-F3CAA433EDC84FED | RCT predictive_transfer_audit | diagnostic_fixed_subset | val@0 | 64 | prediction_scene_count=64.0000, rendered_scene_count=16.0000, calibrated_conditions=384.0000 |

来源：

- `RCT-PREDICTIVE_TRANSFER_AUDIT-F3CAA433EDC84FED`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## RCT-PROBE_FIT-1B7ABB75D81D6215

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| RCT-PROBE_FIT-1B7ABB75D81D6215 | RCT probe_fit | diagnostic_fixed_subset | train@0 | 128 | fit_scene_count=96.0000, calibration_scene_count=32.0000 |

来源：

- `RCT-PROBE_FIT-1B7ABB75D81D6215`：`D:/#imageInfusion/CDDFuse/models/rct_predictive_transfer_v1/train128_seed42/summary.json`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## RCT-TRANSFER-F3CAA433EDC84FED

| 实验 ID | 方法 | 状态 | 数据切分 | N | FMI↑ | QAB/F↑ | NAB/F↓ | SSIM↑ | MS-SSIM↑ | VIF↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| RCT-TRANSFER-F3CAA433EDC84FED-E2 | Frozen E2 e2 | diagnostic_fixed_subset | val@0 | 16 | 0.6364 | 0.7848 | 0.0332 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_NATIVE_MINUS | Frozen E2 optical_native_minus | diagnostic_fixed_subset | val@0 | 16 | 0.6357 | 0.7848 | 0.0333 | 0.5287 | 0.5724 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_NATIVE_PLUS | Frozen E2 optical_native_plus | diagnostic_fixed_subset | val@0 | 16 | 0.6367 | 0.7848 | 0.0330 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_PREDICTIVE_MINUS | Frozen E2 optical_predictive_minus | diagnostic_fixed_subset | val@0 | 16 | 0.6355 | 0.7848 | 0.0332 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_PREDICTIVE_PLUS | Frozen E2 optical_predictive_plus | diagnostic_fixed_subset | val@0 | 16 | 0.6369 | 0.7848 | 0.0331 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_ROLLED_MINUS | Frozen E2 optical_rolled_minus | diagnostic_fixed_subset | val@0 | 16 | 0.6355 | 0.7848 | 0.0332 | 0.5287 | 0.5724 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_ROLLED_PLUS | Frozen E2 optical_rolled_plus | diagnostic_fixed_subset | val@0 | 16 | 0.6368 | 0.7848 | 0.0331 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_SHUFFLED_MINUS | Frozen E2 optical_shuffled_minus | diagnostic_fixed_subset | val@0 | 16 | 0.6366 | 0.7848 | 0.0332 | 0.5287 | 0.5724 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_SHUFFLED_PLUS | Frozen E2 optical_shuffled_plus | diagnostic_fixed_subset | val@0 | 16 | 0.6356 | 0.7848 | 0.0331 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_SWAPPED_MINUS | Frozen E2 optical_swapped_minus | diagnostic_fixed_subset | val@0 | 16 | 0.6356 | 0.7848 | 0.0332 | 0.5287 | 0.5724 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_SWAPPED_PLUS | Frozen E2 optical_swapped_plus | diagnostic_fixed_subset | val@0 | 16 | 0.6367 | 0.7848 | 0.0331 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_UNIFORM_MINUS | Frozen E2 optical_uniform_minus | diagnostic_fixed_subset | val@0 | 16 | 0.6362 | 0.7848 | 0.0332 | 0.5287 | 0.5724 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_UNIFORM_PLUS | Frozen E2 optical_uniform_plus | diagnostic_fixed_subset | val@0 | 16 | 0.6360 | 0.7848 | 0.0331 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-SAR_NATIVE_MINUS | Frozen E2 sar_native_minus | diagnostic_fixed_subset | val@0 | 16 | 0.6360 | 0.7848 | 0.0331 | 0.5287 | 0.5724 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-SAR_NATIVE_PLUS | Frozen E2 sar_native_plus | diagnostic_fixed_subset | val@0 | 16 | 0.6366 | 0.7848 | 0.0332 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-SAR_PREDICTIVE_MINUS | Frozen E2 sar_predictive_minus | diagnostic_fixed_subset | val@0 | 16 | 0.6361 | 0.7848 | 0.0332 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-SAR_PREDICTIVE_PLUS | Frozen E2 sar_predictive_plus | diagnostic_fixed_subset | val@0 | 16 | 0.6365 | 0.7848 | 0.0332 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-SAR_ROLLED_MINUS | Frozen E2 sar_rolled_minus | diagnostic_fixed_subset | val@0 | 16 | 0.6361 | 0.7848 | 0.0331 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-SAR_ROLLED_PLUS | Frozen E2 sar_rolled_plus | diagnostic_fixed_subset | val@0 | 16 | 0.6366 | 0.7848 | 0.0332 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-SAR_SHUFFLED_MINUS | Frozen E2 sar_shuffled_minus | diagnostic_fixed_subset | val@0 | 16 | 0.6367 | 0.7848 | 0.0331 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-SAR_SHUFFLED_PLUS | Frozen E2 sar_shuffled_plus | diagnostic_fixed_subset | val@0 | 16 | 0.6361 | 0.7848 | 0.0332 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-SAR_SWAPPED_MINUS | Frozen E2 sar_swapped_minus | diagnostic_fixed_subset | val@0 | 16 | 0.6363 | 0.7848 | 0.0332 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-SAR_SWAPPED_PLUS | Frozen E2 sar_swapped_plus | diagnostic_fixed_subset | val@0 | 16 | 0.6364 | 0.7848 | 0.0332 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-SAR_UNIFORM_MINUS | Frozen E2 sar_uniform_minus | diagnostic_fixed_subset | val@0 | 16 | 0.6365 | 0.7848 | 0.0331 | 0.5287 | 0.5725 | 0.3355 |
| RCT-TRANSFER-F3CAA433EDC84FED-SAR_UNIFORM_PLUS | Frozen E2 sar_uniform_plus | diagnostic_fixed_subset | val@0 | 16 | 0.6361 | 0.7848 | 0.0332 | 0.5287 | 0.5725 | 0.3355 |

来源：

- `RCT-TRANSFER-F3CAA433EDC84FED-E2`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/e2/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_NATIVE_MINUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/optical_native_minus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_NATIVE_PLUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/optical_native_plus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_PREDICTIVE_MINUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/optical_predictive_minus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_PREDICTIVE_PLUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/optical_predictive_plus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_ROLLED_MINUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/optical_rolled_minus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_ROLLED_PLUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/optical_rolled_plus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_SHUFFLED_MINUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/optical_shuffled_minus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_SHUFFLED_PLUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/optical_shuffled_plus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_SWAPPED_MINUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/optical_swapped_minus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_SWAPPED_PLUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/optical_swapped_plus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_UNIFORM_MINUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/optical_uniform_minus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-OPTICAL_UNIFORM_PLUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/optical_uniform_plus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-SAR_NATIVE_MINUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/sar_native_minus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-SAR_NATIVE_PLUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/sar_native_plus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-SAR_PREDICTIVE_MINUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/sar_predictive_minus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-SAR_PREDICTIVE_PLUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/sar_predictive_plus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-SAR_ROLLED_MINUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/sar_rolled_minus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-SAR_ROLLED_PLUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/sar_rolled_plus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-SAR_SHUFFLED_MINUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/sar_shuffled_minus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-SAR_SHUFFLED_PLUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/sar_shuffled_plus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-SAR_SWAPPED_MINUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/sar_swapped_minus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-SAR_SWAPPED_PLUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/sar_swapped_plus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-SAR_UNIFORM_MINUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/sar_uniform_minus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。
- `RCT-TRANSFER-F3CAA433EDC84FED-SAR_UNIFORM_PLUS`：`D:/#imageInfusion/CDDFuse/test_result/rct_predictive_transfer_v1/train128_val64_audit16_seed42/metrics/sar_uniform_plus/metrics.csv`；checkpoint `models/e2_scratch_original_loss_pilot_v1/seed42/epoch_016.pth`。

## SAR-DESPECKLE-5632STRIPE50-v1

| 实验 ID | 方法 | 状态 | 数据切分 | N | 指标 |
|---|---|---|---|---:|---|
| SPD-NOMASK-SAR-DESPECKLE-INTERNAL50 | SPD no-mask seed42 | internal_confirmation | internal_test_coordinate_group_5632@0 | 50 | PSNR=25.5198, SSIM=0.7140, MAE=0.0418, edge_MAE=0.0169, edge_correlation=0.6623 |
| SPD-DETAILONLY-RETRAINED-SAR-DESPECKLE-INTERNAL50 | SPD Detail-only retrained seed42 | internal_confirmation | internal_test_coordinate_group_5632@0 | 50 | PSNR=25.6083, SSIM=0.7131, MAE=0.0412, edge_MAE=0.0169, edge_correlation=0.6520 |
| SPD-DETAILONLY-ML-W010-SAR-DESPECKLE-INTERNAL50 | SPD Detail-only + high-confidence M_L (lambda_L=0.10) | development_validation | internal_test_coordinate_group_5632@0 | 50 | PSNR=25.6039, SSIM=0.7135, MAE=0.0412, edge_MAE=0.0169, edge_correlation=0.6538 |

来源：

- `SPD-NOMASK-SAR-DESPECKLE-INTERNAL50`：`test_result/v21_softmask/spd_nomask_seed42_internal_test50/summary.json`；checkpoint `models/v21_softmask/spd_nomask_seed42/best.pth`。
- `SPD-DETAILONLY-RETRAINED-SAR-DESPECKLE-INTERNAL50`：`test_result/v21_softmask/spd_detail_only_seed42_internal_test50/summary.json`；checkpoint `models/v21_softmask/spd_detail_only_seed42/best.pth`。
- `SPD-DETAILONLY-ML-W010-SAR-DESPECKLE-INTERNAL50`：`test_result/v21_softmask/spd_detail_only_ml_w010_seed42_internal_test50/summary.json`；checkpoint `models/v21_softmask/spd_detail_only_ml_w010_seed42/best.pth`。

## 已追溯的用户表格

用户给出的 B0、B1-v5、C0-minimax 六项指标均来自 `QXS-TEST1000-PAPER-CLAMP-v1`，可以直接相互比较。
当前 SPD 只有 val200 开发结果，不能直接追加到该正式 test1000 表中；必须在模型冻结后单独执行 test1000 并登记为同一组。
