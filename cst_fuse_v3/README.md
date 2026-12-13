# CST-Fuse V3 实现说明

本目录是独立的 CST-Fuse V3 实现，不覆盖原版 CDDFuse 或历史 LWPD-E2。核心路径包括：

- `HeterogeneousEncoder`：独立零初始化模态适配器和共享 Restormer 主体；SAR 编码采用 source-zero anchoring，保证空 SAR 输入严格映射为零条件特征。
- `MultiLevelFeaturePyramid`：两级固定正交 Haar 特征分解与尺度投影。
- `LocalCrossModalRelation`：3×3 光学 Query/SAR Key-Value 局部匹配和显式 Null Matching。
- `OpticalAnchoredReconstruction`：actual-minus-null 三频带残差、训练集固定统计量归一化、严格 IDWT 成图。
- `SPIRL`：共享扰动场的四状态构造，以及结构传递、扰动抑制和交互稳定损失。

## 数据前置条件

正式训练固定使用 8000/1000/1000 split manifest。`separate` 和 `full` 两种训练臂必须提供人工核验的结构掩码目录；掩码文件名需与场景 ID 相同，非零像素表示核验结构区域。脚本不会把自动梯度候选默认当成真实有效结构。

SAR 数据表示必须通过 `--sar-representation` 明确指定。当前 QXS 8-bit PNG 物理标定不明确时使用 `display`，不得把该设置表述为物理散斑模型。

## 正式运行顺序（Windows CMD）

以下解释器已在本机确认支持 CUDA，并识别 NVIDIA GeForce RTX 4060 Ti。

先用训练集标定固定小波统计量（这是全训练集数据扫描，未由代理执行）：

```cmd
D:\anaconda\envs\lightglue_env\python.exe -m cst_fuse_v3.diagnose_cst_v3 calibrate --data-root ..\datasets\QXSLAB_SAROPT --split-manifest ..\datasets\QXSLAB_SAROPT\splits\cddfuse_8000_1000_1000_seed20260924.json --output configs\cst_v3_band_statistics.json --device cuda
```

从头训练 CST-Arch：

```cmd
D:\anaconda\envs\lightglue_env\python.exe -m cst_fuse_v3.train_cst_v3 --data-root ..\datasets\QXSLAB_SAROPT --split-manifest ..\datasets\QXSLAB_SAROPT\splits\cddfuse_8000_1000_1000_seed20260924.json --band-statistics configs\cst_v3_band_statistics.json --output-dir models\cst_fuse_v3 --run-name arch_seed42 --arm arch --seed 42 --device cuda
```

训练 CST-Aug、CST-Separate 和 CST-Full：

```cmd
D:\anaconda\envs\lightglue_env\python.exe -m cst_fuse_v3.train_cst_v3 --data-root ..\datasets\QXSLAB_SAROPT --split-manifest ..\datasets\QXSLAB_SAROPT\splits\cddfuse_8000_1000_1000_seed20260924.json --band-statistics configs\cst_v3_band_statistics.json --output-dir models\cst_fuse_v3 --run-name aug_seed42 --arm aug --seed 42 --sar-representation display --device cuda
D:\anaconda\envs\lightglue_env\python.exe -m cst_fuse_v3.train_cst_v3 --data-root ..\datasets\QXSLAB_SAROPT --split-manifest ..\datasets\QXSLAB_SAROPT\splits\cddfuse_8000_1000_1000_seed20260924.json --band-statistics configs\cst_v3_band_statistics.json --structure-mask-dir datasets\cst_v3_audited_masks --output-dir models\cst_fuse_v3 --run-name separate_seed42 --arm separate --seed 42 --sar-representation display --device cuda
D:\anaconda\envs\lightglue_env\python.exe -m cst_fuse_v3.train_cst_v3 --data-root ..\datasets\QXSLAB_SAROPT --split-manifest ..\datasets\QXSLAB_SAROPT\splits\cddfuse_8000_1000_1000_seed20260924.json --band-statistics configs\cst_v3_band_statistics.json --structure-mask-dir datasets\cst_v3_audited_masks --output-dir models\cst_fuse_v3 --run-name full_seed42 --arm full --seed 42 --sar-representation display --device cuda
```

正式 test1000 使用旧版 `PaperEvaluator` 的 14 项指标，并保存全部灰度图、RGB 图和三联预览。每次必须指定新的输出目录：

```cmd
D:\anaconda\envs\lightglue_env\python.exe -m cst_fuse_v3.test_cst_v3 --checkpoint models\cst_fuse_v3\full_seed42\epoch_016.pth --data-root ..\datasets\QXSLAB_SAROPT --split-manifest ..\datasets\QXSLAB_SAROPT\splits\cddfuse_8000_1000_1000_seed20260924.json --split test --metric-profile paper --output-dir test_result\cst_fuse_v3\full_seed42_test1000_v1 --device cuda
```

单景机制诊断会输出三频带残差 RMS、四状态响应、STR、STE、NTR、JSR、DICE 和 1 像素 Shift Error：

```cmd
D:\anaconda\envs\lightglue_env\python.exe -m cst_fuse_v3.diagnose_cst_v3 scene --checkpoint models\cst_fuse_v3\full_seed42\epoch_016.pth --data-root ..\datasets\QXSLAB_SAROPT --split-manifest ..\datasets\QXSLAB_SAROPT\splits\cddfuse_8000_1000_1000_seed20260924.json --scene-id 4 --structure-mask datasets\cst_v3_audited_masks\4.png --output-dir test_result\cst_fuse_v3\diagnose_scene4_v1 --sar-representation display --device cuda
```

正式结果产生后还需将唯一输出目录及 checkpoint、manifest、原始指标和元数据登记到 `EXPERIMENT_REGISTRY.json`，然后执行仓库规定的索引校验与渲染。当前尚未产生正式训练或测试结果，因此本次实现不预写实验注册条目。
