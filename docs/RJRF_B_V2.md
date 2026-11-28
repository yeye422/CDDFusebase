# RJRF-B-V2 快速筛选协议

RJRF-B-V2 在 CF1-E04 原 Base Fusion 的末端 GELU 旁增加一项初始输出为零的双变量响应曲面。原融合器完整接收四路注意力特征。原末端 GELU 对固定输出通道上加和相同的预激活使用同一个响应，V2 曲面则可以利用分源贡献的差异。首轮比较 CF1-E04、CF1-FT 和 RJRF-B-V2，只有后两组参与正式训练。

## 成图与初始化

按 Value 来源拆分预激活。光学项使用 `compress` 的 `0:64` 与 `192:256` 两段权重，SAR 项为完整预激活减去光学项。拆分使用实时卷积权重和完整梯度。主分支保持原始 `compress → DWConv → Conv1×1 → GELU` 计算顺序，联合曲面单独加到原修正项上。

复用 V1 的 5×5 双线性 LUT、一张静态曲面、四张区域基曲面、64 通道和 8 组中心化 Softmax。新增查表参数为 8,000，区域条件网络参数单独计入。静态表和条件末层零初始化，四张基曲面独立小幅随机初始化。区域系数初始为零，输出曲面严格为零。原有参数全部继承 CF1-E04。

固定训练集 64 景，以 CF1-E04 特征统计 两路预激活、两路 Base 和两路 Detail 局部 RMS 的逐通道绝对幅值第 75 百分位。尺度冻结，下限为 `1e-6`。P0 使用临时文件做精确全像素分位数统计，256×256 时约需 6 GiB 临时空间。验证逐景记录光学和 SAR 坐标占据 LUT 外侧单元（`|u|≥0.5`）及接近端点（`|u|≥0.95`）的比例。复用的 `linear_rms` 日志列在 V2 表示原 GELU 修正项的 RMS，曲面比值以它为分母。

## Windows CMD

先运行已有 CF1-FT 入口。已有完整轮次会直接复用。如果当前工作区缺少 V1 的 `preflight.json`，先用同一解释器运行 `audit_rjrf_preflight.py --device cuda`。V2 从 CF1-E04 和通过预检的尺度重新初始化，P0 的两次测试更新不写入正式 checkpoint。

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
set "RJRF_PYTHON=D:\anaconda\envs\lightglue_env\python.exe"
"%RJRF_PYTHON%" -u run_rjrf_frozen.py train --device cuda --seed 42 --arms CF1-FT --epochs 2
"%RJRF_PYTHON%" -u audit_rjrf_v2_preflight.py --device cuda
"%RJRF_PYTHON%" -u run_rjrf_v2.py train --device cuda --seed 42 --epochs 2
"%RJRF_PYTHON%" -u run_rjrf_v2.py trend --device cuda --epochs 1 2 --offset 200 --limit 200
```

P0 校验已继承的全部张量、按 Value 分源的独立掩码对照、LUT 边界、正式 FP32 和 CF1-FT 训练精度下的初始成图、两步梯度启动、冻结张量和 checkpoint 往返。首步静态曲面、条件末层和原 Base 参数应有梯度，区域表和条件前置层通常在第二步启动。`--smoke` 可只使用一景，FP16 smoke 使用较低初始 loss scale 供接口检查。正式 P0 锁定 CF1-FT 的已存精度及实际批量配置，精度检查失败会停止当前比较。

正式训练继承 CF1-FT 原融合损失、数据增强、样本排序和每轮种子。Base 与曲面学习率 `1e-4`，Decoder 和成图头 `2.5e-5`。Encoder、LWPD、Detail 参数和尺度冻结。V2 每轮更新上限按对应 CF1-FT checkpoint 的成功更新数确定。两组使用相同的训练数据序列。若 CF1-FT 曾因 AMP 跳步，而 V2 提前达到同样的成功更新数，V2 剩余批次只完成数据读取和增强，并记录尾部样本数。若 V2 遍历完一轮仍达不到有效更新数，则保留失败记录并停止。V2 权重、优化器、scaler、随机状态、训练日志和对照 SHA-256 保存在 `models/e2_rjrf_b_v2/seed42`。

## 筛选和停止

使用 V1 的结构增益、信息保留、NAB/F 和相对 CF1-FT 增量门槛。val200 复用原 DPCA 的 CF1-E04 总分与分源归档，MS-SSIM 锁定原 121 个有效景。两组依照同一个指标协议和同景配对 bootstrap 区间比较。每轮输出到 `test_result/e2_rjrf_b_v2` 的独立验证目录，包含 `screening.json`、`paired_comparison.csv`、`coverage.json` 和 `lut_occupancy.csv`，完成后登记并刷新索引。

- `confirm_val1000` 表示通过综合与同轮增量门槛。第 2 轮通过即可确认第 2 轮。
- `extend_to_epoch4` 表示达到 V1 的边界候选条件且相对 CF1-FT 的增量通过，可延长到第 4 轮。
- SAR MI 或 SAR VIF 相对 CF1-E04 回撤超过 5%，或出现原筛选判定的持续严重信息回撤时，停止当前配置。
- CF1-FT 有结构改善而 V2 未取得明确增量时停止。若两组损失下降但结构指标都没有达到单项目标，则复核监督目标、曲面活跃性和从 Base 到成图的传递。当前配置能判断加入曲面后的整体架构增量，参数容量的影响留待后续同成本对照。

验证第 2 轮的命令如下。第 4 轮若达标，将 `--epoch 2` 改为 `--epoch 4`。

```cmd
"%RJRF_PYTHON%" -u run_rjrf_v2.py validate --device cuda --epoch 2 --limit 1000
```

只有第 2 轮输出 `extend_to_epoch4` 时执行以下续训命令，沿已有对照和候选 checkpoint 继续训练。

```cmd
"%RJRF_PYTHON%" -u run_rjrf_v2.py extend-control --device cuda
"%RJRF_PYTHON%" -u run_rjrf_v2.py train --device cuda --seed 42 --epochs 4
"%RJRF_PYTHON%" -u run_rjrf_v2.py trend --device cuda --epochs 4 --offset 200 --limit 200
```
