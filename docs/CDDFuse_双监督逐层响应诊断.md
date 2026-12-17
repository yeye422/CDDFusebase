# C0+S0 与 C0+D3 的 E5 逐层响应定位

## 目的与边界

沿用 QXS dev64。判断两种监督下，Detail 相对于 Base 的差距在哪个阶段出现、解码阶段能否仅靠特征尺度解释，以及真实成图是否受益于空间对齐的 Detail。实验不训练、不选最佳权重、不接触确认集。分支贡献相等不是成功标准。

## 运行

在 Windows CMD 中执行。包装器固定使用 lightglue_env 和 `--device cuda --metric-profile paper`。check 仅核验文件，smoke 只运行第一景并写入 tmp，正式运行用 evaluate。

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
call run_cddfuse_stage_audit.cmd evaluate && .venv\Scripts\python.exe maintain_experiment_index.py --check --render
```

可选复核命令如下。

```cmd
call run_cddfuse_stage_audit.cmd check
call run_cddfuse_stage_audit.cmd smoke
"D:\anaconda\envs\lightglue_env\python.exe" -B -X utf8 -m unittest test_cddfuse_stage_audit test_cddfuse_branch_audit
```

输出在 `test_result/cddfuse_stage_audit_v1/<协议哈希前12位>_dev64`。本机当前预检路径为 `6989a039d018_dev64`。先跑 S0 再跑 D3，各 64 景。每景成功后原子发布该景缓存。中断后重复原命令，校验并跳过已完成的场景。同一协议不要并发启动。正式结果会自动注册，重复运行不会覆盖已发布结果。若索引校验失败，保留输出，先定位具体报错。

### 复用与校验

- S0 来自 `models/cddfuse_p6d1b_v1/06d76081783f/B0/epoch_005.pth`，D3 来自 `models/cddfuse_p6d1d_v1/a93b2bf49937/D3/epoch_005.pth`。核对 E4 父协议、E5 更新次数、训练顺序与增强指纹。
- 复用正常 RGB 和 paper 评分。重放正常图的 PNG 哈希必须与历史一致。S0 使用原版分支诊断 ac0fb21988cf 的探针做端点校验。D3 直接取 P6-D1-D feb844c0ab92 的原始记录，绕开六组合表中已知的扰动列顺序问题。
- 按场景、类型、种子、剂量、极性核对。两份权重都核验 SAR 完整响应，S0 另核验两源分支归因。已有端点不足以恢复内部层激活，因此要重新前向传播。

## A. 路径追踪

每景 28 个探针，包括同背景点、横竖线、3 组带限颗粒与 SAR 私有候选区域的带通扰动，均含两极性、1.0 和 0.5 两种强度。分别注入光学或 SAR。私有区域的支撑和幅度定义不同，单独解释。光学探针加在该区域时也沿用 SAR 候选掩膜。完整 dev64 共计 64 × 28 × 2 来源 × 2 权重 = 7168 条原始记录，另有 3584 条逐次配对差值。

每次比较只更新一个分支，另一分支和光学直连保持原值。在同一原始输出附近，跟踪扰动前后激活的变化量。路径如下。

```text
encoder → add → fuse → reduce → block1 → block2 → block3 → block4
        → conv1 → act → conv2 → skip → sigmoid
```

| 字段 | 读法 |
|---|---|
| 〈层〉_base、〈层〉_detail | 各支激活变化 RMS 除以输入扰动 RMS，非负 |
| 〈层〉_db | 20 log10(Detail / Base)，−6.02 dB 约等于 1/2，−20 dB 等于 1/10 |
| 〈层〉_step_db | 本层相对上层的比值变化，encoder 为初始差距 |
| 〈层〉_detail_step_db、〈层〉_base_step_db | 该分支本身相对上层的 RMS 增益变化。编码处以输入为参照 |
| 〈段〉_change_db | 分段末端与起点的相对差值，另有分支独立变化，例如 head_detail_change_db |
| base_proj、detail_proj、interaction_gain | 另算两种更新顺序的平均归因和非线性交互，保持与历史口径一致 |
| direct_proj | 仅光学有额外直连贡献，在两条编码路径都更新后加入光学直连测得 |

fusion 表示加和后到各自融合层输出，compression 表示 1×1 降维，transformer 为四个解码块，head 从 block4 到 sigmoid，decoder 覆盖 compression、transformer 和 head，不重复相加。不同层的激活单位可能不同。RMS 变化描述敏感度，不等同于语义信息损失。

单源扰动时另一源恒定，add 的增量理论上等于编码增量。固定光学直连时 skip 也不改变增量。两者应近 0 dB，是实现自检。来源可辨识性另见上一轮 [分支诊断](CDDFuse_原版分支与相加诊断.md)。不能由此推断相加可逆。

## B. 解码器等幅对照

在 BaseFuse、DetailFuse 之后，分别用同一探针产生两个分支扰动。保持背景激活、光学残差及扰动方向不变，把较强的扰动缩小到较弱者的 RMS。分别从该节点送入原解码器。matched_decoder_db 比较两条路径的输出 RMS / 实际注入 RMS。matched_base_proj 等字段仍按原始图像探针能量归一化。该对照匹配能量，不匹配通道方向或空间频谱。

若自然 decoder_change_db 很负且 matched_decoder_db 仍很负，单靠加大 Detail 幅度难以解释全部差距。若等幅后差距显著收窄，先测试分支校准。若绝对变化只发生在 Base，避免将相对降幅误判为 Detail 被抑制。

## C. 真实成图干预

令 D 为 DetailFuse 输出，H 为 D 减去每个通道的空间均值。Base 和光学直连保持不变。S0 与 D3 各有四组。

| 模式 | 输入解码器的 Detail |
|---|---|
| normal | D |
| half | D − 0.5H |
| boost | D + 0.5H |
| shift | D + 0.5 roll(H, 8)，水平循环错位 |

三种修改保持通道均值、注入范数相同，总特征范数可能不同。H 包含所有非恒定成分。先看 boost 减 normal，再看 boost 减 shift，以及 half 减 normal。shift 只改变附加项的位置。循环边界是局限。保存 8 位 RGB，使用 OpenCV YCrCb 的 Y 计算 paper 14 项。各指标在八组共同有限场景上比较。

## 结果与决策

1. 先看 `定位摘要.md` 的 SAR 点、线与颗粒，再查 `stages_summary.csv` 的分层区间和半剂量。按场景先平均种子、极性，再按景等权做 2000 次配对重采样。D3_minus_S0 为同探针差值，区间不代表跨训练种子稳定性。
2. `stages_scene.csv` 为逐景表，`trials.csv` 为逐探针表。提取原始记录时排除 D3_minus_S0。负投影表示反向响应，不能与非负的增益混用。比较点线投影、颗粒增益与区域外响应，检查下游是否优先抑制无效变化。
3. 从 `comparison.md`、`paired_comparison.csv` 及 `changes.csv` 检验真实质量。先看 SCD、Qabf、MS_SSIM、Nabf，再看两源 MI、私有区投影与过冲。对齐增幅如仅优于错位而弱于正常，不能支持扩大该分支。不得按场景挑选最优干预。
4. 若两监督下差距集中于 fuse，先比较分支融合算子。若集中于 reduce，先比较独立非线性投影和尺度校准。若集中于输出头，先比较独立小型输出头与等参数共享头。仅当后续混合持续压低有效结构、等幅仍不恢复且对齐成分具有净质量价值时，才优先做延迟融合双分支重建。若主要压低颗粒且放大 Detail 增加过冲，保留抑制机制。若只有 D3 出现问题，先研究监督交互。
