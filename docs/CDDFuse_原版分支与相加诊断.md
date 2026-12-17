# 原版 CDDFuse 的 Base、Detail 与直接相加诊断

## 研究范围与复现

固定 C0+S0 的 E5 检查点 `models/cddfuse_p6d1b_v1/06d76081783f/B0/epoch_005.pth`，沿用六组短训的 dev64。选择这一组是为了先确认原始架构的问题，排除 D3 和新增评分器。不能把结论外推到完整训练或其他传感器。P5-A 的历史路径实验使用 E7 和另一份协议，本轮复用其分支归因方法，不直接合并数值。

Windows CMD 下依次执行。两个前置检查可以独立运行。CMD 包装器已指定 lightglue_env、`--device cuda --metric-profile paper`。

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
call run_cddfuse_branch_audit.cmd check
call run_cddfuse_branch_audit.cmd smoke
call run_cddfuse_branch_audit.cmd evaluate && .venv\Scripts\python.exe maintain_experiment_index.py --check --render
```

check 检查协议、输入、权重、现有 RGB 和历史记录，不推理。smoke 只跑第一景，写入 tmp，不注册。evaluate 冻结所有参数。逐景重放原版，验证 PNG 哈希和 SAR 探针响应，复用原有评分。8 个干预分别保存 RGB，再从 8 位 RGB 经 OpenCV YCrCb 读出 Y，计算完整 14 项 paper 指标。最终结果自动注册。若注册或索引校验失败，先查看报错，无需删除结果。

正式输出在 `test_result/cddfuse_branch_audit_v1/<协议哈希前12位>_dev64`。看控制台打印的路径。未完成时缓存于同级隐藏 pending 目录，重跑同一命令会校验后复用完整场景。已发布的同协议结果会复核文件哈希。不要并发执行同一协议。不存在训练入口。

## 一、分支表达了什么

分析相加前的两源特征 O、S，每个分支独立统计。按输入图像生成有效区、平坦区、共有边缘候选、光学私有和 SAR 私有候选。每区至少 32 像素。候选区不能当作语义真值。两分支使用同一掩膜。

- `features_scene.csv` 包含原始特征 raw、5×5 均值低通 low 和原始减低通 high。low 在区内逐通道去均值，避免常量偏置支配。低、高频不是正交分解。看同分支两源 RMS 和不同区域的相对差异，避免直接用不同分支的幅值判定重要性。
- cosine 是区域内整体余弦。position_gap 为逐通道去均值后，同位置余弦减 SAR 水平错移 8 像素的余弦。两者共同去掉卷绕和无效供体，少于 32 个位置或向量退化时留空。正值说明存在正向位置对应，反极性边缘也可能对应同一结构。
- diff_fraction = ||O−S||² / [2(||O||²+||S||²)]，表示有序双源向量投影到差分子空间的能量比例。直接相加只能显式保留和分量。该比例不是丢失的语义信息百分比。
- opposing_pixels 是逐像素跨通道内积为负的比例。destructive 是逐像素 max(0,−2〈O,S〉) 之和除以两源总能量。它只计局部负交叉项，避免其他像素的正项掩盖抵消。差异很大也可能没有负向抵消。

## 二、分支实际传递了什么

使用历史 P5-A 点、线、带限颗粒和 SAR 私有区带通探针。前 3 类在相同低结构位置匹配输入 L2，私有区使用不同支撑和幅值，须单独解释。逐次把相同扰动加到光学或 SAR，不允许裁剪。剂量 1.0、0.5，正负极性，线分横竖，颗粒用三个种子。每景最多 28 组配对扰动。所有探针在量化前分析。

对每一源保持光学残差输入固定，记录原输出 Y、只更新 Base 的 B、只更新 Detail 的 D、两者都更新的 J。对两种更新顺序取平均。

```text
Base   = [(B−Y) + (J−D)] / 2
Detail = [(D−Y) + (J−B)] / 2
交互   = J−B−D+Y
```

Base + Detail 必须还原 J−Y。交互已均分，不能再额外相加。光学另计算更新残差输入后的额外响应。该项依赖更新次序。

- `routes_scene.csv` 与 `routes_summary.csv` 中 base、detail、total 默认指 SAR。opt_base、opt_detail、opt_encoded 是光学编码路径，opt_skip_given_encoded 是给定新编码后的光学直连贡献，opt_total 是完整响应。
- proj 是沿扰动方向的有符号投影，gain 是全图响应范数与输入扰动范数之比，outside 是区域外响应范数除以同一分母。只有投影可以直接相加。点线看 proj，颗粒看 gain，同时检查外溢和两种剂量。探针响应不代表自然图像中目标的真实召回率。
- base_source_retained 和 detail_source_retained 检查来源可分性。令 u、v 分别为相同扰动放在两源时该分支的编码变化。相加前两次实验的差向量是 [u,−v]，归一化相加后为 (u−v)/√2。报告平方距离保留率 ||u−v||² / [2(||u||²+||v||²)]。0 表示这两种扰动在和中完全相同，1 表示距离完整保留。该值只针对分支相加节点，不包含光学直连、其他分支及先验可推断的来源。
- `probes.csv` 保存逐次结果。先在同景、同探针、同剂量内平均，再按景等权统计。两份 summary 文件给出有效景数与 2000 次按景重采样的 95% 区间。不同分支的区间重叠与否不能替代逐景配对比较。

## 三、被舍弃的差分是否有用

基线 normal。分别在 BaseFuse 或 DetailFuse 之前替换一条路径的输入，另一条和光学直连固定。

|干预|送入原融合层的特征|
|---|---|
|base_opt / detail_opt|O+S+0.05(O−S)|
|base_sar / detail_sar|O+S−0.05(O−S)|
|以上四种加 _shift 后缀|仅把括号内差分水平循环平移 8 像素，保持注入范数|

±0.05 是小幅固定方向探针，不能按场景事后挑选较优方向。等价于 1.05 / 0.95 的源权重。错位控制保留全图差分能量，可能引入边界效应。两分支注入系数一致但绝对能量不同。

读 `comparison.md`、`paired_comparison.csv`、`changes.csv`。先看 8 个干预减 normal，再看 4 个原位减对应错位对照。所有组逐指标使用共同有限场景。优先看 SCD、Qabf、MS_SSIM、Nabf、两源 MI 以及私有区域投影与过冲。MAE 单位为灰度级。配对区间为开发集探索性结果，未校正多重比较。

## 四、如何决定下一步

1. 若 Base 高频响应和 SAR 点线投影强，同时也承担颗粒传递，优先研究 Base 内部结构区分，避免预设点线只由 Detail 恢复。
2. 若 Detail 有明显位置对应却几乎不影响成图，先检查 DetailFuse 和解码读出，再判断是否需要调整编码器。
3. 若某一分支的来源保留率低，且其真实差分在特定源区同时优于 normal 与错位对照，值得验证该分支延迟混合。若只优于错位，说明错位干扰有害，尚不能证明保留差分有净收益。
4. 如果抵消明显但差分回注只增加过冲或两源 MI 此消彼长，暂缓以直接相加损失有效结构为创新主张。固定方向无效也不能排除更合适的非线性读出。
