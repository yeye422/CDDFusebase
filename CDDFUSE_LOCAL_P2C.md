# P2-C 局部结构保护与分源残差重组

## Windows CMD

```cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_cddfuse_local_p2c.cmd all --workers 4
```

启动器使用 lightglue_env、--device cuda 和 --metric-profile paper。preflight 仅核对依赖、历史协议、权重与 CUDA。smoke 只使用已知验证景 4666，不登记。all 冻结原版 E16，使用 P2 相同的 160 景，不读训练或测试图像。网络在 GPU 前向，CPU 线程负责归档和指标。输出至 test_result/cddfuse_local_p2c_v1/eval_协议哈希前12位，不覆盖完成结果。中断后保留 pending 目录，再次 all 从头计算新增组。登记阶段失败可在排查后使用 run_cddfuse_local_p2c.cmd register，无需重新推理。正式登记自动触发索引检查和渲染。项目环境独立复核命令为：

```cmd
.venv\Scripts\python.exe maintain_experiment_index.py --check --render
```

## 实验组与假设

从 P2 归档 46230ee9b4b6 复用以下五组逐景原值、结构检查。仅在正式首景重建五组并核对归档 RGB。原版 RGB 在 P1。每景只编码一次，新增 10 组，共 1600 张 RGB。每项在 15 组共同有限场景上计算，评分输入为保存后回读的 8 位 RGB 经 OpenCV 提取 Y。

| 标记 | 结果名 | 作用 |
|---|---|---|
| C0 | e16_unchanged | 原版 |
| C1 | b15_d64 | Base 1.5%、Detail 6.4% |
| C2 / C8 | b24_d96 | Base 2.4%、Detail 9.6%，同时作为等扰动量均匀对照 |
| 单支对照 | b24、d96 | 分别对照 C5、C4 |
| C3 | c3_protect | 只保护共享边及无效区，其他区域共同削弱 |
| C4 | c4_texture | 仅削弱 SAR Detail，在不稳定细纹理区加强 |
| C5 | c5_conflict | 仅削弱光学 Base，在结构冲突区加强 |
| C6 | c6_joint | 同时使用 C4、C5 |
| C7 | c7_shift1、c7_shift2 | 对 C6 的整套空间权重做两次独立循环平移 |
| C9 | c9_residual | 在 C6 基础上加入另一源的局部正交残差后重新匹配剂量 |
| C9 对照 | c9_shift1、c9_shift2、c9_uniform | 同一残差公式，分别平移权重或将权重置一 |

## 操作和校验

沿用 P1 输入证据。共享边为双强粗边且方向绝对余弦至少 0.85，冲突区至多 0.55。SAR 细纹理需满足光学弱梯度、较强局部归一化残差和低方向相干性。以上是源图代理量。将区域膨胀一格并以 σ=1.2 平滑。共享边一格邻域强制关闭修改，外沿平滑过渡，侵蚀有效区外关闭。C4/C5 对其余位置保留 0.35 的基础权重，并按对应证据增加最多 0.65。C7 对全套权重同步循环平移，保留形状和相对位置，故不再保证共享边保护。种子和场景号只用于可重复的随机偏移。

C9 在 SAR 独有区域向 Base 加入与光学 Base 逐像素通道向量正交的 SAR Base 分量。在光学独有区域向 Detail 加入与 SAR Detail 正交的光学 Detail 分量。残差范数不超过被削弱来源的局部范数，系数为 0.5。正交只代表通道方向不同，不保证语义互补。所有局部组均独立归一化每景两路修正量，使送入融合器的实际改变量全图 RMS 相对于原始光学 Base 和 SAR Detail 分别为 2.4% 和 9.6%，未启用的支路为零。相同特征扰动量不保证相同成图变化。exposure.csv 记录实测剂量、平移量及保存后亮度变化。局部峰值可高于均匀系数。

## 先看哪些结果

1. screen.json 和 screen.csv 分开检查 C6、C9。相对于 C0，NAB/F 至少下降 12%，Qabf 和 VIF 至少提高 0.001 和 0.0015，MI 均值不下降，FMI 与 SCD 差值 95% 区间下界分别不低于 −0.005、−0.01。要求每项全景有限、结构检查全通过。
2. C6 对 C2 和两组 C7、C9 对 C2、C6 和自身三个对照的 Qabf、VIF 差值区间下界均须大于零。查看 paired_comparison.csv 的候选减参照和 2000 次配对重采样区间。C9 对 C6 检验改变特征方向是否有额外价值。
3. guard_summary.csv、region_guards.csv 查看共享边投影损失超过 0.02、私有边方向一致性损失超过 0.01 的景数。缺测不算通过。regional_scene.csv 提供原版和新增组的局部原值。by_group.csv 按全体、编号区间、源图条件与交叉组给出变化及胜负。
4. 这是 P1/P2 同批场景的探索性筛选，采用两次平移对照，未校正多重比较。advance 仅支持扩大验证。若仅 NAB/F 改善而 Qabf、VIF 仍弱，先检查共享边与私有边的投影变化，再决定是否继续训练。
