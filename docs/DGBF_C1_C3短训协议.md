# DGBF C1、C3 短训与原版复用

## Windows CMD

~~~cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_cddfuse_dgbf.cmd all
~~~

启动器使用 lightglue_env，固定 --device cuda --metric-profile paper。一次只开一个进程。all 依次完成 C1、C3、权重审计与 dev64 评价。中断后重复同一命令，已完成的组和逐景缓存会复用，未完成的一轮从 E4 重新开始。运行期间不要修改代码。协议哈希改变会写入新目录。

需要分步时可使用以下命令。

~~~cmd
run_cddfuse_dgbf.cmd check
run_cddfuse_dgbf.cmd smoke
run_cddfuse_dgbf.cmd train
run_cddfuse_dgbf.cmd audit
run_cddfuse_dgbf.cmd evaluate
~~~

check 验证 C0 存档、输入、E4 恢复及优化器。smoke 在 1098 上用同一 E4 做初始化兼容性检查，只写 tmp，不计入 E5 结果。train 只跑两个新增组。audit 和 evaluate 要求两个 E5 均已完成。单元测试不执行参数更新。

~~~cmd
"D:\anaconda\envs\lightglue_env\python.exe" -B -X utf8 -m unittest -v test_cddfuse_dgbf
~~~

## 训练及复用边界

依据[审查修订稿](../reports/CDDFuse_DGBF设计审查与首轮修订.md)。C0 取 [P6-D1-B B0](../test_result/cddfuse_p6d1b_v1/baebe0488f03_e5_dev/B0/metrics.csv) 的 E5 权重哈希、RGB、逐景 14 项分数、分源诊断和原扰动记录，不重新训练或推理 E5 基线。协议、检查点、验证图或缓存不匹配时停止，不回退重训。

| 组 | 共同上下文 | 第一份 8 通道 | 第二份 8 通道 | 新增参数 |
|---|---|---|---|---:|
| C0 | 无 | 原始 Base 相加 | 无 | 0 |
| C1 | Base 和投影到 16 通道 | 本源 Base | 本源 Base | 7680 |
| C3 | 同 C1 | 本源 Base | 本源 Detail | 7680 |

两组新增层使用相同初值。两份投影独立，各自对光学、SAR 共享参数。仅新增评分器输入截断梯度；内容、原 Detail 和分解项正常反传。原 BaseFuse 前按来源 Softmax 加权乘 2，末层零初始化。阶段一不参与此次短训。两组均从原版 epoch_004.pth 的四个模块、Adam、调度状态出发，评分器独立 Adam 和裁剪。与 B0 同为 seed42、FP32、禁用 TF32、整图 256×256、同一 1024 对、累积 8、128 次更新。原始 S0 亮度与 10 倍梯度项，2 倍稳定分解项。每轮核对样本顺序和增强张量哈希。只有阶段二 E5 筛查，不覆盖完整训练和确认集。

## 输出

- models/cddfuse_dgbf_v1/协议哈希/ 包含训练方案、清单、C1 和 C3 的 epoch_005.pth、history_e5.json、逐窗口日志。除原版四份模块外，模型含独立 DGBF 权重。推理必须经过本次入口；普通原版推理脚本会漏掉选择器。
- test_result/cddfuse_dgbf_v1/评价哈希_e5_dev/ 包含 comparison.md、三组 RGB 和 metrics.csv、paired_comparison.csv、contrasts.csv、joint.csv、trials.csv。按各指标三组共同有限景汇总 RGB 回读 Y 的 paper 14 项。主对比 C3−C1，另看 C3−C0 和 C1−C0。登记结果后自动执行索引校验和渲染。
- mechanism.csv 的 optical_mean、spatial_std、deviation、saturated 分别表示光学权重均值、平均通道空间标准差、相对 0.5 的平均绝对偏差和权重低于 0.05 或高于 0.95 的比例。base_difference、merged_mae 是特征域绝对差。off_mae、mean_mae、swap_mae、shift_mae 为关闭选择、每景每通道使用空间平均权重、只交换引导 Detail、只对引导 Detail 水平循环移动 8 像素后的输出 Y 平均绝对变化，单位为灰度级。C1 不读取引导 Detail，后两项应为零。变化量只反映依赖性，不能说明质量一定改善。
- locked_trials.csv 使用扰动前权重、扰动后双源内容，按组、景、类别、种子、幅度、正负号与 trials.csv 对齐，比较同向投影、总增益和区域外响应。诊断不改变实际评分图。未做跨模型等衰减校准，不能只凭本轮宣称等强度选择性优势。
