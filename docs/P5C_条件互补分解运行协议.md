# P5-C 条件互补分解消融运行协议

配合[设计与文献核查](P5C_分解架构选型与文献核查.md)使用。首轮固定 E7，验证分支分配是否改变过冲与结构保持之间的关系。网络正常推理只执行一次前向。额外扰动只用于验证，不进训练目标或成图。

## CMD

~~~cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_cddfuse_p5c.cmd all
~~~

自动依次训练 C1、C2、C3，随后对 C0–C3 分别在开发和确认集作六组配对比较。启动器固定 lightglue_env、--device cuda、--metric-profile paper。只开一个进程，重复相同命令自动从最近完整 epoch 继续。已完成组跳过训练，未存档的半轮会重做。每轮存权重、优化器、调度器、AMP、随机数与采样状态并登记。完成的验证场景可单独复用。不要在运行途中改脚本、挪动数据或并行改写注册表。

可选分步执行。前两条只核对环境和单景流程。若先观察 C3 的 E4，随后执行 all 会自动补齐其他组和 C3 剩余轮次。

~~~cmd
run_cddfuse_p5c.cmd check
run_cddfuse_p5c.cmd smoke
run_cddfuse_p5c.cmd train --arms C3 --until 4
run_cddfuse_p5c.cmd all
~~~

也可把训练、开发和确认分开。固定同一版本和同一 E7 权重。若看完开发集后改设计，不要用原确认集调参。

~~~cmd
run_cddfuse_p5c.cmd train
run_cddfuse_p5c.cmd evaluate --cohort dev
run_cddfuse_p5c.cmd evaluate --cohort confirm
~~~

## 控制变量

| 组 | 编码器分解头 | 整网参数 |
|---|---|---:|
| C0 | 原 CDDFuse，复用 P4-D2 R5 E7 | 1,188,272 |
| C1 | 64→40、64→24 两个独立的 1×1 投影 | 930,256 |
| C2 | 固定通道切分，前 40 给 Base，后 24 给 Detail | 926,160 |
| C3 | 前 16 通道生成角度，对余下 24 对通道逐位置旋转，前 16 和旋转第一路给 Base | 926,688 |

C1–C3 替换原并行分解头。共用 40 通道 8 头结构编码器、三层 12+12 仿射耦合细节编码器的设计，两支各自展宽到 64。三组模型独立训练，公共部分初值逐元素相同。C3 角度输出层零初始化，起点与 C2 一致。几何性质只在分配处成立，无法保证语义独立。C1 比 C3 多 3568 个参数，比较时应报告差异。

训练按 R5 原配置从头初始化新模型。E1–4 整图重建和相关约束，E5–7 沿用 R5 监督和分解损失，保留原 16 轮计划的学习率设置。阶段切换时与 R5 一样将随机流重新设为 42，保留优化、调度和 AMP 状态。每轮 8000 对、256×256、批量 1、梯度累积 8，三组共 21 轮、168000 对次。E4 用历史单景 4666 记录两源重建 MAE、分支 RMS、分配能量和 C3 角度，不用于选型。C0 没有额外训练。新模型检查点需用 run_cddfuse_p5c.build(arm,device) 构建对应模型后严格加载，不能用原版编码器直接加载。

## 数据、结果与判读

原始数据清单和训练代码按 R5 历史指纹核验。排除历史手工、val16/64、P0、P1、P4-C、P5-A/B 和 CST 名单后，当前剩 271 景。种子 20261218 无放回抽取 128 景，前 64 开发、后 64 确认。未动用 test1000。随机场景间可能存在地理重叠。

- models/cddfuse_p5c_v1/训练哈希/组名 保存 epoch_007.pth 等权重及 history_e4.json、history_e7.json。检查 skipped_windows 和 E4 的 probe4666 指标。
- test_result/cddfuse_p5c_v1/清单哈希/split_plan.json 保存两批名单。结果子目录以评价哈希及 dev、confirm 区分。校验脚本、设备、输入和检查点以隔离结果。
- 各组 rgb、metrics.csv、diagnostics.csv 保存原始成图、14 项 paper 指标和分源诊断。评分统一从存档 RGB 回读 Y。paired_comparison.csv 使用四组逐项共同有限场景，差值为候选减对照，场景配对重采样 2000 次，另存 excluded_scene_ids.json。
- joint.csv 统计 SAR 私有边过冲下降且投影损失不超过 0.01 的逐景结果。branch.csv 记录分配阶段 Detail 能量占比，C3 另报角度绝对值、空间标准差及最大相对能量误差。C1 占比在投影后计算。C0 无对应分配层。trials.csv 记录每景至多 28 次受控 SAR 扰动。无有效 ROI 时对应项按缺失处理。扰动基于浮点图，不能当作物理散斑或实物标注。
- 先看 C3 对 C2，再看 C1 和 C0。建议相对 C0 的 Nabf 与私有过冲各下降至少 10%，SAR 私有投影、方向、Qabf、SSIM-O 平均损失分别不超过 0.01、0.002、0.003、0.005，同时检查点线响应与 MI-O/S、VIF、SCD、MS-SSIM。若仅胜 C0，无法把收益归于动态分配。若 C3 角度几乎为常量，应复查动态条件的必要性。单种子 E7 只做筛查。
- smoke 只在 4666 上用已训练 C0 和随机初始化的新架构核对接口，不更新权重、不注册。其指标没有比较价值。单元测试命令如下。

~~~cmd
"D:\anaconda\envs\lightglue_env\python.exe" -B -X utf8 -m unittest -v test_cddfuse_p5c
~~~
