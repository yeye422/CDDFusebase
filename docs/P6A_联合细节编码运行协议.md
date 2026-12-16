# P6-A 联合细节编码原型与短程筛查

参见 [P6 设计与查重](P6_跨模态联合分解与融合架构研究.md)。此轮验证两源在细节生成阶段的联系能否产生可测的收益。J2 和 J3 参数完全相同，各 1,137,777 个。仅 J3 在每一步配对码收缩时使用另一源的候选幅值。

## Windows CMD

~~~cmd
cd /d "D:\#imageInfusion\CDDFuse"
run_cddfuse_p6a.cmd all
~~~

启动器固定 lightglue_env、--device cuda、--metric-profile paper。check 只核对配置、清单和设备。smoke 对已知场景 4666 用随机初始化模型检查流程，不使用异景、不注册。train 只跑短程训练，evaluate 从两个已有的 E3 权重评价。只开一个进程。中断后执行原命令，按已完成 epoch 和完整场景缓存续跑。已完成结果校验后重新登记。脚本、环境或协议变化会生成新的哈希目录。

~~~cmd
run_cddfuse_p6a.cmd check
run_cddfuse_p6a.cmd smoke
"D:\anaconda\envs\lightglue_env\python.exe" -B -X utf8 -m unittest -v test_cddfuse_p6a
~~~

## 训练及验证边界

- 固定抽取 QXS 训练集 1024 对，整图 256×256、FP16 AMP、累积 8、优化种子 42。潜码推断、字典归一化和收缩用 FP32。预锁定名单采用种子 20261219，排除 P5-C 两批与此前排除名单，143 景中取互斥 dev64、confirm64。只读 dev 前 16 景做机制筛查，正式确认名单不参与本轮。历史全量评价与地理重叠仍限制独立性。
- 共享 E1–2 从头训练单源重建。两组各自从完全相同的 E2 权重、优化器、调度器和 AMP 状态开始，以相同样本顺序训练 E3。合计 4096 对次。R5 成图损失和分解权重不变。相关项取两源各自独立编码的特征，成图时 J3 取联合编码。阶段一不读取另一源重建，相关性损失仍然比较两源。短程不与历史 train8000 E7 并表，不自动开启长训。
- 旧 Detail 提取器和 DetailFuse 均移除。每源 32 通道配对码和 32 通道私有码竞争解释本源。配对码共享位置证据，保留自身符号和幅值。第一步通过联合范数相互作用，第二步经本源解释残差改变私有码。无效 SAR 位置不参与配对，原 Base 及光学跳连保持。J3 的推理入口为 run_cddfuse_p6a.predict，只有一次成图，额外对照只在离线验证时执行。

## 读表与退出条件

模型和历史位于 models/cddfuse_p6a_v1/协议哈希。验证结果位于 test_result/cddfuse_p6a_v1/评价哈希_dev16。

1. 查看 shared、J2、J3 的 history_e*.json，检查优化步数、跳过窗口、耗时和显存。probe4666 是单景工程记录。mechanism_mean.csv 汇总开发集能量、非零密度、有效秩和阈值。rank 为非中心化二阶矩的参与率。both 等非零交集会受联合收缩算子直接影响，不能单独作为有效证据。strong_iou 比较超出各自共同码 RMS 的位置。change_dn 是干预相对自身正常前向的浮点成图 RMS 灰度级，private_change 是私有码变化。优先排查死码、阈值接近零、秩长期接近 1 及读出忽略 Detail。
2. paired_comparison.csv 中差值统一为 J3 减对照。先看独立训练的 J2，再看同权重 J3 的 independent（取消配对）、density（每步按有效区非零数量匹配独立阈值，遇并列可能有偏差）、permute（对方通道循环错开 16 个）、shift1/2/4（对方横移，空缺补零）、foreign（下一景，末景回绕）、one_step（截断为一步）。错配只替换联合范数中的对方候选，读取完整前向缓存，不交换当前源或输出。one_step 不能代替独立训练的 J4。
3. 各模式 metrics.csv 保留paper 14 项原值，diagnostics.csv 保留分源与过冲。所有成图按存档 RGB 回读 Y 评分，各项取共同有限景，检查 excluded_scene_ids.json。trials.csv 和 probe_summary.csv 是 J2、J3 两个完整模型的浮点 SAR 输入扰动对照，按景平均后配对重采样，缺失区域不换景。合成颗粒灵敏度不等同于物理去斑能力。
4. 若 J3 相对 J2 仅靠降低私有投影、点线响应取得过冲下降，或与 independent、density、错配读出无实质差别，暂缓长训。若联合编码改变私有码、对真实对应位置敏感且保护私有结构，同时改善过冲或投影，才建议继续做 J0/J1/J2/J3 的正式匹配训练。16 景和单轮融合只作初筛，不足以宣称跨算法优势。
