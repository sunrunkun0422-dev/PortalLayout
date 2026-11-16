> 修改记录：2026-11-10 12:50 CST — 切换 A 至全量训练划分并复用已提取缓存；保留先前记录。
> 修改记录：2026-11-10 12:35 CST — 记录四前端选型比较、原始标签 A 训练及冻结测试流水线；保留先前记录。
> 修改记录：2026-11-09 15:16 CST — 按用户要求切换 20000 张训练并记录批量吞吐预检；保留先前记录。
> 修改记录：2026-11-09 14:54 CST — 新增阈值诊断并启动 10000 张对照训练；保留先前记录。
> 修改记录：2026-11-09 14:48 CST — 记录 DQ 第 9 轮最佳权重及选型集一维诊断；保留先前记录。
> 修改记录：2026-11-09 00:17 CST — 切换至 3000 张抽样训练，10 至 20 轮与 3 轮早停；保留先前记录。
> 修改记录：2026-11-09 00:04 CST — 按用户要求停止隔离布局骨干，DQ 继续训练；保留先前记录。
> 修改记录：2026-11-08 23:42 CST — 记录 DQ 原始 ZInD 门标签适配、预检与后台训练；保留先前记录。
> 修改记录：2026-11-08 23:22 CST — 切换为不区分门开闭的 ZInD 原始类别口径，记录旧双图权重及 DQ 权重核查；保留历史记录。
> 修改记录：2026-11-08 22:51 CST — 记录用户已查看全部 33 对及部分对应；保留先前记录。
> 修改记录：2026-11-08 22:47 CST — 记录用户反馈、跨图草稿和简单套房筛选拟议口径；保留先前记录。
> 修改记录：2026-11-08 22:23 CST — 补充选型标签、图像对及有限范围历史记录检查；保留先前记录。
> 修改记录：2026-11-08 22:14 CST — 记录隔离布局骨干后台训练、续训验证及选型数据准备；保留先前记录。
> 修改记录：2026-11-08 21:56 CST — 记录审核人对已统计门的批量开门口径及开发诊断；保留先前记录。
> 修改记录：2026-11-08 21:25 CST — 将打开的门设为主目标，增加状态审核、未知掩码及闭门处理；保留先前记录。
> 修改记录：2026-11-08 21:15 CST — 补充门的开闭状态与几何分支限制；保留先前记录。
> 修改记录：2026-11-08 17:07 CST — 新建开口召回对比的实现、盲审和实验运行说明。

# 全景开口建模与召回对比

**当前口径（覆盖下文较早的开闭状态说明）：**按 ZInD 原始 `door` 和 `opening` 标注评测，不区分门的开闭。用户希望 B 使用以前完整双图训练的权重；候选为 `checkpoints/End_To_End/zind_observable_v1/best1_balanced_seed123_20260910/best.pt`，需最终确认身份。该权重包含 Bi-Layout 和使用预测深度的 OpeningSignalHead，因此 B 应称“历史双图联合训练前端”，不能声称是不输入深度的受控消融。该权重初始化时的 opening head 记录为 door + opening 监督。D 官方源码可用，但未发现公开门检测权重；已新增 `--raw-zind` 模式，使用原始 ZInD 全部 door 标签并启动 DQ 训练。以下涉及开闭状态的内容仅供追溯，不能当作当前实验协议。

**状态：D 的 3,000 张抽样训练已在第 12 轮早停，最佳权重为第 9 轮；10,000 张任务按用户要求停止，20,000 张训练已启动。隔离布局骨干已停止，四组正式性能评测尚未开展。** 这里的开发集、合成测试、资源审计和一次历史权重接口检查均不构成模型性能结果。所有自动投影实例、空标注和图像对初始均未审核。

**2026-11-08 门状态口径：**单图 door 主指标只统计逐视角标为 `open`、确认且可见的门。`visibility` 表示标注位置是否可辨认，**不表示门处于打开状态**。审核人随后说明“我统计的都是打开的门，正常的图片也是打开的门，先不管这个问题了”：在此前 24 张已审核图的 47 个逐图 door 实例中，按这项**批量陈述**把 45 个原状态 unknown 的已确认可见门记为 open，另 2 个此前明确关闭的门保留 closed；未审核或未确认实例不推断状态。此记录并非逐实例补充核验，也不是 47 扇不同实体门。关闭门保留结构标注，但在打开门评测中不是正例；清单完整且区域可评价时，闭门上的候选计作误检。`unknown` 或 `partial` 的区域忽略，不当作正例或误检。全门检测可通过 `evaluate --door-policy all` 单独报告为诊断，不能与打开门主指标混用。

门状态不是 ZInD 原生标签。[当前批量口径的标签及来源](door_state_batch_statement_20261108/summary.json)保留了原先 24 张的审核、两个闭门和 8 张未审核图。`open` 表示可辨认门已开启形成的门洞；`closed` 表示闭合；`partial` 表示部分开启但是否满足口径无法确认。A/B 对打开的门与确认的 opening 训练合并目标；DQ 对打开的门训练门目标，已知闭门可作为非目标监督，未知/partial 门区域忽略。fit 或 selection 任一缺少打开门标签时，训练入口会拒绝运行。opening 是另一类人工空间分界，其与其他房间的真实连通关系仍需单独核验。

ZInD 官方说明：因为不记录门的开闭，数据集的完整和可见几何不会穿过 door 类；它们会穿过部分 opening。因而，照片中门已打开也不能假设当前双深度差必定出现门后空间信号。实际几何分支含义应以对应标签、checkpoint 和数据实现为准；对打开的门需要单独验证该先验是否提供有效信号。

SALVe 原始候选不提供开闭类别：在打开门主指标下，其落在可评价闭门上的候选照常计入误检，不能把它们自动判成打开。C/D 与 A/B 的结构、训练来源和状态识别能力不同，这项比较只能解释为所选前端在统一口径下的表现。闭门仍可供结构对应和位姿辅助分析，但前提是两侧能可靠辨认同一位置并满足几何约束；不能因为检测到闭门就断言存在可靠跨房间位姿或通行关系。

## 已完成及边界

| 项目 | 当前状态 |
| --- | --- |
| 单图与图像对 | [development_v3/summary.json](development_v3/summary.json) 固定了 32 张图、8 个房屋和 48 个同楼层候选图像对。49 个 door、38 个 opening、31 个 window 是未审核的原始投影数量。 |
| 标签及盲审 | [批量口径标签](door_state_batch_statement_20261108/summary.json)保留了已有审核和审核人补充说明；未审核图仍保持 unknown。无标注并不自动等于无目标。 |
| C 前端 | 开发集 32/32 个 SALVe 原始 JSON 成功读取并转换。根据用户批量口径，在其中 24 张已审核图做了单组开发诊断；这不是四组比较或独立测试。C 没有原生开口置信度，开口分数为 null。 |
| 布局骨干 | 已按用户要求于 2026-11-09 00:04 停止；首轮未完成，没有可恢复检查点。[停止记录](layout_user_stop_20261109.json) |
| A / B | 有独立的显式几何头和视觉头、共享初始化、打开门加 opening 监督掩码、训练/推理及相同预算下的验证阈值选择接口；尚无本实验训练权重。 |
| D | 固定官方网络结构源码并实现按房屋训练、空目标、环形匹配与推理导出。训练损失及数据适配有改动，应称 **adapted DQ**；只支持 door。原始 ZInD 标签抽样训练已完成，最佳权重为第 9 轮。 |
| 通用评测 | 支持环形一对一实例匹配、unknown/缺失状态、按 GT 分层、候选并集、配对 bootstrap 和多对应跨图评价。位姿评测器只接受已选定、通过预测几何检查且坐标系及尺度口径一致的位姿。 |
| 跨图匹配 | 四种外部候选共用特征、辅助概率和一个匹配器的训练/推理接口；候选和决策推理不接收 GT。共同辅助概率不作为 C 的原生分数或候选过滤条件。尚无本实验训练匹配器。 |
| 项目验证 | 2026-11-08 全量 `pytest -q`：611 passed，2 条既有依赖/弃用警告；其后补充审核历史及语义哈希校验，并复跑 40 项开口专项；本轮新增后复跑 45 项相关测试，均通过。另用少量真实训练/选型图验证布局训练的中断恢复，未以预检结果报告模型性能。 |

可追踪的开发证据：

- [历史测试访问审计](historical_access_report.json)：已检查的历史测试清单涉及官方测试集 158 个房屋中的 127 个；保守排除后有 31 个候选房屋。此数字只反映已检查的历史访问，**不证明**剩余房屋未被其他流程访问或模型训练过。
- [额外历史记录搜索](additional_history_search_20261108.json)：在 `portallayout_design10_20261105` 目录中按 house_id 字段及路径格式搜索 31 个候选房屋，未发现匹配；仅覆盖列出的文本类型和大小，不能证明房屋没有暴露。
- [准备状态快照](readiness_snapshot_20261108.json)：当前 32 张 fit 开发图中 24 张已审核；32 张选型开发图及 33 个 fit 图像对模板尚未审核，无法把 unknown 自动转成监督或已知负对。
- [投影交叉检查](projection_audit_report.json)：118 个原始实例与本地 ZInD 官方投影函数在数值精度内一致；未检查标注真实性、可见性和漏标。
- [布局特征接口检查](frontend_smoke_report.json)：历史布局权重对 1 张开发图的输出有限；该权重训练暴露未知，此结果只验证接口。
- [DQ 合成预检](dq_preflight_report.json)：固定上游网络在单张合成张量上完成前向、反向；未读取真实图像或更新参数。峰值显存不含优化器状态，不能推断正式训练显存或时长。
- [开发标签覆盖检查](development_label_coverage_report.json)：32 张抽样图中有 12 个跨接缝原始目标和 6 个角宽小于 5.625° 的原始目标，但没有原始 door/opening 均为空的图；R01 的 70 个开发房屋全部 2,895 条原始全景记录，以及按固定哈希选取的另外 100 个 fit 房屋 4,058 条记录，也没有原始两类均为空的图。上述都只是标注代理，不等于确认可见或确认有目标。需要人工核查不可见情形，或在其他开发房屋中补充可确认的无目标候选，并记录补充规则。
- [SALVe 单组开发诊断](../../outputs/opening_recall_comparison_20261108/salve_open_development_diagnostic.json)：24 张训练房屋开发图、IoU 0.5、逐图打开门实例命中 41/45；开门状态来自审核人批量陈述，训练暴露未知，且只有 1 张确认清单完整。该数字不能当作四组实验结果、独立测试或总体估计。
- [隔离骨干预检](layout_resume_investigation_v2.json)：小样本连续训练和中断恢复的参数、优化器、随机状态及验证记录一致；此前[不一致的检查记录](layout_resume_investigation_v1.json)予以保留。GPU 插值的确定性替代实现与原算子的数值检查见 [interpolation equivalence](layout_interpolation_equivalence.json)，属于数值实现适配。
- [选型集开发样本](../../outputs/opening_recall_comparison_20261108/selection_development_seed123/summary.json)：32 张、8 房屋、25 个图像对；SALVe 32/32 文件解析成功，仅为转换检查，图像与图像对仍未审核。

`development` 和 `development_v2` 是保留的早期开发草稿；使用 `development_v3`。生成的 JSONL、审核网页、图像副本、权重和缓存受仓库忽略规则保护，保留在本机但不会因提交源码自动进入版本库；共享或迁移时需要单独保管并核对 `summary.json` 中的哈希。不要将原始数据和模型权重直接加入 Git。

DQ 网络结构文件位于 `outputs/opening_recall_comparison_20261108/dq_source/HorizonNet.py`，固定上游版本 `1f6569db9cb19991e066f3049eba54ebabcc8253`，文件 SHA-256 为 `b3d01cf9310cc86f2fad020f520a0b41705d0c335f693a0772835d9dae28ef78`；该文件只是源码，不是预训练门检测权重。

## 四前端对比与 A 训练（2026-11-10）

**当前 A 任务：**按用户要求切换到 ZInD 全部可用 fit 训练图，54,033 张；1 张因原始标注问题排除，独立选型集仍为 500 张，测试房屋不参与训练。[全量训练契约](opening_A_full_pipeline_contract_20261110.json)保留最多 20 轮、至少 10 轮与三轮早停。特征按需读取以控制内存；前一个 20,000 图任务已停止，其 9,264 条完成的特征缓存通过硬链接复用并在继续运行前校验。历史骨干预训练暴露依旧未知。

查看全量任务：`systemctl --user status portallayout-opening-A-full-20261110.service`；阶段和缓存进度分别位于 `outputs/opening_recall_comparison_20261108/opening_A_full_training_20261110/pipeline_status.json` 和 `cache/status.json`。


[选型结果及工作点](../../outputs/opening_recall_comparison_20261108/comparison_selection_20261110/summary.json)使用 500 张选型图中四组及 3,000 张 DQ 均可用的 461 张；SALVe 14 张、20,000 张 DQ 13 张、3,000 张 DQ 12 张在最低扫描阈值有转换失败，失败不当作空输出。ZInD 原始标签未经逐图审核；一维 IoU 0.5、联合实例一对一分配，按相同 2.499 候选/图预算选择工作点。

| 前端 | 工作阈值 | door 命中 / 原始 GT | opening 命中 / 原始 GT | 候选/图 |
| --- | ---: | ---: | ---: | ---: |
| 旧 A（历史 opening 头） | 0.20 | 45 / 800 | 217 / 409 | 2.367 |
| B（历史双图联合） | 0.85 | 653 / 800 | 248 / 409 | 2.453 |
| C（SALVe 固定输出） | 无分数 | 695 / 800 | 241 / 409 | 2.499 |
| D（DQ，20000 图） | 0.05 | 641 / 800 | 未评估 | 2.169 |
| D（DQ，3000 图诊断） | 0.15 | 520 / 800 | 未评估 | 2.475 |

不同模型训练与预训练来源不同，此表不是严格几何消融，不是独立测试，也不是论文二维门框指标。所有阈值是在相同选型集探索，最终测试前冻结。

[后台 A 流水线契约](opening_A_pipeline_contract_20261110.json)使用原始 door + opening 投影、20,000 张训练图和 500 张选型图，冻结历史布局骨干并从 `zind_matching_v1` 开口头初始化；原始标签的空白区域按负监督处理，未伪称人工复核。AdamW，学习率 0.001，batch 64，至少 10 轮、最多 20 轮，选型损失连续 3 轮未改善则早停。历史骨干训练暴露未知。真实图像的小样本前向和中断续训预检通过，针对训练、环形匹配和测试报告的 48 项专项测试通过。

流水线先提取不含 GT 的冻结骨干特征，之后自动训练 A、在选型集按 C 的候选预算选工作点，随后按固定种子冻结 500 张候选测试图并执行一次评测。训练和测试将保留逐图状态、检查点、参数及来源；测试房屋暴露未知时只报告原始标签口径，不能声称完全独立。阶段见 `outputs/opening_recall_comparison_20261108/opening_A_raw_training_20261110/pipeline_status.json`，特征缓存进度见同目录 `cache/status.json`。

```bash
systemctl --user status portallayout-opening-A-pipeline-20261110.service
journalctl --user -u portallayout-opening-A-pipeline-20261110.service -f
```

## DQ 原始标签训练

D 使用 ZInD `layout_raw.doors`，不区分门的状态；原始标签未经人工复核，在源字段和几何有效的图中将未标注位置作为负监督。源标注问题或不可转换的图按原因记录并跳过。训练使用 fit 房屋，选型使用 selection 房屋，未使用校准或候选测试房屋；候选测试房屋历史暴露状态未知。该实现是适配空目标和环形接缝的 adapted DQ，不能当作官方预训练权重。

先前 [50 轮全量配置](dq_raw_training_launch_20261108.json)已按用户要求停止，首轮尚未完成。现行 [抽样配置及哈希](dq_subset_training_launch_20261109.json)固定训练 3,000 张、独立选型 500 张、至少 10 轮至多 20 轮；选型损失较历史最优连续 3 轮未下降且已达到 10 轮则早停，batch 1、学习率 0.00035、种子 123，使用本机缓存的 ImageNet ResNet-50 初始化。真实图像预检使用训练及选型各 2 张（各有有门和无门图），完成前向、反向、检查点与推理；该预检不是性能评测。专项测试 43 项通过，包括原始标签及中断续训。后台服务每完成一轮保存模型、优化器和随机状态；第一轮之前中断需重新开始，并保留中断目录。

```bash
systemctl --user status portallayout-dq-subset-20261109.service
journalctl --user -u portallayout-dq-subset-20261109.service -f
```

训练批次开始后查看 `outputs/opening_recall_comparison_20261108/dq_subset_train_seed123_3000_20261109/status.json`。

### 数据量对照与阈值诊断

第 9 轮权重在同一选型集上作探索性分数阈值扫描：0.5 为 403/861 命中、593 个候选；0.3 为 530/861 命中、968 个候选，均为环形一维 IoU 0.5、一对一匹配的原始标签代理。阈值低于 0.3 时有 1 至 12 张坐标转换失败，失败与其 GT 数单列；不能据此把失效样本当作无候选。[完整阈值记录](../../outputs/opening_recall_comparison_20261108/dq_validation_diagnostic_20261109/threshold_investigation.json)仅作开发诊断，未冻结测试工作点。

[10,000 张对照训练](dq_10000_training_launch_20261109.json)已按用户要求在第一轮中途停止，尚无检查点。现启动 [20,000 张训练](dq_20000_training_launch_20261109.json)，包含原训练 10,000 张且选型集完全一致；采用相同 ImageNet 初始化重新训练。最大 20 轮、至少 10 轮，选型损失连续三轮不改善则早停，FP32、学习率 0.00035、batch 9；实测 batch 11 显存不足。未使用测试图。查看状态使用 `systemctl --user status portallayout-dq-20000-20261109.service`，训练批次开始后状态位于 `outputs/opening_recall_comparison_20261108/dq_subset_train_seed123_20000_20261109/status.json`。

### DQ 选型集的一维开发诊断

第 9 轮最佳权重在 500 张选型图上，固定分数阈值 0.5、环形一维 IoU 0.5、一对一匹配原始 ZInD door 投影：403/861 命中（46.81%），未匹配预测 190，500/500 张成功处理，其中 150 张无候选。这些标签未经人工核验，0.5 分数阈值未校准，选型数据也用于选取最佳训练轮次；数值只能作为开发诊断。[逐图和分母](../../outputs/opening_recall_comparison_20261108/dq_validation_diagnostic_20261109/summary_1d_iou050.json)。论文采用二维全景投影门框指标，不能把该一维诊断直接与论文数值比较。

## 简单套房筛选与本次反馈

开发实验可以优先选择结构清晰、开口边界可辨认、跨图对应可核验的套房。筛选以房屋或套房为单位，分割时同一房屋不得跨训练、选型和测试；所有方法应用相同规则，并在查看模型输出前记录纳入及排除原因。遮挡严重或无法判定的部分保留 unknown。结果仅能说明入选的简单套房，不能外推到全部复杂场景；[筛选口径及用户反馈](review_notes_and_simple_suite_protocol_20261108.json)目前是拟议规则，还没有据此冻结正式清单。

用户按选型页序号反馈第 14 张存在漏标，第 17 张 door2 有错误，其他大体无问题；漏标的具体位置及错误类型尚待确认，因此未擅自添加边界或删除实例。用户说明已查看全部 33 对，并标出了其中一部分对应；[逐对观察记录](door_state_batch_statement_20261108/pair_review_development/user_seen_pair_summary_20261108.json)保留了这项整体查看说明及网页填写内容。6 对选择 positive，网页未勾选已审核或确认对应集合完整；第 21 对备注原标注不对，第 25 对尚无具体对应。未标出的对应保持 unknown，暂不导入为满足完整性要求的训练或评测标签。

## 已有审核与可选复核

当前按审核人的批量开门说明推进，不要求立即逐门补审。如果之后需要修改状态或边界，可打开[基于当前口径的可选复核页](door_state_batch_statement_20261108/optional_review/index.html)，填写审核人。旧版 `door_state_review_20261108` 生成于批量说明之前，不应拿其默认 unknown 状态覆盖当前标签。核对门的类别、水平端点、开闭状态、可见性和遮挡，无法判断保留 `unknown`。绿色、橙色、青色线分别是 door、opening、window 的原始投影端点，不是模型预测；修改数字或添加实例不会实时改变底图上的线。只有确认全图目标清单完整时才勾选“已确认该图目标清单完整”；门状态仍有 unknown 时，不能把该区域当作确定的负例。

勾选“本图已人工核对”后可下载 JSONL，未勾选图片不会被当成已审核。页面会尝试在当前浏览器保存进度，下载的 JSONL 才是应保管的审核记录；若多次导入，请使用新输出路径。校正水平边界或新增 door 后，DQ 数据适配还需可靠的四个竖向端点；没有竖向信息时不应伪造。

在仓库根目录，以实际下载路径替换下例：

```bash
BENCH_PY=/home/feixia/anaconda3/envs/bi_layout/bin/python
BENCH_DIR=experiments/opening_recall_comparison_20261108
ZIND_ROOT=/home/feixia/pythonProject/AAAsrk/zind/data

"$BENCH_PY" -m portallayout openings benchmark import-reviews \
  --labels "$BENCH_DIR/door_state_batch_statement_20261108/labels.batch_statement.jsonl" \
  --reviews /实际下载路径/opening_reviews.jsonl \
  --output "$BENCH_DIR/door_state_batch_statement_20261108/labels.reviewed.v1.jsonl"
```

导入器会保留没有审核记录的图片为 unreviewed，不自动补全 unknown。完成足够多的单图复核后，基于本次单图审核版本生成图像对模板与盲审页：

```bash
"$BENCH_PY" -m portallayout openings benchmark pair-review-template \
  --pairs "$BENCH_DIR/development_v3/pairs.inputs.jsonl" \
  --labels "$BENCH_DIR/door_state_batch_statement_20261108/labels.batch_statement.jsonl" \
  --output "$BENCH_DIR/development_v3/pair_labels.template.v1.jsonl"

"$BENCH_PY" -m portallayout openings benchmark pair-review-package \
  --pairs "$BENCH_DIR/development_v3/pairs.inputs.jsonl" \
  --labels "$BENCH_DIR/door_state_batch_statement_20261108/labels.batch_statement.jsonl" \
  --raw-root "$ZIND_ROOT" \
  --output "$BENCH_DIR/development_v3/pair_review_v1"

"$BENCH_PY" -m portallayout openings benchmark import-pair-reviews \
  --template "$BENCH_DIR/development_v3/pair_labels.template.v1.jsonl" \
  --labels "$BENCH_DIR/door_state_batch_statement_20261108/labels.batch_statement.jsonl" \
  --reviews /实际下载路径/pair_reviews.jsonl \
  --output "$BENCH_DIR/development_v3/pair_labels.reviewed.v1.jsonl"
```

图像对可以有多条真实对应，未确认对应时保留 unknown。确认负对要求两侧目标清单完整且无待判定目标；匹配的另一侧没有候选时，该候选训练标签保持 unknown，不能自动归入 No Match。上述 32 张只用于开发检查；正式分母必须来自另行冻结、可判定的房屋及图像清单。

## 数据来源与隔离

本机已生成 `protocol_conservative.json`：官方 train 用于 fit，官方 val 按房屋拆成 selection/calibration，已知历史测试访问房屋从候选测试中排除。`test_freshness_status` 仍为 `unknown`。需要继续核对其他历史查看记录、所有预训练链及 checkpoint 房屋清单；SALVe 的训练房屋暴露单独标记未知，不能宣称其端到端未见测试房屋。

协议及开发集可按新输出路径重建。`development_v3` 是增加门状态前的冻结产物；新版导出包含 `door_state`，图像对模板也增加状态字段，因此标签和模板哈希与旧版不同，不能将两版混用或覆盖：

```bash
"$BENCH_PY" -m portallayout openings benchmark protocol \
  --partition /home/feixia/pythonProject/AAAsrk/zind/zind_partition.json \
  --exposure-audit "$BENCH_DIR/historical_access_report.json" \
  --output "$BENCH_DIR/protocol.rebuilt.json" --seed 123

"$BENCH_PY" -m portallayout openings benchmark prepare-dev \
  --cohort experiments/portallayout_design10_20261105/R01/cohort.json \
  --manifest-dir experiments/portallayout_design10_20261105/R01/manifests \
  --raw-root "$ZIND_ROOT" --output "$BENCH_DIR/development_rebuilt" \
  --count 32 --min-houses 8 --max-per-house 4 --seed 123

"$BENCH_PY" -m portallayout openings benchmark audit-dev-coverage \
  --cohort experiments/portallayout_design10_20261105/R01/cohort.json \
  --sample-labels "$BENCH_DIR/development_rebuilt/labels.unreviewed.jsonl" \
  --protocol "$BENCH_DIR/protocol.rebuilt.json" --raw-root "$ZIND_ROOT" \
  --output "$BENCH_DIR/development_coverage.rebuilt.json" --seed 123
```

重新读取 SALVe 时，`--prediction-root` 使用本机 `/home/feixia/pythonProject/AAAsrk/salve/data/ZInD_HorizonNet_predictions/horizon_net`，输入使用公开的 `inputs.jsonl`，不经由需要 GT 位姿图或尺度的 SALVe 上游加载器。正式共同图像清单先用 `freeze-common` 按输入文件存在性冻结，再记录每个方法的 `ok`、`no_candidates`、缺失和转换/推理失败；失败不等同于空候选。

## 后续训练与评测顺序

1. **隔离布局骨干训练（已停止）。** 曾在 1,260 个 fit 和 78 个 selection 房屋上启动 200 轮后台训练，未链接 calibration/test；`setup_report.json` 记录的是启动前状态。[启动契约](layout_training_launch_contract.json)和[启动快照](layout_training_launch_receipt.json)记录来源、配置和进度；[实时状态](../../outputs/opening_recall_comparison_20261108/layout_training_setup/checkpoints/Bi_Layout_Net/opening_benchmark_isolated/status.json)以当前文件为准。每完成一轮保存模型、优化器及随机状态，第一轮完成前中断须从头开始。训练完成后仍需核对日志和 checkpoint 来源，并审计候选测试房屋的历史暴露。
2. **生成训练标签和特征。** `export-labels` 为各角色生成原始实例清单，人工核验后导入；`combine-inputs` 和 `cache-features` 只读取 RGB 清单并缓存统一骨干特征、双深度和匹配器特征。审核单图可覆盖部分 unknown，损失掩码会忽略这些区域。
3. **训练 A/B 和 D。** 使用 `train-head --model A` 和 `--model B`，固定相同样本、种子、骨干、初始化、增强与优化预算；至少报告三次预设种子及参数量。使用 `train-dq` 训练门检测，注意它是空目标和接缝适配版。均须先解决来源审计及标签条件，不使用 `--diagnostic-allow-unverified` 生成正式结果。`train-head` 与 `train-dq` 在每个完成的 epoch 原子保存 `last.pt`、优化器及随机状态；意外中断后以原参数和输出目录加 `--resume`，数据、设备、配置或训练预算不一致会拒绝恢复，未完成的 epoch 需要重跑。
4. **训练并冻结共同匹配器。** 对 fit 房屋的四组实际候选使用 `train-matcher` 和已审核对应进行统一训练，按来源平衡取样。`matcher.last.pt` 默认为每 25 步保存一次，可用同参数和 `--resume` 恢复；未结束步骤从最近保存点重跑。`matcher.pt` 完成训练后仍标记未校准；`calibrate-matcher` 只能使用 calibration 房屋的共同匹配器分数，无法满足支持量或约束时保留失败，不回退为测试调参。
5. **冻结验证工作点并测试。** `sweep-validation` 对 A/B 概率图重新生成区间，对 D 按原始峰值分数扫描；先用同一校准清单对 C 运行 `evaluate --categories door --role calibration --protocol ...`，再以该摘要通过 `select-budget` 选择候选数及 FP/图预算工作点。C 只作为固定点，不能计算其原生 AP 或有意义的 Recall@K。最终按冻结清单运行 `evaluate`、`complementarity`、`match-pairs` 和 `evaluate-pairs`；`bootstrap` 给出单图召回差值的房屋配对区间，`bootstrap-pairs` 给出跨图召回、Top-1 和负对接受/拒绝率的房屋配对区间。分别保留全部实例、图像对、失败及分母，D 的 opening 和合并结果为“未评估”。

查看骨干训练状态与日志：

```bash
systemctl --user status portallayout-opening-layout-20261108.service
journalctl --user -u portallayout-opening-layout-20261108.service -f
```

所有命令和参数可通过下面的帮助查看，输出默认拒绝覆盖已有结果：

```bash
"$BENCH_PY" -m portallayout openings benchmark --help
"$BENCH_PY" -m portallayout openings benchmark train-head --help
"$BENCH_PY" -m portallayout openings benchmark train-dq --help
"$BENCH_PY" -m portallayout openings benchmark train-matcher --help
```

完整实验仍依赖可核验的单图和跨图人工标注、未污染的测试清单、真实训练权重及校准；这些证据在产生之前不应填写正式对比结果。

`match-pairs` 默认只导出未验证的位姿候选。只有同时提供绑定该匹配器 checkpoint 的已选定校准文件及其阈值时，才会用预测的其他开口作为独立证据并检查多个位姿假设是否一致；通过后导出 `pose_status=valid`，整个选解过程不读取 GT。这个状态表示通过选定的几何检查，不证明位姿正确；证据不足或冲突仍保留为 unverified/conflicting。当前没有已完成的校准和真实位姿结果，不能填写位姿误差。
