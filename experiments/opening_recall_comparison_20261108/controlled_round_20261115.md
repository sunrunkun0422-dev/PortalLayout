<!-- 修改记录：2026-11-15 23:00 CST — 新增受控开口训练、开发诊断和盲审操作说明。 -->
# 开口检测新一轮受控训练

本轮使用未经逐图审核的 ZInD 原始 door + opening 标注。E1 是原 A 密集头、E2 在此基础上增加中心／宽度／偏移、E3 再加入视觉／结构／几何残差。三组统一初始化原 A，冻结布局骨干，Adam、batch 16、学习率 0.0003，8 个加载进程、每进程预取 1 批，至少 10 轮、最多 20 轮，损失 3 轮不改善早停；对象分数和边界修正不用于本轮候选。

先训练三组 seed 123；E2/E3 若在选型集满足等 C 候选预算、联合召回比原 A 高至少 1 个百分点、窄目标召回不下降及未匹配候选/图不增加，选最优组，并对它和 E1 补充 seed 456/789。无组通过则保留门槛失败，不启动多种子确认。每轮同时保存最低损失和等预算召回最佳检查点；独立扫描密集与中心阈值，允许关闭分支；候选不事后截断。另报平均不超过 4 个候选/图的高召回工作点。

状态、日志和复现入口：

```bash
systemctl --user status portallayout-controlled-round-20261115.service
cat outputs/opening_recall_comparison_20261108/controlled_round_20261115/pipeline_status.json
tail -f outputs/opening_recall_comparison_20261108/controlled_round_20261115/pipeline.log
```

总控入口 `tools/run_controlled_openings_20261115.py` 会校验文件哈希、原始缓存、预检及训练/选型/校准/留出房屋隔离；阶段失败时保留原因，不绕过合同。训练在最后完整轮次的 `last.pt`、优化器与随机状态恢复；若第一轮中断则重跑第一轮。校准、留出预测和报告在训练门槛处理后自动执行；C 保持固定输出，B/D 使用此前冻结工作点。训练完成不代表性能门槛通过。

本轮的 500 张留出图片排除了先前测试的 500 张：从 31 个候选测试房屋的 724 张剩余合格图片中按固定哈希抽取；这些房屋在旧实验中已访问，骨干、SALVe 和 B/D 历史暴露未知，不称完全独立测试。[划分审计](../../outputs/opening_recall_comparison_20261108/controlled_round_20261115/split_audit.json) 与 [留出合同](../../outputs/opening_recall_comparison_20261108/controlled_round_20261115/holdout/manifest.json)保留房屋和文件哈希。成功无候选计入分母，缺失和转换失败独立报告，D 的 opening 覆盖只作诊断。

[候选来源及边界诊断](../../outputs/opening_recall_comparison_20261108/controlled_round_20261115/diagnostics/frozen_evaluation_retrospective.json)是对旧评估结果的事后分析；[独立阈值开发扫描](../../outputs/opening_recall_comparison_20261108/controlled_round_20261115/diagnostics/fused_development_independent_thresholds.json)只使用已公开的旧校准集，不能视作新留出评估。

## 门后特征可见性盲审

打开 [100 张盲审页面](../../outputs/opening_recall_comparison_20261108/controlled_round_20261115/blind_review/index.html)：60 张开发图、40 张留出图按房屋均衡和固定哈希选取，页面只展示原始投影，不展示模型输出。逐实例同时选择“位置确认”与“可辨认门后特征”才作为确认阳性；部分、未知、拒绝均不会自动当作负例。必要时校正水平端点、添加漏标，只有实际确认全图清单完整才勾选完整。保存浏览器本地进度并下载 JSONL，文件应长期保存。

模型推理完成并获得审核 JSONL 后，可执行（输出路径须新建）：

```bash
/home/feixia/anaconda3/envs/bi_layout/bin/python tools/evaluate_visible_behind_review_20261115.py \
  --reviews /path/to/visible_behind_reviews.jsonl \
  --review-manifest outputs/opening_recall_comparison_20261108/controlled_round_20261115/blind_review/manifest.json \
  --prediction-dir outputs/opening_recall_comparison_20261108/controlled_round_20261115/predictions/holdout \
  --workpoints-dir outputs/opening_recall_comparison_20261108/controlled_round_20261115/workpoints \
  --role holdout --budget equal_C --output /path/to/new_review_evaluation.json
```

审核结果仅报告确认可见的正例召回、水平区间覆盖至少 90% 的召回与未知/失败数量，不推断候选精确率、门后二维内容完整性或跨房间重建质量。开发图审核结果应改用 `--role development --prediction-dir outputs/opening_recall_comparison_20261108/controlled_round_20261115/predictions/development`，另行指定不重复的输出路径；这些结果属于开发诊断。
