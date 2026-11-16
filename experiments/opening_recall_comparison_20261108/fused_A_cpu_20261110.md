<!-- 修改记录：2026-11-10 21:02 CST，注明旧目录的状态文件为中断时快照。 -->
<!-- 修改记录：2026-11-10 21:00 CST，记录 CPU 并行调整、预检和训练切换。 -->
# 融合开口训练的 CPU 并行调整

应用户要求，将同一组实验的数据加载进程从 2 增至 12，PyTorch 主进程的 CPU 计算线程从 4 增至 12。机器有 12 个逻辑 CPU；数据位于机械硬盘，因此进程数拉满并不保证 CPU 每一时刻都达到 100%。模型、初始化、训练／选型清单、随机种子、batch 16、Adam 学习率、最大和最小轮数及早停规则不变。各消融模型均使用相同的新并行配置。

## 切换与验证

原实验位于 `outputs/opening_recall_comparison_20261108/fused_A_20261110/`。切换时原实验的第 1 轮尚未生成按轮检查点，最后一次进度记录为 8,016／54,033 张。因此新实验从同一个原 A 最佳权重重新开始第 1 轮；原目录和日志保留，旧目录的状态文件是中断前快照，当前状态应查看新目录。切换信息记录在新输出目录的 `handoff.json`。原二维特征缓存和校准／评估清单直接复用，无需重新提取。

不同加载进程数的测试分别使用 160 张互不相同的随机图，并与原训练同时运行：2、4、8、12 进程分别约为 11.45、12.99、17.88、19.15 图／秒。受机械硬盘缓存和并行任务影响，这只是加载环节的近似测量，并非整轮训练速度。完整记录位于原输出目录的 `cpu_loader_benchmark.json`。

12 个加载进程及 12 个计算线程的真实图批次预检通过：连续训练和从检查点恢复后的参数最大差异为 `8.87e-7`；相关自动测试 57 项通过。训练仍按轮保存模型、优化器和随机状态。

## 运行与查看

新服务及结果位于 `outputs/opening_recall_comparison_20261108/fused_A_20261110_cpu/`：

```bash
systemctl --user status portallayout-fused-cpu-20261110.service
cat outputs/opening_recall_comparison_20261108/fused_A_20261110_cpu/pipeline_status.json
cat outputs/opening_recall_comparison_20261108/fused_A_20261110_cpu/train_full/status.json
tail -f outputs/opening_recall_comparison_20261108/fused_A_20261110_cpu/pipeline.log
```

入口为 `tools/run_fused_opening_pipeline_cpu_20261110.sh`。模型和每个训练阶段仍受新的配置、数据与代码哈希合同约束；中断后使用同一入口可从已保存轮次恢复。原版使用 2 个加载进程，不应与本次 12 进程版本混用检查点或直接覆盖合同。
