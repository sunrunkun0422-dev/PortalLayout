<!-- 修改记录：2026-11-11 12:56 CST，记录内存压力中断与 GPU 续训。 -->
# 融合开口实验续训记录

2026-11-11 12:38，系统 `systemd-oomd` 因用户会话内存压力超过阈值，终止了 `portallayout-fused-cpu-20261110.service`。这是内存回收压力触发的中断，不能据此判断 GPU 故障，也不能推断是物理内存完全耗尽。

完整融合模型和 `legacy` 对照均已完成 10 轮并按规则早停：完整模型的最佳验证损失出现在第 5 轮，为 1.5953；`legacy` 最佳为第 7 轮的 1.3724。两种模式的损失项不同，这两个数不能直接用于比较模型召回。视觉对照的第 5 轮检查点完整，第 6 轮未完成，最后一次中断前进度记录为 38,416／54,033 张。

## 恢复方式

训练继续使用 `cuda:0` 上的 RTX 4060 Ti；CPU 负责数据加载。加载进程由 12 调整为 8，每个加载进程的预取由 2 批调整为 1 批，主进程的 PyTorch CPU 线程保持 12。模型、优化器及其状态、随机状态、数据、batch、学习率、训练预算和早停规则保持不变，完整模型和 `legacy` 不重新训练。

使用 `tools/migrate_fused_loader_checkpoint_20261111.py` 建立新的资源合同，将视觉对照的第 5 轮模型、优化器和随机状态迁移到新目录，再重跑未完成的第 6 轮；源检查点未覆盖。真实图预检中，从同一检查点分别用原配置和新配置继续训练一轮，参数最大差异为 `2.98e-8`，验证损失一致。此预检不保证后续全部训练轨迹逐位相同。

完整模型、`legacy` 使用原 12 进程配置；后续对照使用 8 进程配置。数据、监督、训练预算和模型设置相同，但运行资源配置存在差异，报告时应保留该说明。

## 查看进度

```bash
systemctl --user status portallayout-fused-recovery-20261111.service
cat outputs/opening_recall_comparison_20261108/fused_A_20261111_recovery/pipeline_status.json
cat outputs/opening_recall_comparison_20261108/fused_A_20261111_recovery/train_visual/status.json
tail -f outputs/opening_recall_comparison_20261108/fused_A_20261111_recovery/pipeline.log
```

新入口为 `tools/run_fused_opening_recovery_20261111.sh`。它复用已完成模型、继续三个尚未完成的对照，然后使用冻结清单完成校准和评估；服务对异常退出设置了有限次数的自动重启，重启时从最后一个按轮检查点恢复。训练与模型选型结果均来自未经逐图审核的 ZInD 原始标签；正式召回结果需等评估阶段完成。
