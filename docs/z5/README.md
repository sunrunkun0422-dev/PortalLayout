> 修改记录：2026-12-21 21:09 CST - 发布 Z5 结构图、消融结果和复核说明。

# Z5 多视图布局重建

[总图](figures/PortalLayout_Z5.svg) · [操作索引](operations.csv) · [指标汇总](results.csv) · [训练记录](training.json) · [源码校验值](sources.json)

下载仓库后，在浏览器打开本目录的 [index.html](index.html)，可切换九组配置并检索 344 项操作。图中的全景和中间几何为示意，表格使用实测汇总值。GitHub 文件页可直接查看 SVG 和 CSV。

## 从观测到轮廓

| 环节 | 输入及输出 | 实现 |
|---|---|---|
| [V 观测](figures/V.svg) 与 [P 投影](figures/P.svg) | 冻结 Bi-Layout 前端产生近远墙、开口和图像特征。把候选墙点投到其他机位的五个高度。超过四张时轮换主视角，每次配最近三个邻居。 | [采样](../../portallayout/continuation/inputs.py) · [特征](../../portallayout/continuation/wall_features.py) |
| [T 分布](figures/T.svg) 与 [L 训练](figures/L.svg) | Z5 学习 80 格终止分布与格内偏移，同时使用独立穿越监督。保留完整分布，期望墙距用于初始拟合。 | [模型和损失](../../portallayout/models/layout_termination.py) · [训练](../../portallayout/continuation/layout_runner.py) · [推理](../../portallayout/models/wall_posterior.py) |
| 五候选选择 | 按步长与起始列 (1,0)、(2,0)、(2,1)、(4,0)、(4,2) 拟合，以观测代价选择初始轮廓。A0 到此结束。 | [候选生成和选择](../../portallayout/continuation/module_study.py) |
| [D 墙距](figures/D.svg)、[E 图像边缘](figures/E.svg)、[A 方向](figures/A.svg) | 从同一初始轮廓出发，分别约束射线首交距离、墙段投影与组内方向。有效房间不足两间时关闭共享方向。 | [开关](../../portallayout/continuation/round2_solver.py) · [锁定参数](../../experiments/layout_transfer/round2_20261221/tuning/locked.json) |
| [U 更新](figures/U.svg) | 每墙更新法向位移，每房更新角度。五步迭代中重算射线首交和可见性，检查多边形有效性和相机位置。 | [几何求解](../../portallayout/geometry/wall_refinement.py) |

## 如何解读结果

三种系统使用相同分组与相机输入。PolyLayout 全景组用变长联合适配，严格双图用原版联合，四图用逐房估计。Z5 逐房对照采用 A4，联合对照采用 A7。Z5 的三个种子为 123、3407、2026，在相同样本上取均值。严格双图先在每层平均五次抽样。房间和楼层分别等权，四行的分母不能相加。

- **整层**按整层预测并集与完整真值并集计算 IoU。ZInD 248 层中有 246 层可共同计分。与 PolyLayout 相比，A7 在 175 层更高、71 层更低。按 141 栋住宅配对重采样 5,000 次，平均差的 95% 区间为 +2.78 至 +4.81 个百分点。平均每层多估面积从 12.20 降到 2.44 平方米，漏检面积从 15.86 升到 19.49 平方米。
- **四图消融**使用 139 栋住宅的 362 间房。[九组结果](ablation.csv)与[配对差值](contrasts.csv)采用 0 至 1 的 IoU。A0 使用原五候选，C0 在同一起点进行五步点估计。A1 至 A7 分别启用求解器中的不同约束。A4 相比 A0 提高 0.3775 个百分点。其余条件固定时，A7 相比 A6 引入完整分布提高 0.7350 个百分点，相比 A5 加入边缘提高 0.0434 个百分点，相比 A4 加入方向共享提高 0.0014 个百分点，最后一项的 95% 区间跨零。各差值的对照不同。
- **迁移**在 Stanford 160 间全景房间上，A7 低于 PolyLayout 10.81 个百分点。各系统的训练来源和求解器不同。这里报告本地复测，测试样本曾用于诊断，不能据此声称对未知场景普遍有效。

## 运行与验证

从仓库根目录运行。Z5 使用 Linux、Python 3.8.20、PyTorch 1.12.0、NumPy 1.24.3。依赖可参照[首页的环境说明](../../README.md#复现与依赖)。PolyLayout 在独立 Python 3.10 环境中运行，三维指标依赖 Manifold3D。可用环境变量 `PORTAL_PYTHON` 指定 PortalLayout 的解释器，默认使用当前解释器。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q -rs tests experiments/polylayout_continuation \
  experiments/polylayout_four_view experiments/zind_partition_feasibility/tests
```

没有数据、预训练模型或外部仓库时，相关集成用例会跳过。对照需要同级 [PolyLayout](https://github.com/ghanning/PolyLayout/tree/e4220b702fa01181802f001a28fb7ff8631fd0da) 和 [MultiViewRoomLayout](https://github.com/ghanning/MultiViewRoomLayout)，还需对应版本的 DeepLSD、OmniCV、MoGe、DINOv2 权重及 Stanford 线段归档。[适配器](../../experiments/polylayout_four_view/polylayout_backend.py)列出了本地路径。上游署名和 [Apache 2.0 许可证](../../LICENSE)沿用原项目。

完整实验还依赖授权的 ZInD 和 Stanford 数据、房屋划分、输入索引、冻结观测、前端与三种子权重、特征缓存和预测归档。仓库提供配置、摘要与校验值，未随本次发布上传这些大文件。按阶段查看入口参数可运行以下命令。

```bash
python -m tools.prepare_wall_features --help
python -m tools.run_layout_transfer --help
python -m tools.run_layout_benchmark --help
python -m tools.export_wall_posterior --help
python -m tools.select_wall_refinement --help
python -m tools.run_wall_refinement --help
python -m tools.score_wall_refinement --help
```

**复核首页第一行**需要本地 `experiments/layout_benchmark/run` 下的冻结清单、基线输入和预测，以及第二轮预测和 ZInD 标签。历史全景归档包含共享单机位输出，常规评分表的 `floors_floor` 行保留旧口径。下列只读入口在计算 IoU 前将三列的预测都限制到多机位房，保留完整真值并检查输入及预测摘要。

```bash
python -m tools.score_multiview_floors \
  --predictions experiments/layout_transfer/round2_20261221/predictions
```

[源码摘要](sources.json)合并了第一轮、第二轮和图解引用的 60 个文件。[训练记录](training.json)保存数据清单、采样和权重的 SHA-256，可用于比对已有归档。
