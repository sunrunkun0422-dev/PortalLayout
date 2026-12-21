> 修改记录：2026-12-21 21:09 CST - 更新 Z5 多视图流程、四组对照和不补单机位的整层指标。

> 修改记录：2026-12-16 20:51 CST - 发布 PortalLayout-MV 多视图版本，补充方法、实验口径、复现条件与上游来源。

> 修改记录：2026-11-06 13:38 CST - 补充 GitHub 快照包含范围与本地实验资产说明。

> 修改记录：2026-11-05 19:40 CST - 按计算机视觉工程分层重构，合并当前指南并建立历史来源映射。

> 修改记录：2026-11-05 19:21 CST - 项目更名 PortalLayout，整理代码导航与统一命令入口；原首页及修改记录完整保存在历史说明。

# PortalLayout-MV

**Z5 · 已知位姿的多视图全景房间布局重建**　2026-12-21

输入同一房间的 RGB 全景图、已知位姿、米制尺度和房间归属，输出逐房轮廓。整层评估在同一坐标系中合并各房预测。跨房间匹配和位姿估计另行评测。

[方法与复现条件](docs/z5/README.md) · [结构图 SVG](docs/z5/figures/PortalLayout_Z5.svg) · [344 项操作与源码](docs/z5/operations.csv) · [消融结果](docs/z5/ablation.csv) · [评测汇总](docs/z5/results.csv)

[![Z5 从多视图证据、墙距分布到候选选择和墙段精修的完整流程](docs/z5/figures/PortalLayout_Z5.png)](docs/z5/figures/PortalLayout_Z5.svg)

1. **跨视图深度融合**将候选墙点投影到其他机位，融合图像特征与几何信息，估计射线上各个距离处的终止概率。[特征提取](portallayout/continuation/wall_features.py) · [学习目标](portallayout/models/layout_termination.py)
2. **轮廓选择**用五种射线采样方案拟合房间，依据观测一致性选定初始轮廓。[选择器](portallayout/continuation/module_study.py)
3. **墙段精修**用墙距分布和投影图像边缘约束墙的位置。联合估计还可用同组房间的方向信息。[配置](portallayout/continuation/round2_solver.py) · [几何求解](portallayout/geometry/wall_refinement.py)

## 平面 2D IoU

| 测试条件 | PolyLayout | 跨视图深度融合 Z5/A0 | 当前方案 |
|---|---:|---:|---:|
| ZInD 全景整层，246 / 248 层共同有效 | 76.05% | 79.30% | **79.83%** · A7 |
| ZInD 严格双图，14 层，每层 5 抽 | 71.18% | 84.19% | **84.38%** · A7 |
| ZInD 固定四图，362 房 | 73.65% | 88.25% | **88.63%** · A4 |
| Stanford 全部全景，160 房 | **95.41%** | 84.47% | 84.60% · A7 |

**整层保留全部 1,925 间真值房。** 各方法分别预测 1,017 间多机位房。728 间仅有单机位，180 间没有有效机位，均不补入轮廓。两层没有任何多机位房，记为 N/A。[整层计分代码](portallayout/evaluation/multiview_floors.py)

当前方案在 ZInD 全景整层上比 PolyLayout 高 3.78 个百分点，在 Stanford 上低 10.81 个百分点。比较采用本地运行记录，PolyLayout 的两组全景结果使用变长联合适配。各组样本有重叠，测试集曾用于诊断。协议和跨数据集局限见[评测说明](docs/z5/README.md)。

<details>
<summary>上一版 PortalLayout-MV（v0.4）的方法、结果、依赖与上游说明</summary>


**已知位姿的多视图全景房间布局重建 · Multi-View Panoramic Room Layout Reconstruction**

给定同一房间的 RGB 全景图、米制相机位置、朝向和相机高度，估计房间的平面外轮廓。MV 代表 Multi-View。当前实验已知完整房间归属和尺度，按房间拟合后放回同一楼层坐标系。

[方法与结果](experiments/spatial_continuation/README.md) · [实验协议](experiments/spatial_continuation/PROTOCOL.md) · [分区实验](experiments/partition_transfer/README.md) · [整层数据准备](experiments/layout_floors/README.md) · [复现与依赖](#复现与依赖)

## 从全景到房间轮廓

1. [单图前端](experiments/polylayout_four_view/frontend.py) 冻结 2026-09-10 的 Bi-Layout 与 OpeningSignalHead 权重，为每张全景的 256 个方向预测近墙、远墙深度及开口概率。
2. [跨视图融合](experiments/polylayout_continuation/model.py) 将候选墙点投影到其他机位，结合邻域特征与深度残差估计每个方向的墙距。超过四个机位时，[每个机位轮流作为主视角](portallayout/continuation/inputs.py)，与最近的三个邻居一起输入，保留所有主视角的预测。
3. [跨视图核验和拓扑选择](portallayout/continuation/verify.py) 检查可疑远墙的多视图支持。触发核验时，比较原轮廓、降权、修正后拟合和不同采样下的轮廓，按几何一致性选出结果。

[双区分割](portallayout/partition/)和[分界监督](experiments/continuity_evidence/README.md)是独立实验。分割路线在 18 间无开口记录的复杂测试房上，三个种子共 54 次决策全部回退到整房拟合。现有结果尚未证明这一组从拆分中获益。

## ZInD 房间平面 IoU

| 方法 | 固定四机位，362 间 | 固定四机位，268 间复杂房 | 全部合格机位，362 间 | 全部合格机位，268 间复杂房 |
|---|---:|---:|---:|---:|
| PolyLayout 原版权重，本地适配 | 73.65% | 68.81% | N/A | N/A |
| 跨视图深度融合 | 87.00% | 84.58% | 90.04% | 88.63% |
| 融合、核验与自适应拓扑 | 87.45% | 85.19% | 91.62% | 90.73% |

上述 362 间来自 139 套住宅，复杂房为其中的子集。全机位复杂房中，加入核验和自适应拓扑后，相对同一融合模型的逐房配对增益为 **2.09 个百分点**，住宅重采样 95% 区间为 [1.42, 2.87]。差值按未舍入数计算。测试住宅此前已用于诊断，结果属于重复评测。该批次只有固定四机位具备相同输入的 PolyLayout 对照。表内数据来自[本地实验](experiments/spatial_continuation/README.md)，不代表论文原表或无位姿整层重建成绩。

![复杂房间轮廓选择的配对增益和置信区间](experiments/spatial_continuation/paired_effects.png)

## 复现与依赖

从仓库根目录运行。先在具备项目依赖的环境中验证合成样例。发布时使用 Linux、Python 3.8、PyTorch 1.12.0、torchvision 0.13.0、NumPy 1.24.3、SciPy 1.8.1、Shapely 1.8.2、Pillow 10.4.0、Matplotlib 3.7.5、pandas 2.0.3、scikit-learn 1.3.2、PyYAML 6.0.3 和 pytest 8.3.5。历史 requirements.txt 中的 NumPy 版本与此环境不同。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q -rs tests/test_spatial_continuation.py tests/test_continuity_evidence.py \
  tests/test_partition_*.py tests/test_layout_floors.py tests/test_zind_floor_dataset.py \
  tests/test_cross_scene_matcher.py experiments/polylayout_continuation \
  experiments/polylayout_four_view experiments/zind_partition_feasibility/tests
```

无本地归档或 CUDA 时，依赖这些资源的集成测试会跳过。单元测试不需要训练。完整实验还需要按下表准备外部资源。

| 阶段 | 操作与依赖 |
|---|---|
| 生成房间清单 | 按 [Phase 0](experiments/zind_partition_feasibility/README.md) 准备有使用权限的 [ZInD](https://github.com/zillow/zind)，生成房间索引和案例清单。整层 RGB 主集和每房双机位对照另见[整层输入说明](experiments/layout_floors/README.md)。 |
| 四机位对照 | [四机位协议](experiments/polylayout_four_view/README.md)记录机位抽样与坐标变换。[源码和依赖指纹](experiments/polylayout_four_view/evidence/contract.json)记录前端、权重和上游提交。 |
| 融合训练和推理 | [融合实验](experiments/polylayout_continuation/README.md)包含训练顺序、[四图输入示例](experiments/polylayout_continuation/evidence/rgb_smoke/views.json)和[模型指纹](experiments/polylayout_continuation/evidence/freeze_main.json)。示例路径相对于 JSON 文件。单房入口只执行对应融合模型和轮廓拟合。 |
| 全机位核验与评估 | 按[跨视图实验协议](experiments/spatial_continuation/PROTOCOL.md)准备冻结观测和融合权重，依次执行校准、评分与汇总。分割网络的训练和回退规则见[分区实验](experiments/partition_transfer/README.md)。 |

发布内容包括源码、测试、配置及精选统计和图表。原始数据、模型权重、运行缓存、批量预测和第三方依赖需另行准备。实验说明标为本地的文件仅在对应阶段运行后可用。各目录的 `evidence/` 保存历史记录，训练入口仍使用各自的 `runs/` 目录。原版 0528 全机位适配复跑还依赖历史位姿、线段和参照网格归档。

### 上游与复用范围

本分支复用 [Bi-Layout](docs/archive/upstream.md) 和 PortalLayout 的全景前端。原版 [PolyLayout](https://github.com/ghanning/PolyLayout/tree/e4220b702fa01181802f001a28fb7ff8631fd0da) 用于对照和分组研究。[本地适配器](portallayout/evaluation/polylayout_joint.py)调整不同机位数下的批处理和浮点归约顺序，[分块计算](portallayout/evaluation/polylayout_blocks.py)用于降低显存占用。保留上游署名与 [Apache 2.0 许可证](LICENSE)。

对照实验使用同级的 `../PolyLayout/.venv/bin/python` 和 [MultiViewRoomLayout](https://github.com/ghanning/MultiViewRoomLayout)，另需 [DeepLSD](https://github.com/cvg/DeepLSD) 与 [OmniCV-Lib](https://github.com/ghanning/OmniCV-Lib)。[适配入口](experiments/polylayout_four_view/polylayout_backend.py)列出本地目录。原版权重为 ScanNet++ 微调版，还需 DINOv2、DeepLSD 权重，以及 mapbox_earcut 和 Manifold3D 等依赖。

</details>

---

## PortalLayout 原项目与跨房间流程

以下为原项目说明。跨房间匹配、位姿估计和整层组装有独立的输入与评估协议。

**开口引导的跨房间布局重建 · Opening-Guided Cross-Room Layout Reconstruction**

从整层全景 RGB 预测单图布局与开口，学习跨图对应，估计相对位姿并组装楼层布局。基于原始 Bi-Layout 前端扩展；代码实现、开发实验和正式效果结论分开记录。

## 快速开始

```bash
conda activate bi_layout
python -m pip install --no-deps --no-build-isolation -e .
python -m portallayout --help
python -m portallayout floor run infer --help
```

在仓库根目录运行。可编辑安装注册 `portallayout` 命令；配置、权重与数据依赖源码工作区，尚未提供包含这些资源的独立部署包。

## 项目结构

```text
PortalLayout/
├── portallayout/         # 核心 Python 包
│   ├── models/          # Bi-Layout、开口表征、匹配器与辅助网络
│   ├── datasets/        # Dataset、构建器、标签与数据契约
│   ├── losses/          # 训练损失
│   ├── engine/          # 训练、标定、推理流程
│   ├── geometry/        # 位姿、图优化与布局组装
│   ├── evaluation/      # 匹配、位姿与楼层指标
│   ├── preprocessing/  # 前处理
│   ├── postprocessing/ # 后处理
│   ├── visualization/  # 绘图与查看器
│   ├── config/         # 配置加载逻辑
│   └── utils/          # 缓存、checkpoint、日志等通用工具
├── configs/             # 实验 JSON；layout/ 为单图 YAML
├── tools/               # CLI、诊断及实验入口
├── tests/               # 回归与兼容性测试
├── data/                # 实际数据，默认不提交
├── checkpoints/         # 模型权重，默认不提交
├── outputs/             # 运行输出，按现有规则保留报告
├── experiments/         # 冻结实验与证据
├── docs/                # 当前指南、六份历史合订本和审计清单
├── deliverables/        # PPT、图像及演示交付物
├── pyproject.toml       # 包元数据、可编辑安装与测试入口
└── requirements*.txt    # 运行与开发依赖
```

根目录原 `models/`、`dataset/`、`utils/` 等目录仅保留导入兼容桥；`src/config`、`src/dataset`、`src/output` 是兼容链接。`main.py`、`inference.py`、`convert_ckpt.py` 是原单图入口；新代码统一导入 `portallayout.*`。完整兼容说明见 [开发指南](docs/development.md)。

## 文档

从 [文档总入口](docs/README.md) 阅读当前架构、数据、训练、推理与评估。

GitHub 保存代码、配置、测试、交付材料和精选实验报告；完整数据集、权重、逐样本预测及缓存保留在本机。实验记录中的本机路径不能在其他机器直接使用，复现实验前请按 [快照说明](docs/project/github_snapshot.md) 准备对应资产。

本次重构的 [文件清理建议](docs/cleanup.md) 与 [全量 Markdown 审计](docs/project/audit/markdown_inventory.csv) 列出已合并资料、应保留证据以及可清理候选。

## 研究边界与来源

新版 matcher 使用 log-Sinkhorn 与 dustbin，legacy matcher 保留 softmax。strict 与 exploratory 分别记录，不以探索性拼接冒充严格校准结果。候选可解性、正确匹配、位姿准确率与楼层指标分别统计，保留 No Match、失败和断连分量。

原始 Bi-Layout 作者、论文引用、致谢与安装历史完整保存在 [上游说明](docs/archive/upstream.md)，许可见 [LICENSE](LICENSE)。本次结构重构没有重训或更新模型成绩。
