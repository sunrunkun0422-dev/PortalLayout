> 修改记录：2026-11-09 15:32 CST — 增加 ZInD 原始划分和图片路径盘点；保留此前记录。
> 修改记录：2026-11-09 15:31 CST — 建立 SemRayLoc 官方源码与 ZInD 权重复现记录，记录组件检查、论文协议差异与后台诊断。

# SemRayLoc 复现记录

**状态：尚未完成论文复现。** 已取得官方源码和 ZInD 权重，完成训练集单图网络前向以及一个训练房屋的适配预处理；单图定位诊断正在后台生成射线缓存。尚无经过协议核验的完整测试集 Recall，下面的论文数据不是本机结果。

## 论文与项目关系

[Supercharging Floorplan Localization with Semantic Rays, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Grader_Supercharging_Floorplan_Localization_with_Semantic_Rays_ICCV_2025_paper.pdf) 在**已给定语义户型图**的条件下，将单张透视图定位到户型图，输出二维位置和朝向。它用图像预测的深度射线和语义射线构建概率体，再对候选位置进行精化；可进一步使用房间类别缩小搜索区域。这与 PortalLayout 从多张观测恢复跨房间布局的输入条件和目标不同，数值不能直接作为同任务比较。

论文中 ZInD 测试集的 Ours-s / Ours-r（分别不使用 / 使用房间标签）报告 R@1m 为 **33.96% / 38.01%**，R@1m 且旋转误差小于 30° 为 **29.30% / 31.86%**。这些是论文报告值，不是本机结果。

论文协议关键项：ZInD 官方划分；每个全景裁剪一张水平视角 80°、yaw 0° 的透视图；平移阈值 0.1、0.5、1 m，以及 1 m 和 30° 的联合阈值；地图网格 0.1 m、角度 10°、40 条预测射线、Top-5 精化、角度扰动 ±5°。论文称 ZInD 的融合权重为深度 0.4、语义 0.6；精化权重和对应融合权重相同。论文文字称粗阶段 7 条射线，而公开配置和插值默认 9 条，须在正式对齐时解释。

## 已验证资源

- [官方仓库](https://github.com/TAU-VAILab/SemRayLoc)，本机路径 `/home/feixia/pythonProject/AAAsrk/SemRayLoc`，commit `072b7a3d6056c44ad95d08b269bdd296fc3eadab`；源码独立保存，未修改上游仓库。
- 官方 ZInD 深度权重 `/home/feixia/pythonProject/AAAsrk/SemRayLoc_weights/zind_depth.ckpt`，SHA-256 `9dd1611aca820dc0aa6d341579dae4e75a74c2870332dade1e23ad7390a95cb9`，checkpoint epoch 99。
- 官方 ZInD 语义权重 `/home/feixia/pythonProject/AAAsrk/SemRayLoc_weights/zind_semantic.ckpt`，SHA-256 `f1ee439e60c7cbaa9e07db29239e8274699086f7d381d0e974bdf50fa6e8a593`，checkpoint epoch 23，房间输出 14 类。
- 本机原始 ZInD `/home/feixia/pythonProject/AAAsrk/zind/data`，官方 partition 为 train 1260、val 157、test 158 个房屋。经[路径清点](../../outputs/semrayloc_reproduction_20261109/raw_data_inventory.json)，各划分房屋 JSON 均可读，测试划分 6750 条全景记录均有对应图片文件；其中可用楼层尺度的有 252 个楼层、5692 条全景记录，另外 39 个楼层无尺度。仅检查元数据和文件存在，不代表文件可解码、姿态有效或均符合论文筛选条件。机器上 S3D 目前只发现 100 个测试场景，不能作为完整训练集。
- 使用 `bi_layout` 环境、CPU 对 train 房屋 `0000` 的一张真实图片裁剪并前向：严格加载全部权重键；深度输出 `[1,40]`，语义 `[1,40,4]`，房间 `[1,14]`，输出均为有限数。[结果](../../outputs/semrayloc_reproduction_20261109/weights_smoke.json)，[脚本](smoke_weights.py)。这是网络组件检查，没有验证预测准确率。脚本仅为绕开模型文件中未使用的 Lightning import 而临时注入占位模块，不是 Lightning 评测。
- 用 [单房屋兼容预处理脚本](smoke_preprocess.py) 在 train 房屋 `0000` 的 `floor_01` 生成了 32 个相机条目，每个 40 条射线。[处理结果](../../outputs/semrayloc_reproduction_20261109/processed_diagnostic/scene_0_floor_01/) 尚未经人工核验几何坐标或对齐论文数据。适配只将发布版 `ray_cast` 的三元返回结果补上 `normal=null`，并移除不受支持的 `cast_type` 参数；缺失接口的原意无法从仓库确认。

## 官方实现对齐风险

1. README 的 ZInD 预处理文件名与仓库实际文件名不同；发布的预处理调用 `ray_cast(..., cast_type=2)` 并接收四个值，但实际函数不接受此参数且仅返回三个值，本机已复现 `TypeError`。[上游问题 #4](https://github.com/TAU-VAILab/SemRayLoc/issues/4) 也报告了该异常。
2. 发布的评测构造 ZInD 数据集时未覆盖 `random_yaw=True` 默认值，与论文固定 yaw 的文字不一致；还存在运行期间修改 `ref_pose` 的行为。必须固定裁切并独立核对姿态方向。
3. 发布的评测对语义距离体调用 `localize` 时未设置 `localize_type`，因此使用默认的 depth 分支，而不是函数中另设的语义加权分支；代码和论文的关系需要分别对照，不能悄悄修正后称为官方原样。
4. 评测配置中 `num_of_scenes: 1`、融合权重 `[0.6, 0.4]`、精化 `alpha_similarity: 0.3`，都不应直接当成论文 ZInD 完整测试配置。`semantic_net_pl` 构造参数名是 `num_ray_classes`，评测传入 `num_classes`，需在真实 Lightning 环境验证并处理。评测在缺失缓存时跳过场景，精化失败时不计入相应分母；正式结果必须记录原始样本分母和每种失败。
5. Lightning 及 attrdict 尚未在 `bi_layout` 环境安装；项目 checkpoint 来自 Lightning 2.3.3，当前 Torch 1.12。应使用隔离环境验证依赖兼容，避免破坏正在运行的 PortalLayout 训练。当前 GPU 的既有训练没有被停止或抢占。
6. 上游 ZInD 评测偏差也有[未解决的报告](https://github.com/TAU-VAILab/SemRayLoc/issues/3)，不能推定简单改参数即可重现论文结果。

## 正在运行的单图定位诊断

[诊断脚本](diagnostic_localization.py) 只用训练集的 `0000_floor_01` 一张图，无房间类别约束；逐角度生成地图射线缓存，36 个方向各独立落盘，记录地图 SHA-256 和上游 commit，重启时可复用完成的方向。固定种子 123，图像 yaw=0；保留上游评测中语义体使用 depth 分支的行为。由于预处理接口适配、坐标和评测差异尚未核验，其结果**不是官方测试结果**。

由 systemd 用户服务 `semrayloc-diagnostic-20261109.service` 执行，低优先级、单 CPU 线程，不使用 GPU。查看：

```bash
systemctl --user status semrayloc-diagnostic-20261109.service
tail -f outputs/semrayloc_reproduction_20261109/diagnostic.log
cat outputs/semrayloc_reproduction_20261109/diagnostic_status.json
```

状态文件在首个方向完成后写入，结束后产生 `diagnostic_result.json`；中断后重新执行脚本可从已完成方向继续。即使该单图成功，也不代表测试集复现成功。

## 达到正式复现的剩余门槛

1. 验证预处理的颜色、射线距离、地图坐标、相机朝向和透视裁切；明确并记录与上游不一致的适配，训练集检查先行。
2. 建隔离环境并修复运行入口；显式区分“发布代码原样”和“论文协议对齐版”，固定随机种子，并保留失败与跳过记录。
3. 冻结官方测试房屋及可用样本清单，为每个样本生成地图、射线和模型预测；检查所有样本与场景覆盖。缺失输入和失败单独计数，不从分母中静默剔除。
4. 在固定协议下输出无房间类别与房间类别两种完整测试集 Recall 及样本计数，与论文 Table 1 分列比较；若数据、实现或范围不同则明确标注不可直接比较。
