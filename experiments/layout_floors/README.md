> 修改记录：2026-12-16 20:51 CST - 区分随版本发布的证据和需在本地准备的文件。

> 修改记录：2026-12-16 20:43 CST - 补充数据核验结果、严格对照楼层名单和历史机位复核。

> 修改记录：2026-12-16 20:36 CST - 整理 ZInD 整层 RGB 主集、已知位姿输入、每房双机位对照和离线标注。

# PortalLayout-ZInD-v1 整层布局数据集

`data/PortalLayout-ZInD-v1/index.html` · `data/PortalLayout-ZInD-v1/index/houses.csv` · `data/PortalLayout-ZInD-v1/index/floors.csv` · `data/PortalLayout-ZInD-v1/index/rooms.csv` · `data/PortalLayout-ZInD-v1/index/observations.csv` · `data/PortalLayout-ZInD-v1/summary.json`

这是 PortalLayout 基于 Zillow Indoor Dataset（ZInD）整理的本地数据版本。原始图片和标注归上游所有。沿用上游的住宅划分，保留住宅编号的前导零。住宅内的所有楼层、完整房间和全景只属于同一划分。使用数据时请遵守原始数据许可和访问条款。

## 主集按楼层取样

一次输入是一层的全部可读 RGB 全景。图像按不含房间号的独立编号排列。主输入不提供房间归属、相机位姿、尺度、子区、开口或墙线。未按模型成绩、房型、开口、机位多少或能否拼通筛选。每房只取两张的对照另行记录。

| 官方划分 | 住宅 | 楼层 | 完整房间 | 全景 | 多房楼层 | 有米制尺度的多房楼层 |
|---|---:|---:|---:|---:|---:|---:|
| 训练 | 1,260 | 2,168 | 18,002 | 54,034 | 2,108 | 1,901 |
| 验证 | 157 | 278 | 2,212 | 6,664 | 267 | 233 |
| 测试 | 158 | 291 | 2,271 | 6,750 | 285 | 248 |
| 合计 | 1,575 | 2,737 | 22,485 | 67,448 | 2,660 | 2,382 |

完整房间按原始 `merger` 下的 `complete_room` 计数。保留了只有次机位的 `0087/floor_01/complete_room_01`。楼层主键是住宅加楼层。全景使用 `observation_id`，不要按短机位号或裸文件名连接记录。0363 和 1348 各有一间房存在不同子区共用短机位号的情况。

## 对齐之前的已知位姿实验

这组实验给定米制尺度、平面位姿、相机高度和完整房间归属，仅使用 `is_inside=true` 的合格室内图。机位有效性不依赖标注墙线、开口、是否主机位或最终得分。重复位置的图像仍在全量输入中。双图对照在房间内按 0.0001 米容差区分中心。沿用 0528 一层的抽样方式，每层重置种子 1，按房号和机位数字顺序排列，同号用独立编号消歧。每间合格房无放回抽两张，抽一次并保存顺序。所有待比较方法共享同一份列表。

| 划分 | 有尺度楼层 | 已知位姿可用全景 | 多房且每房有室内图 | 每房均有双机位的多房楼层 | 严格对照住宅 | 严格对照房间 | 同层全量室内图 | 每房两图 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 训练 | 1,957 | 45,320 | 1,138 | 72 | 66 | 372 | 1,681 | 744 |
| 验证 | 244 | 5,306 | 134 | 11 | 11 | 76 | 321 | 152 |
| 测试 | 252 | 5,370 | 155 | 14 | 12 | 57 | 252 | 114 |

在 291 个测试楼层中，39 层缺尺度。其余 252 层有 1,929 间房，其中 180 间没有合格室内机位，728 间有一个，1,021 间有两个或更多。测试主集的 6,750 张图中，1,058 张所在楼层缺尺度，另 322 张缺室内归属确认。这些图保留在 RGB 主集。

**同预算整层对照采用 14 层、57 间、114 张。** 同一批楼层若使用全部合格室内机位，共 252 张。其余 202 层至少有两间房支持双机位，但有其他房间达不到要求，只作部分房间对照。这两组加起来对应历史 PolyLayout 的 216 层、987 间可配对房，机位抽样需按新清单统一重跑。旧版 196 层的整层评测另有筛选条件，旧指标不沿用。0528 一层属于严格对照，同时标记为已查看的历史案例。

## 本地读取

根目录为 `data/PortalLayout-ZInD-v1`。浏览目录、索引和标签供核查，模型输入只读相应清单和图像。用 `LayoutFloors` 读取这个版本。图像路径以数据集根目录为基准，通过相对符号链接指向本机 `../zind/data`，不复制 JPG。不要把源路径或符号链接的真实目标名称交给模型。

| 模式 | 每层提供什么 | 测试清单 |
|---|---|---|
| `all_panoramas` | 主任务的完整 RGB，未分房 | `data/PortalLayout-ZInD-v1/splits/test/all_panoramas.jsonl` |
| `known_all` | 已知位姿条件下全部合格室内全景，含单机位房 | `data/PortalLayout-ZInD-v1/splits/test/known_all.jsonl` |
| `paired_all` | 严格双图楼层的全部合格室内全景 | `data/PortalLayout-ZInD-v1/splits/test/paired_all.jsonl` |
| `two_per_room` | 至少两间房且每房都可抽两张 | `data/PortalLayout-ZInD-v1/splits/test/two_per_room.jsonl` |
| `two_partial` | 至少两间可抽两张，仍有其他房间无法抽两张 | `data/PortalLayout-ZInD-v1/splits/test/two_partial.jsonl` |

```python
from portallayout.datasets.layout_floors import LayoutFloors

root = "data/PortalLayout-ZInD-v1"
data = LayoutFloors(root, "train")
sample = data[0]
for rgb in data.images(0, size=(1024, 512)):
    print(rgb.shape)
```

`data.supervision(i)` 只供训练监督或离线评分，返回该层所有完整房间的 `layout_complete` 外环，使用 ZInD 原生楼层 XY。需要米制时将坐标乘 `meters_per_unit`。已知位姿输入里的 `center` 和 `camera_height_m` 已是米，`rotation` 为原生逆时针角度。PolyLayout 的 X 轴转换留在模型适配器。详细的离线观测、原始开口和子区可按 `contract.json` 的分区来源和标签中的 `source_label_dir` 查找。

## 评价边界

- 训练、选型、校准和测试按住宅隔离。验证集按具体实验预先划分选型和校准住宅。旧测试住宅已用于诊断，本次整理没有产生新的独立盲测集。
- 整层 IoU 先分别合并预测和整层真值，再算交并比。零机位房仍保留在整层真值。逐房 IoU 按完整房间对应并报告有效数、缺失与失败，比较时列出共同覆盖集。缺必要尺度的指标记为 N/A。断连楼层保留在分母。
- 仅 RGB、已知位姿和使用分区或墙线真值的诊断分别报告。严格双图和同层全量可对比机位预算影响，比较方法本身时使用相同图像和同等先验。原始图像数按全景计，一张切出的多个透视方向仍为同一机位。
- 本次只组织数据，没有训练模型或计算新的布局指标。

## 核验与复建

[核验摘要及 14 层名单](summary.json) · `data/PortalLayout-ZInD-v1/audit.json` · `data/PortalLayout-ZInD-v1/contract.json`

本次重新计算了 54,034 张训练图的 SHA-256，均与训练底表的解码记录一致。另对 13,414 张验证和测试图逐张解码并计算 SHA-256。所有图像为 2048 × 1024 RGB，67,448 个文件哈希互异。22,485 个整房轮廓与先前分区统计的参考轮廓逐一对齐，最大对称差面积占并集面积低于 1e-12。重新读取五种模式和三份划分，15 种组合均能加载原图。0528 一层的 55 个机位、抽中 18 个机位及位姿与上次归档相同。

下方只读核验检查样本字段、楼层和房间对应关系、抽图、完整房间真值、全部符号链接及清单指纹。它不重新计算每张 JPEG 的内容哈希。原图发生变化时，需重新核对全景表中的 SHA-256 或重建底表。

在项目根目录的 `bi_layout` 环境运行。首次整理复用 `data/ZInD-FloorSet-v1/train_20261021` 的训练解码记录，为验证和测试新建 `val_test_20261216`。原始上游划分文件为 `../zind/zind_partition.json`。新建其他版本时使用空的新路径。以下第一条只读核验，第二条在两份 FloorSet 齐全时重建一份副本。

```bash
python -m tools.build_layout_floors --verify-only
python -m tools.build_layout_floors --output data/PortalLayout-ZInD-v1-rebuild
```

缺少底层清单时可用 `python -m tools.build_zind_floor_dataset --root ../zind/data --partition ../zind/zind_partition.json --splits val test --workers 3 --house-workers 2 --output data/ZInD-FloorSet-v1/val_test_20261216` 生成验证及测试底表。训练底表使用同一命令的 `--splits train` 和独立输出路径。构建参数 `--train-store` 和 `--eval-store` 可重定向两份底表。
