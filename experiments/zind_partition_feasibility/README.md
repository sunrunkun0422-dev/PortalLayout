> 修改记录：2026-12-16 20:51 CST - 区分随版本发布的证据和需在本地准备的文件。

# ZInD 复杂房间分区可行性（Phase 0）

从项目根目录运行以下命令。默认两个 CPU worker。原始住宅来自 `data/ZInD`，官方住宅划分来自同目录的 `zind_partition.json`。不需要模型权重。使用 bi_layout 环境中的 NumPy、Shapely 1.8、Pillow、Matplotlib、pandas、SciPy 和 PyYAML。

```bash
OPENBLAS_NUM_THREADS=1 conda run --no-capture-output -n bi_layout python -u experiments/zind_partition_feasibility/run_all.py --resume
```

可分阶段运行 `--stage preflight`、`--stage abcd`、`--stage ef`、`--stage report`。`--workers 6` 可覆盖默认并行度。`--resume` 按住宅复用已完成的数据。解析缓存键包括标注 SHA-256、划分标签、图像路径／大小／mtime、配置及解析代码指纹。可见性缓存还检查几何与采样代码。每户结果原子替换，命令、环境和数据异常记录在 `outputs/logs/`。更改图像时请保留真实修改时间，若手工保留了旧时间可省略 `--resume` 重算。聚合阶段会由缓存重新生成表格和清单。

```bash
conda run -n bi_layout python -m pytest -q experiments/zind_partition_feasibility/tests
```

## 结果入口

- 完整中文报告（本地 `outputs/report.md`）；A–D 首批统计（本地 `outputs/abcd.md`）。
- [条件与独立房间／住宅／楼层数](outputs/statistics/eligibility.csv)、[两侧机位矩阵](outputs/statistics/d2_matrix.csv)、[可组成的去重 2+2 集合数](outputs/statistics/condition_2plus2_combinations.csv)。
- [各策略配对收益](outputs/statistics/sampling_gains.csv)、[两侧均能抽两张的四机位对照](outputs/statistics/s3_four_station_gains.csv)、[联合条件](outputs/statistics/joint.csv)、[曼哈顿统计](outputs/statistics/manhattan_summary.csv)。
- 可检查的实际案例（本地 `outputs/cases/index.md`）、主要统计图（本地 `outputs/figures/`）、原始输入预检（本地 `outputs/preflight/checks.json`）、全量输出验收（本地 `outputs/logs/validation.json`）。

## 统计口径

住宅／楼层／完整房间是复合主键。楼层下所有完整房间均进入基础分母。原始子区范围使用 `layout_raw`，合并整房使用 `layout_complete`，机位专属派生可见范围使用 `layout_visible`。Primary 用于人工建模，Secondary 位于已有布局中；两类都逐字段核验。共识轮廓优先取有效 Primary，再按 ID 确定参考；其他有效轮廓相对该参考低于阈值时记冲突。面积、角点和周长以外环计。内部独立轮廓另存。`is_inside` 、室内几何核验、有效位姿和图像解码是不同的属性。

复用项目的 ZInD 原生平面变换。原点映射到相机中心，角度单位为度，正向逆时针。具有有效米制比例的房间以米存储 XY，其余以原生楼层单位存储且 `xy_unit=floor_coordinate`。每个机位的 `camera_height` 是原始归一化高度，原始 `transform` 用楼层原生单位。WDO 三元组的前两点是水平端点，第三项为原始垂直范围。仅 raw Opening 用于连接子区。Door 和 Window 单独存储；标注无法确定门的开闭或真实 RGB 遮挡。[官方标注说明](https://github.com/zillow/zind/blob/main/data_organization.md)

同侧归并要求与组内全部线段均满足阈值，且来自不同机位；存在多个可能组时标为歧义。跨侧配对需要边界支持、相对内法向以及唯一互为候选。同侧数量、配对实体数、未配对侧和原始观察数均保留。连接图的桥是相对于已验证标注边的桥。区域间未知连接仍是未知。多条边共同分隔的候选以连通二分枚举，环路和平行边可复核。有效分界还需面积、整房并集及重叠比例合格。同一组两侧参数必须来自同一分界。恰有两个原始子区是主要 2+2／3+2 口径。D2 保留零机位和完整尾部矩阵。S6 同时给出全体和多子区两种分母。

每条合法分界上的 2+2 组合是两侧二项组合的乘积；多分界先对四机位 ID 集合去重再汇总。S7 要求同一分界的两侧分别能解码至少两张不同中心图像，其他未选机位的错误单列。曼哈顿角以 90° 为周期，搜索墙角方向及方向容差区间端点，按真实边长计满足比例；M1 要求同一个候选方向使每个子区单独过线。另存长度加权四倍角平均方向供描述与跨区方向差计算。

## GT 可见性与采样

- 官方轨道只用有有效可见标注的机位。ray 轨道使用相机到整房外环的二维最近射线交点；ray_internal 只在存在内部轮廓时额外将这些轮廓作为平面遮挡。三套机位覆盖分别保存。单机位覆盖可使用有效位姿而无可读 RGB，实际采样池要求图像可解码。房间内四种方法使用相同池。两个原始子区的策略对照要求有效单开口；更多子区允许已验证的联合分界，至少一个有效分界的两侧有可用机位。
- 面积为可见并集与 G 交集占 G 面积比例；真实外墙采用完整外环可见区间并集，真实角点使用简化后唯一顶点。边界接触使用房间对角线的百万分之一作为数值容差。最差子区为联合可见范围在各子区内的面积占比最小值。多边形细分用对角线的一亿分之一对齐近重合节点，并验证单机位覆盖与直接求交一致；失败会退回直接布尔运算。所有结果为二维 GT 量。
- 随机采样等概率选择不同机位。FPS 等权遍历起点，等距按候选 ID。开口引导按子区剩余容量逐轮均衡分配，同轮名额不足时均匀选择区域；区域内均匀抽取。总组合不超过 2,000 时穷举，否则固定种子取 512 次。近似 Oracle 取三种方法实际搜索到的联合候选中面积最高者，同分按 ID 稳定决定。
- 策略收益以房间内期望的配对差计算。四机位 GT 互补性取每个 2+2 组合的联合覆盖减去两侧各自双机覆盖较高者，再求期望。变化阈值的单位为百分点。`N=K` 房间纳入互补性与可重建样本统计，采样策略的主要收益比较使用 `N>K`。聚类 Bootstrap 等概率重抽住宅并保留其全部房间，估计房间等权的均值差。
- 图中用独立固定种子按照各方法的组合概率抽取一组机位，报告该组合的实测覆盖。类型标签按房间内的策略期望差确定，因此个别展示组合的差值可以与标签方向不同。缺少已验证分界时保留完整 GT 和可实现的随机展示，标注引导采样不可用。绘图区域、相机 ID 和尺度四幅一致。

## 后续读取

`outputs/manifests/all_rooms.jsonl` 每行包含可直接使用的整房几何、子区、候选位姿、图像相对住宅路径、原始与共享 Opening、图、切分、判定依据、异常、各轨道与各预算的逐房采样结果。`room_index.jsonl` 和各条件清单用字节偏移、长度和房间主键定位相同行；无需遍历原始 ZInD。下面的例子读取一间满足双侧至少两个有效机位的房间。

```python
import json
from pathlib import Path

base = Path("experiments/zind_partition_feasibility/outputs/manifests")
with (base / "two_per_side.jsonl").open() as index:
    ref = json.loads(next(index))
with (base / "all_rooms.jsonl").open("rb") as rooms:
    rooms.seek(ref["offset"])
    room = json.loads(rooms.read(ref["length"]))
assert room["uid"] == ref["uid"]
```

`complement.jsonl` 收录官方 2+2 可见性中任一指标新增至少一个百分点的房间，每条保存三项连续值；其他阈值可直接从数值筛选。S1 区分无几何支持、未配对及无法单边切分；详细的候选图在完整房间记录中。形状内缩产生的多个显著分量作为窄颈／多翼代理，只用于几何描述。历史训练预筛使用图片路径存在和绝对端点距离，不同于本次区域与拓扑验证。已查看的车库只作回归样本。
