"""Publish only observed values. Fixed denominators remain visible during inference."""
from html import escape
import collections
import csv
import os

from portallayout.evaluation.benchmark_statistics import ARMS, TIE


def table(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix(".%d.tmp" % os.getpid())
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

NAMES = {"A1": "PolyLayout 原版双图", "A2": "PolyLayout 变长双图", "A3": "PolyLayout 变长全量",
         "B1": "墙距融合双图", "B2": "墙距融合全量", "C1": "完整方案双图", "C2": "完整方案全量"}
COLORS = ["#697b89", "#b2732c", "#bd432e", "#839cdc", "#6656aa", "#229b99", "#005b54"]


def pct(value, diff=False):
    if value is None:
        return "—"
    value = 0. if abs(value) < .00005 else value
    return (("%+.2f" if diff else "%.2f") % (100 * value)) + ("" if diff else "%")


def fmt(n):
    return "—" if n is None else "%.2f" % n


def curves(out, lookup, dataset):
    labels = ["2", "3", "4", "5_8", "9plus"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="510" viewBox="0 0 1000 510">',
           '<rect width="100%" height="100%" fill="#f8fbfc"/>',
           '<g font-family="Noto Sans CJK SC, sans-serif" fill="#16373d" font-size="16">',
           '<text x="58" y="42" font-weight="bold" font-size="23">' +
           ('ZInD' if dataset == "zind" else "Stanford") + ' · 按房间可用机位数分组的平面 IoU</text>',
           '<text x="58" y="72">各组房间不同。双图组限制输入，全量组使用全部合格机位。空缺表示尚无有效评分。</text>']
    for val in range(0, 101, 20):
        y = 420 - 3.1 * val
        svg.append(f'<path stroke="#d5dedf" d="M100 {y}H737"/><text x="42" y="{y+6}">{val}%</text>')
    for i, label in enumerate(["2", "3", "4", "5–8", "≥9"]):
        svg.append(f'<text x="{115+i*150}" y="450" text-anchor="middle">{label}</text>')
    for j, arm in enumerate(ARMS):
        last = None
        for i, n in enumerate(labels):
            r = lookup.get((dataset, "room", "views_" + n, arm))
            if not r or r["iou2d"] is None:
                last = None
                continue
            x, y = 115 + i * 150, 420 - 310 * r["iou2d"]
            if last:
                dash = ' stroke-dasharray="7 4"' if arm in ("A1", "A2", "B1", "C1") else ""
                svg.append(f'<path fill="none" stroke="{COLORS[j]}" stroke-width="2.5"{dash} d="M{last}L{x} {y}"/>')
            svg.append(f'<circle cx="{x}" cy="{y}" r="4.5" fill="{COLORS[j]}"><title>' +
                       escape(f"{arm}  {pct(r['iou2d'])}  n={r['n_iou2d']}") + '</title></circle>')
            last = f"{x} {y}"
        y = 140 + 40*j
        svg.append(f'<circle cx="762" cy="{y}" r="5" fill="{COLORS[j]}"/>' +
                   f'<text x="775" y="{y+5}">{arm} {NAMES[arm]}</text>')
    svg.append('<text x="417" y="488" text-anchor="middle">房间可用机位数</text></g></svg>')
    (out / (dataset + "_views.svg")).write_text("\n".join(svg), encoding="utf-8")


def counterexamples(floors, rooms):
    by_floor = collections.defaultdict(dict)
    by_room = collections.defaultdict(dict)
    for row in floors:
        if row["draw"] <= 1 and row["iou2d"] is not None:
            by_floor[row["group"]][row["arm"]] = row
    for row in rooms:
        if row["draw"] <= 1 and row["iou2d"] is not None:
            by_room[row["group"], row["room"]][row["arm"]] = row
    records = []
    for kind, pairs in (("floor", by_floor), ("room", by_room)):
        for key, arms in pairs.items():
            for a, b in (("C2", "C1"), ("C2", "B2"), ("C2", "A3"), ("A3", "A2")):
                if a not in arms or b not in arms:
                    continue
                left, right = arms[a], arms[b]
                delta = left["iou2d"] - right["iou2d"]
                reasons = ["degraded"] if delta < -TIE else []
                if kind == "floor":
                    if (delta > TIE and None not in (left["room_iou"], right["room_iou"])
                            and left["room_iou"] < right["room_iou"] - TIE):
                        reasons.append("floor_up_room_down")
                    if left["overlap_m2"] > right["overlap_m2"] + TIE:
                        reasons.append("overlap_up")
                if reasons:
                    records.append(dict(dataset=left["dataset"], unit=kind, group=left["group"], room=left["room"],
                                        contrast=a + "-" + b, delta=delta, flags="|".join(reasons)))
    return sorted(records, key=lambda r: r["delta"])


def write_report(out, state, summary, differences, draws, floors, rooms):
    lookup = {(r["dataset"], r["unit"], r["subset"], r["arm"]): r for r in summary}
    curves(out, lookup, "zind")
    curves(out, lookup, "stanford")
    examples = counterexamples(floors, rooms)
    table(out / "counterexamples.csv", examples)
    done = state["done"] == state["total"]
    title = "全部推理任务已返回" if done else "阶段性结果"
    lines = [f'> 修改记录：{state["time"][:16].replace("T", " ")} CST - 根据已校验的预测更新统计。',
             "", "# PortalLayout 双数据集布局测试", "",
             f'**{title}**　完成 {state["done"]}/{state["total"]} 个任务，'
             f'失败 {state["failures"]} 个，已完成全部方法的输入清单 {state["complete_cases"]}/{state["cases"]} 份。'
             f'已执行 {state["replay_checks"]}/{state["replay_planned"]} 项历史复核，指标缺失 {state["replay_missing"]} 项，超出容差 {state["replay_mismatch"]} 项。',
             "", "[逐层与逐房轮廓](index.html) · [逐层](floors.csv) · [逐房](rooms.csv) · [每个种子](seeds.csv) · "
             "[任务耗时与显存](jobs.csv) · [回放](replay.csv) · [失败及反例](counterexamples.csv)", "",
             "主表仅展示对应组全部输入已有预测记录的方法。有效数为该指标可评分数，未返回的任务不参与平均。"
             "ZInD 整层比较共用单图轮廓，30 层仅一间房进入多视图求解，2 层完全使用共享单图轮廓。"
             "无图房保留在整层参考并集内，逐房评分缺失。各组有交集，不累加。",
             "", "## 主要比较", ""]
    for ds, unit, subset, expected, key, question in (
            ("zind", "floor", "all", 248, "C2-A3", "全量机位下，双方系统的整层差距"),
            ("zind", "floor", "all", 248, "C2-C1", "我方从每房最多两图改用全量后的变化"),
            ("zind", "floor", "all", 248, "A3-A2", "PolyLayout 变长适配从限制输入改用全量后的变化"),
            ("zind", "floor", "all", 248, "C2-B2", "全量下加入核验和自适应拓扑的变化"),
            ("zind", "floor", "strict", 14, "C1-A1", "严格每房双图下，双方系统的整层差距"),
            ("stanford", "room", "additional", 96, "C2-C1", "Stanford 新增机位房间的平面变化"),
            ("stanford", "room", "additional", 96, "C2-A3", "Stanford 新增机位房间的全量系统差距")):
        d = next(x for x in differences if (x["dataset"],x["unit"],x["subset"],x["contrast"],x["metric"])
                 == (ds,unit,subset,key,"iou2d"))
        a, b = key.split("-")
        if d["delta"] is None or d["evaluated"] != expected:
            lines.append(f'- {question}（{key}）尚未完成有效比较，已配对返回 {d["evaluated"]}/{expected}。')
            continue
        else:
            result = f'{pct(d["delta"], True)} 个百分点，改善 {d["wins"]}、持平 {d["ties"]}、退化 {d["losses"]}'
            if ds == "zind":
                left, right = (lookup[ds,unit,subset,arm] for arm in (a,b))
                covered = left["n_iou2d"] >= right["n_iou2d"] and left["predicted"] >= right["predicted"]
                result += "。达到稳定提升判据" if covered and d["low"] is not None and d["low"] > 0 else "。未达到稳定提升判据"
        lines.append(f"- {question}（{key}）为 {result}。")
    if state.get("recovered"):
        records = state["recovered"]
        names = "、".join(j["case"] for j in records)
        lines.extend(["", "### 显存不足后的补测", "",
                      f"{names} 首次在边缘优化时显存不足。保留原错误，用相同输入、权重、随机种子和求解器补测。"
                      f"对中间矩阵原地加权 {sum(j['inplace'] for j in records)} 次，"
                      f"按参数行分块 {sum(j['tiled'] for j in records)} 次。分块保留全部观测，可能影响浮点舍入。"
                      "补测已纳入主表，来源指纹见 [任务表](jobs.csv)。"])
        omitted = {r["case"][5:].rsplit("/", 1)[0] for r in records if r["case"].startswith("zind/")}
        if omitted and done:
            pairs = collections.defaultdict(dict)
            for row in floors:
                if row["group"] not in omitted and row["arm"] in ("C2", "A3"):
                    pairs[row["group"]][row["arm"]] = row["iou2d"]
            gaps = [p["C2"] - p["A3"] for p in pairs.values()
                    if p.get("C2") is not None and p.get("A3") is not None]
            if gaps:
                lines.append(f"去除涉及补测的楼层后，另 {len(gaps)} 层全量配对差（C2−A3）"
                             f"为 {pct(sum(gaps) / len(gaps), True)} 个百分点。")
    lines.extend(["", "## 整层与逐房精度", ""])
    groups = [
        ("zind", "floor", "all", 248, "ZInD 全部米制多房楼层"),
        ("zind", "floor", "covered", 155, "ZInD 每间房均有机位"),
        ("zind", "floor", "strict", 14, "ZInD 严格每房双图"),
        ("zind", "floor", "joint216", 216, "ZInD 至少两间多机位房的楼层"),
        ("zind", "floor", "unchanged", 11, "ZInD 未增加机位的楼层"),
        ("zind", "floor", "additional", 237, "ZInD 本层至少一间房增加机位"),
        ("zind", "room", "all", 1925, "ZInD 全部房间"),
        ("zind", "room", "paired987", 987, "ZInD 216 层的可配对房间"),
        ("zind", "room", "additional", 572, "ZInD 增加机位的房间"),
        ("stanford", "room", "all", 160, "Stanford 官方标注空间"),
        ("stanford", "room", "additional", 96, "Stanford 增加机位的空间"),
        ("stanford", "room", "unchanged", 64, "Stanford 输入未变的空间")]
    for dataset, unit, subset, n, label in groups:
        floor = unit == "floor"
        lines.extend([f"### {label}（{n}）", "",
                      "| 方法 | 有效数 | 平面 IoU | " + ("层内房均 | 重复 m²" if floor else "3D IoU（有效数） | 净高误差 m") +
                      " | 漏估 m² | 多估 m² |", "|---|---:|---:|---:|---:|---:|---:|"])
        for arm in ARMS:
            r = lookup.get((dataset, unit, subset, arm))
            if r is None or r["evaluated"] < n:
                lines.append(f'| {arm} {NAMES[arm]} | 已返回 {r["evaluated"] if r else 0}/{n} | — | — | — | — | — |')
                continue
            extra = (pct(r["room_iou"]) + " | " + fmt(r["overlap_m2"]) if floor else
                     pct(r["iou3d"]) + "（%s）" % r["n_iou3d"] + " | " + fmt(r["height_error_m"]))
            lines.append(f'| {arm} {NAMES[arm]} | {r["n_iou2d"]}/{n} | {pct(r["iou2d"])} | {extra} | '
                         f'{fmt(r["missing_m2"])} | {fmt(r["excess_m2"])} |')
        lines.extend(["", "| 配对差值 | 共同有效 | 平面 IoU 差（百分点） | " +
                      ("住宅重采样 95% 区间" if dataset == "zind" else "逐次剔除一个分区后的范围") +
                      " | 胜 / 平 / 负 |", "|---|---:|---:|---:|---:|"])
        for d in differences:
            if (d["dataset"], d["unit"], d["subset"], d["metric"]) != (dataset, unit, subset, "iou2d"):
                continue
            if not d["valid"] or any(lookup[dataset, unit, subset, a]["evaluated"] < n for a in ARMS
                                     if a in d["contrast"]):
                continue
            lo, hi = (d["low"], d["high"]) if dataset == "zind" else (d["omit_min"], d["omit_max"])
            lines.append(f'| {d["contrast"]} | {d["valid"]}/{n} | {pct(d["delta"], True)} | '
                         f'{pct(lo, True)} 到 {pct(hi, True)} | {d["wins"]} / {d["ties"]} / {d["losses"]} |')
        lines.append("")
    example = {r["arm"]: r for r in floors if r["group"] == "0528/floor_01" and r["draw"] <= 1}
    lines.extend(["## 0528 一层的输入与求解对照", "",
                  "[八幅平面图](plans/0528_floor_01.svg) · 9 房，历史诊断样本。图示用种子 123，表格为三种子算术平均或单次 PolyLayout。",
                  "", "| 方法 | 实际全景 | 整层 IoU | 逐房 IoU | 漏估 m² | 多估 m² | 重复 m² |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for arm in ARMS:
        if arm not in example:
            continue
        r = example[arm]
        lines.append(f'| {arm} {NAMES[arm]} | {r["inputs"]} | {pct(r["iou2d"])} | {pct(r["room_iou"])} | '
                     f'{fmt(r["missing_m2"])} | {fmt(r["excess_m2"])} | {fmt(r["overlap_m2"])} |')
    if all(example.get(a, {}).get("iou2d") is not None for a in ("A1", "A2")):
        shift = example["A2"]["iou2d"] - example["A1"]["iou2d"]
        lines.extend(["", f"同一批 18 张全景，变长适配相对原版改变了 {pct(shift, True)} 个百分点。"
                      "加图比较固定使用 A3 减 A2，单列这个实现差异。"])
    lines.extend(["", "## 14 层的抽样稳定性", "", "种子 1 沿用固定清单。表内为 14 层等权整层 IoU，差值和标准差以百分点计。",
                  "", "| 方法 | 抽样 1 | 抽样 2 | 抽样 3 | 抽样 4 | 抽样 5 | 平均 | 标准差 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for d in draws:
        vals = [pct(d[k], "-" in d["arm"]) for k in ("draw_1", "draw_2", "draw_3", "draw_4", "draw_5", "mean")]
        lines.append("| " + " | ".join([d["arm"], *vals, fmt(None if d["std"] is None else 100*d["std"])]) + " |")
    lines.extend(["", "## 需要复查的样本", "",
                  "按整层或逐房平面 IoU 降幅排序。每项列出最多三个降幅最大的样本，完整清单见 [反例表](counterexamples.csv)。", ""])
    for dataset, kind, label in (("zind", "floor", "ZInD 整层"), ("zind", "room", "ZInD 逐房"),
                                 ("stanford", "room", "Stanford 逐房")):
        for pair in ("C2-C1", "C2-B2", "A3-A2", "C2-A3"):
            if any(lookup[dataset, kind, "all", k]["iou2d"] is None for k in pair.split("-")):
                continue
            subset = [r for r in examples if (r["dataset"], r["unit"], r["contrast"]) == (dataset, kind, pair)]
            degraded = [r for r in subset if "degraded" in r["flags"]]
            names = []
            for r in degraded[:3]:
                g = r["group"]
                link = f'[{g}](plans/{g.replace("/", "_")}.svg)' if dataset == "zind" else ""
                names.append(f'{link} {r["room"]}（{pct(r["delta"], True)} 个百分点）'.strip())
            text = f'- {label} {pair} 有 {len(degraded)} 个样本退化。'
            if kind == "floor":
                count = sum("floor_up_room_down" in r["flags"] for r in subset)
                text += f'另有 {count} 层整层提高但层内房均下降。'
            lines.append(text + "、".join(names))
    lines.extend(["", "## 机位数与误差分析", "", "![ZInD](zind_views.svg)", "", "![Stanford](stanford_views.svg)", "",
                  "[分组汇总](summary.csv) · [配对差及区间](differences.csv) · [抽样统计](draws.csv)", "",
                  "## 评测条件", "",
                  "- 使用给定米制位姿和房间归属。ZInD 使用相机高度，Stanford 我方固定使用 ZInD 训练高度先验 1.436695 m。"
                  "Stanford 全量输入按标注框筛选，七个分区分别联合求解，仅报告逐房指标。",
                  "- A1 在 ZInD 仅对多机位房调用原版双图，Stanford 复用原版逻辑的整区流式结果。A2 和 A3 使用同一变长联合实现。主对照以 C2 减 A3 衡量全量系统差异，"
                  "以 C2 减 C1 和 A3 减 A2 衡量加图效果。共享朝向与随机采样序列可使未加图的房间发生变化。",
                  "- ZInD 遵循历史清单顺序。445 间只有两机位的房间中有 226 间在两份清单中的顺序不同，"
                  "11 个未增图楼层有 6 个存在顺序变化。加图差值包含排序与配套求解的影响。"
                  "详见 [输入变动](input_audit.csv)。Stanford 固定官方双图顺序，在其后追加额外机位。",
                  "- 我方按样本先平均三个冻结种子。ZInD 按层或按房等权，使用 5,000 次住宅聚类重采样。"
                  "Stanford 分区剔除范围只表征敏感度。样本曾用于历史诊断。差值绝对值不超过 10⁻⁶ 计为持平，均值保留原始差。",
                  "- 已覆盖且配对差为正、95% 区间下界大于零、有效覆盖率没有下降时，才认定 ZInD 对应主指标稳定提高。"
                  "对照表各自的有效数可能不同，比较以配对表为准。",
                  "- jobs.csv 记录每次任务的墙钟时间和峰值显存，融合与核验同次完成，归档回放不计耗时。前端缓存命中率会影响耗时。",
                  ""])
    path = out / "结果.md"
    if path.exists():
        history = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("> 修改记录：")]
        older = [line for line in history if line != lines[0]]
        if older:
            lines.extend(["", "<details><summary>历史修改记录</summary>", "", *older, "", "</details>", ""])
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(path)
