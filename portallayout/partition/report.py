"""Post-freeze report. Household bootstrap resamples rooms after seed averaging."""
from collections import Counter
from pathlib import Path

import numpy as np

from portallayout.continuation.inputs import SEEDS, digest, read, save
from portallayout.continuation.reporting import paired, seed_means, summarize
from portallayout.partition.data import rooms


MODE = {"all": "全部有效机位", "four": "固定四机位"}
STRATA = {"complex_test": "复杂房", "simple_test": "普通房",
          "target_test": "无开口记录复杂房", "without_1404": "去除指定房间后",
          "source_test": "隐藏分区标注双区房"}
SENSITIVE = "1404/floor_02/complete_room_04"
CASES = ["0528/floor_01/complete_room_" + n for n in ("01", "03", "07", "08")]
PARTS = ("geometry", "visual", "boundary", "implicit", "joint", "direct", "weak", "shifted")
GATES = ("joint_gate", "direct_gate", "weak_gate")
ORACLES = ("oracle_camera", "oracle_cut")
FLOOR = ("whole", "direct_gate", "weak_gate")
RAYS = ("iou", "extreme", "retention")
NUMBERS = ("miou", "camera", "exact", "endpoint_m", "joint", "balanced", "camera_only")
LIMITS = dict(miou=.8, camera=.9, exact=.8, endpoint_m=.30, joint=.60)
REASONS = {
    "calibration_infeasible": "校准不可行",
    "below_threshold": "未超过收益阈值",
    "missing_gain": "收益未知",
    "empty_region": "预测分区为空",
    "insufficient_distinct_centers": "分组后独立机位不足",
    "camera_outside": "机位落在局部轮廓外",
    "invalid_endpoints": "端点无效",
    "degenerate_segment": "分界过短",
    "unobserved_segment": "分界不可见",
    "local_fit_failed": "局部拟合失败",
    "invalid_union": "合并后轮廓无效",
    "invalid_local_polygon": "局部轮廓无效",
}
LABEL = {
    "whole": "自适应整房拟合",
    "matched": "自适应整房拟合＋等求解预算搜索",
    "distance": "整房融合＋按机位距离分组",
    "geometry": "整房融合＋几何分割",
    "visual": "整房融合＋视觉与开口分割",
    "boundary": "整房融合＋视觉与开口分割＋分界监督",
    "implicit": "整房融合＋联合分割＋移除显式开口概率",
    "joint": "整房融合＋联合分割",
    "shifted": "整房融合＋联合分割＋错位开口概率",
    "refusion": "整房融合＋联合分割＋分组重新融合",
    "direct": "整房融合＋联合分割＋源域续训",
    "weak": "整房融合＋联合分割＋目标域外轮廓弱监督",
    "joint_gate": "整房融合＋联合分割＋收益门控",
    "direct_gate": "整房融合＋联合分割＋源域续训＋收益门控",
    "weak_gate": "整房融合＋联合分割＋目标域外轮廓弱监督＋收益门控",
    "oracle_camera": "整房融合＋真值机位分组（诊断）",
    "oracle_cut": "整房融合＋真值机位及分界（诊断）",
}


def _count(records, key):
    return sum(int(row.get(key) or 0) for row in records)


def _routes(records, uids, name):
    """A split decision has a room x seed denominator, distinct from a score."""
    items = [run.get(u, {}).get("methods", {}).get(name) or {} for run in records for u in uids]
    reasons = Counter(str(r.get("reason") or "unspecified") for r in items
                      if r.get("applied") is False)
    return dict(total=len(items), applied=_count(items, "applied"), reasons=dict(reasons),
                unknown=sum(r.get("applied") is None for r in items),
                missing_iou=sum(r.get("iou") is None for r in items))


def _records(runs, ids, field, name, keys):
    flat = []
    for run in runs:
        values = {}
        for uid in ids:
            entry = run.get(uid) or {}
            record = (entry.get(field, {}) if field else entry).get(name) or {}
            values[uid] = {k: record.get(k) for k in keys}
        flat.append(values)
    return seed_means(flat, keys)


def _compare(means, ids, ref, candidate, key="iou"):
    result = paired(means[ref], means[candidate], ids, key, repeats=5000)
    result["missing"] = [u for u in ids if means[ref][u][key] is None
                         or means[candidate][u][key] is None]
    return result


def _partition(runs, ids):
    scores = {}
    by_method = {}
    for name in PARTS:
        values = _records(runs, ids, "partitions", name, NUMBERS)
        by_method[name] = values
        metrics = summarize({name: values}, ids, NUMBERS)[name]
        endpoint = [row["endpoint_m"] for row in values.values() if row["endpoint_m"] is not None]
        metrics["endpoint_m"]["median"] = float(np.median(endpoint)) if endpoint else None
        for key, target in LIMITS.items():
            row = metrics[key]
            measured = row["median"] if key == "endpoint_m" else row["mean"]
            row["target"] = target
            row["passed"] = (None if row["n"] != len(ids) or measured is None else
                             measured <= target if key == "endpoint_m" else measured >= target)
        # A real abstention counts as a nonhit. Absent predictions stay unknown.
        gate = name + "_gate"
        if gate in GATES:
            hits = []
            for uid in ids:
                trials = []
                for run in runs:
                    row = run.get(uid, {})
                    p = (row.get("partitions", {}).get(name) or {}).get("joint")
                    use = (row.get("methods", {}).get(gate) or {}).get("applied")
                    if p is not None and use is not None:
                        trials.append(float(p) if use else 0.)
                if len(trials) == len(runs):
                    hits.append(float(np.mean(trials)))
            metrics["gated_joint"] = dict(n=len(hits), mean=float(np.mean(hits)) if hits else None)
        scores[name] = metrics
    for reference, method in (("implicit", "joint"), ("shifted", "joint"), ("direct", "weak")):
        scores[method]["vs_" + reference] = {
            k: _compare(by_method, ids, reference, method, k)
            for k in ("miou", "camera", "exact", "joint")}
    return scores


def _room_report(runs, manifest):
    universe = manifest["test"]
    source = manifest["source_test"]
    scores = {m: _records(runs, universe, "methods", m, RAYS) for m in LABEL}
    results = {}
    for group in STRATA:
        ids = ([u for u in manifest["target_test"] if u != SENSITIVE]
               if group == "without_1404" else manifest[group])
        subset = {k: v for k, v in scores.items() if group == "source_test" or k not in ORACLES}
        summary = summarize(subset, ids, RAYS)
        for name, row in summary.items():
            row["routes"] = _routes(runs, ids, name)
            for ref in ("whole", "matched"):
                if ref != name:
                    row["vs_" + ref] = _compare(scores, ids, ref, name)
            if name in GATES:
                for key in ("extreme", "retention"):
                    row[key]["vs_whole"] = _compare(scores, ids, "whole", name, key)
        comparisons = {}
        for ref, name in (("implicit", "joint"), ("shifted", "joint"), ("visual", "boundary"),
                          ("boundary", "joint"), ("joint", "refusion"), ("direct", "weak"),
                          ("direct_gate", "weak_gate")):
            comparisons[name + "_vs_" + ref] = _compare(scores, ids, ref, name)
        results[group] = dict(n=len(ids), houses=len({u.split("/")[0] for u in ids}),
                              summary=summary, contrasts=comparisons)
    cases = {}
    for uid in sorted(set(manifest["target_test"] + CASES) & set(universe)):
        cases[uid] = {}
        for name in ("whole", "matched", "direct", "weak", *GATES):
            cases[uid][name] = dict(scores[name][uid], routes=_routes(runs, [uid], name))
    return dict(groups=results, partitions=_partition(runs, source), cases=cases)


def _floor_report(runs):
    ids = sorted(set().union(*(run.keys() for run in runs)))
    keys = ("floor_iou", "overlap")
    vals = {name: _records(runs, ids, "", name, keys) for name in FLOOR}
    summary = summarize(vals, ids, keys)
    for name, row in summary.items():
        row["coverage"] = {}
        for seed, run in zip(SEEDS, runs):
            records = [(entry.get(name) or {}) for entry in run.values()]
            observed = [r for r in records if r.get("present") is not None and r.get("rooms") is not None]
            present, count = _count(observed, "present"), _count(observed, "rooms")
            if not 0 <= present <= count:
                raise ValueError("Invalid floor room coverage")
            row["coverage"][str(seed)] = dict(known_floors=len(observed), total_floors=len(ids),
                                              present=present, rooms=count, missing=count - present)
        if name != "whole":
            for key in keys:
                row[key]["vs_whole"] = _compare(vals, ids, "whole", name, key)
    return dict(n=len(ids), houses=len({u.split("/")[0] for u in ids}), summary=summary,
                case_0528={k: v.get("0528/floor_01") for k, v in vals.items()})


def _val(x, scale=100., decimals=2):
    return "N/A" if x is None else f"{x * scale:.{decimals}f}"


def _measurement(entry, key="mean", scale=100.):
    return _val(entry.get(key), scale, 3 if scale == 1. else 2) + f"（{entry['n']}）"


def _delta(row, scale=100.):
    if not row:
        return "—"
    ci = row["ci95"]
    interval = f"[{_val(ci[0], scale)}, {_val(ci[1], scale)}]" if ci else "[N/A]"
    return f"{_val(row['delta'], scale)} {interval}（{row['n']}/{row['total']}，{row['houses']} 户）"


def _effect_gate(group, name):
    row = group["summary"][name]["vs_matched"]
    if row["n"] != group["n"] or not row["ci95"]:
        return "证据不足"
    return "达到" if row["delta"] >= .005 and row["ci95"][0] > 0 else "未达到"


def _room_text(results, n_source):
    lines = ["收益门控  |  训练住宅五折交叉预测，独立住宅校准，三种联合分割方案共用同一门控"]
    for seed, gate in results["gates"].items():
        model = gate.get("model", {})
        rule = gate.get("calibration", {})
        status = rule.get("status", "N/A")
        lines.append(f"  种子 {seed}  折外有效 {model.get('n', 'N/A')}/{model.get('total', 'N/A')} 间，"
                     f"校准 {rule.get('rows', 'N/A')} 间，状态 {REASONS.get(status, status)}，"
                     f"收益阈值 {_val(rule.get('threshold'))} 个百分点")
    lines.extend(["",
        "隐藏分区真值的双区房  |  共 %d 间" % n_source,
        "目标为分区 mIoU ≥80%，机位准确率 ≥90%，全组正确率 ≥80%，"
        "端点误差中位数 ≤0.30 m，联合成功率 ≥60%。",
        "同一房间先按掩码交并比选取区域对应，再判断机位是否正确。"
        "端点误差取最优端点顺序下较大的距离。",
        "联合成功要求两侧各至少两个机位、分组全对且端点误差不超过 0.25 m。"
        "门控后联合成功率将拒绝拆分计为未命中。",
        "方法\t分区 mIoU\t机位准确率\t全组正确率\t端点中位数 m\t联合成功率\t门控后联合成功率\t达标项数",
    ])
    for name, metrics in results["partitions"].items():
        selected = [metrics[k] for k in LIMITS]
        passed = sum(v["passed"] is True for v in selected)
        known = sum(v["passed"] is not None for v in selected)
        cells = [_measurement(metrics[k], "median", 1.) if k == "endpoint_m" else _measurement(metrics[k])
                 for k in LIMITS]
        gated = _measurement(metrics["gated_joint"]) if "gated_joint" in metrics else "—"
        lines.append("\t".join([LABEL[name], *cells, gated, f"{passed}/5（可核验 {known}）"]))
        for ref in ("implicit", "shifted", "direct"):
            comp = metrics.get("vs_" + ref)
            if comp:
                lines.append(f"  相对{LABEL[ref]}，分区 mIoU 变化 {_delta(comp['miou'])}，"
                             f"联合成功率变化 {_delta(comp['joint'])}")
    for group, data in results["groups"].items():
        lines.extend(["", f"{STRATA[group]}  |  {data['n']} 间，{data['houses']} 户",
                      "方法\t布局 IoU\t极端延伸率\t远墙保留率\t采用拆分/决策总数\t决策未知\t"
                      "相对整房的变化及区间\t相对等求解预算整房的变化及区间"])
        for name, row in data["summary"].items():
            use = row["routes"]
            split = name not in ("whole", "matched")
            route = f"{use['applied']}/{use['total']}" if split else "—"
            lines.append("\t".join([LABEL[name], *[_measurement(row[k]) for k in RAYS], route,
                                   str(use["unknown"]) if split else "—", _delta(row.get("vs_whole")),
                                   _delta(row.get("vs_matched"))]))
        if group == "complex_test":
            lines.append("相对等求解预算整房提高至少 0.50 个百分点且区间下限为正，按完整覆盖判断")
            for name in GATES:
                lines.append(f"  {LABEL[name]}  {_effect_gate(data, name)}")
        for name in GATES:
            row = data["summary"][name]
            reasons = row["routes"]["reasons"]
            counts = "，".join(f"{REASONS.get(k, k)} {v}" for k, v in sorted(reasons.items())) or "无"
            lines.append(f"  {LABEL[name]}  未拆分原因  {counts}")
            lines.append("    相对整房的极端延伸率变化 " + _delta(row["extreme"]["vs_whole"])
                         + "，远墙保留率变化 " + _delta(row["retention"]["vs_whole"]))
        lines.append("消融比较  |  前项减后项，单位为百分点")
        for key, pair in data["contrasts"].items():
            first, second = key.split("_vs_")
            lines.append(f"  {LABEL[first]} － {LABEL[second]}  {_delta(pair)}")
    return lines


def _text(report, manifest):
    lines = [
        "开口监督迁移与复杂房间分割实验",
        "使用已知房间归属、机位和尺度。仅比较新分割模块的迁移，冻结前端可能接触过目标域训练住宅。",
        "联合分割同时学习双区掩码、有限分界与机位归属。源域续训与目标域弱监督使用相同更新预算。"
        "目标域只使用外轮廓，不将缺失开口标注当作负样本。",
        "两种机位预算分别报告。已知真值机位或分界的方案仅在有标注双区房上诊断。"
        "隐去显式开口概率后，视觉特征仍可能包含开口信息。",
        "布局指标含未拆分时的整房回退。采用拆分按房间×种子计数，未观察到的指标保留为 N/A。"
        "无开口记录房只能验证外轮廓，不推断真实内部分界。",
        "极端延伸率统计拟合后超过真实深度 2 m 的有效射线比例。远墙保留率统计远墙射线中"
        "拟合深度偏差不超过 0.25 m 的比例。两项均先逐房计算。",
        "每房先对三个种子取均值，缺少任一种子时该房该项不计入均值。"
        "端点中位数对逐房种子均值取中位数。比例单位为 %，括号为有效房数。",
        "差值按共同覆盖逐房配对，以住宅为簇自助重采样 5000 次，报告百分点及 95% 区间，"
        "括号为配对数/总数及住宅数。未做多重比较校正。",
        "整房对照额外求解两次，拆分方案最多额外求解两个局部房间。候选提前失败可能少用预算，实际耗时可能不同。"
        "组间可共享住宅，分层结果不可相加。敏感性仅移除 " + SENSITIVE + "。",
        "相同预算下，以本次重跑的整房结果为对照。预设目标仅用于核验，不据此重新选模型。",
        "复杂房布局 IoU 目标为全机位 91.50%、四机位 86.50%，全机位无开口记录房 91.00%。"
        "普通房相对整房下降不超过 0.50 个百分点，极端延伸率目标 3.50%。",
        "整层 IoU 目标 89.50%，平均重叠面积目标 1.80 平方米。",
    ]
    for mode, title in MODE.items():
        lines.extend(["", "━" * 46, title, ""])
        lines.extend(_room_text(report[mode], len(manifest["source_test"])))
    floors = report["floors"]
    lines.extend(["", f"整层重建  |  全部有效机位，{floors['n']} 层，{floors['houses']} 户",
                  "整层 IoU 使用整层真值并集，缺失的房间保留在真值中。单机位房沿用固定预测。"
                  "重叠面积为逐房面积之和减去并集面积，漏房也可能降低重叠面积，需结合覆盖数判断。",
                  "方法\t整层 IoU（有效层数）\t重叠面积 m²（有效层数）\t整层 IoU 变化\t重叠面积变化 m²"])
    for name, row in floors["summary"].items():
        lines.append("\t".join([LABEL[name], _measurement(row["floor_iou"]), _measurement(row["overlap"], "mean", 1.),
                               _delta(row["floor_iou"].get("vs_whole")),
                               _delta(row["overlap"].get("vs_whole"), 1.)]))
        for seed, r in row["coverage"].items():
            lines.append(f"  种子 {seed}  有房间覆盖记录 {r['known_floors']}/{r['total_floors']} 层，"
                         f"恢复 {r['present']}/{r['rooms']} 间，缺失 {r['missing']} 间")
        case = floors["case_0528"][name]
        if case:
            lines.append(f"  0528 第一层  IoU {_val(case['floor_iou'])}%，重叠面积 {_val(case['overlap'], 1.)} m²")
    return "\n".join(lines) + "\n"


def _cases_text(report, manifest):
    names = ("whole", "matched", "direct", "weak", "joint_gate", "direct_gate", "weak_gate")
    text = ["逐房布局 IoU 使用三个种子的完整均值，单位为 %。括号为采用拆分的次数/种子总数。"]
    for mode, label in MODE.items():
        text.extend(["", label, "\t".join(["组别", "房间", *[LABEL[n] for n in names]])])
        for uid, row in report[mode]["cases"].items():
            cells = []
            for name in names:
                r = row[name]["routes"]
                info = (f"（{r['applied']}/{r['total']}，未知 {r['unknown']}）"
                        if name not in ("whole", "matched") else "")
                cells.append(_val(row[name]["iou"]) + info)
            text.append("\t".join(["无开口记录房" if uid in manifest["target_test"] else "原案例",
                                   uid, *cells]))
    return "\n".join(text) + "\n"


def _canvas(width, height):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.font_manager import FontProperties
    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font = FontProperties(fname=str(font_path)) if font_path.is_file() else FontProperties(
        family=["Noto Sans CJK SC", "Microsoft YaHei", "sans-serif"])
    fig = Figure(figsize=(width, height), facecolor="white")
    FigureCanvasAgg(fig)
    return fig, font


def _overlay(ax, path, pred, centers):
    """Plot the raw partition separately from any validity or gain decision."""
    from matplotlib.colors import ListedColormap
    if not path.is_file() or not pred:
        return False
    with np.load(path, allow_pickle=False) as data:
        mask, span = data["mask"], float(data["span"])
        x, y = data["origin"]
    if not np.isin(mask, [0, 1, 2]).all() or mask.ndim != 2:
        raise ValueError("Invalid mask " + str(path))
    ax.imshow(mask, origin="lower", extent=(x, x + span, y, y + span), vmin=0, vmax=2,
              cmap=ListedColormap(["#ffffff00", "#63b8e483", "#f7b573a0"]),
              interpolation="nearest", zorder=0)
    points = np.asarray(pred["endpoints"])
    ax.plot(*points.T, "o-", markersize=3.1, linewidth=1.9, color="#bd2772", zorder=5)
    if centers is not None:
        codes = np.asarray(pred["membership"], dtype=int)
        if len(centers) != len(codes):
            raise ValueError("Predicted assignment and station count differ")
        colors = np.asarray(["#0073af", "#bf5b04"])[codes]
        ax.scatter(*centers.T, s=19, facecolor=colors, edgecolor="white", linewidth=.55, zorder=6)
    return True


def _panels(root, out, mode, rows, uids, key, truth):
    from shapely.wkt import loads
    from shapely.geometry import Polygon
    seed = SEEDS[0]
    fig, font = _canvas(17., max(8., 2.76 * len(uids) + 1.9))
    title = ("原平面 0528 第一层" if key.startswith("0528") else "无开口记录复杂房")
    subtitle = ("只展示原平面的四个指定房间。" if key.startswith("0528")
                else "这些房间没有内部开口真值，不能用外轮廓分数证明拆分正确。")
    fig.text(.027, .961, title + "   /   " + MODE[mode] + f"   /   种子 {seed}",
             fontproperties=font, fontsize=18, color="#192f44")
    fig.text(.027, .928, "黑色虚线为真值外轮廓，实线为估计轮廓。门控前的底色为预测分区，"
             "圆点为机位，紫线为预测有限分界。" + subtitle,
             fontproperties=font, fontsize=11, color="#44536a")
    titles = ("自适应整房拟合", "联合分割＋源域续训", "源域续训＋收益门控",
              "联合分割＋外轮廓弱监督", "外轮廓弱监督＋收益门控")
    names = ("whole", "direct", "direct_gate", "weak", "weak_gate")
    palette = ("#4374a6", "#307c7c", "#137156", "#925682", "#734ba6")
    axes = fig.subplots(len(uids), len(names), squeeze=False)
    fig.subplots_adjust(left=.095, right=.99, top=.86, bottom=.047, wspace=.075, hspace=.32)
    for i, uid in enumerate(uids):
        entry = rows.get(uid, {})
        methods = entry.get("methods", {})
        gt = Polygon(truth[uid]["room_polygon"])
        predictions = entry.get("predictions", {})
        figures = {}
        bounds = [gt.bounds]
        for name in names:
            wkt = (methods.get(name) or {}).get("wkt")
            if wkt:
                figures[name] = loads(wkt)
                if not figures[name].is_empty:
                    bounds.append(figures[name].bounds)
        centers = None
        view_file = root / "cache" / mode / (uid + ".npz")
        if view_file.is_file():
            with np.load(view_file, allow_pickle=False) as data:
                centers = data["centers"]
                if any(data["view_ids"].tolist() != pred["view_ids"] for pred in predictions.values()):
                    raise ValueError("Mismatched station order in " + uid)
        for arm in ("direct", "weak"):
            if arm in predictions:
                a, b = np.asarray(predictions[arm]["endpoints"])
                bounds.append([*np.minimum(a, b), *np.maximum(a, b)])
                # Show out-of-room mask lobes rather than clipping to the GT frame.
                mask_path = root / "masks" / str(seed) / mode / arm / (uid + ".npz")
                if mask_path.is_file():
                    with np.load(mask_path, allow_pickle=False) as archive:
                        mask = archive["mask"]
                        yy, xx = np.nonzero(mask)
                        if len(xx):
                            lo = np.array([xx.min(), yy.min()])
                            hi = np.array([xx.max(), yy.max()]) + 1
                            step = archive["span"] / np.asarray(mask.shape[::-1])
                            bounds.append([*(archive["origin"] + lo * step),
                                           *(archive["origin"] + hi * step)])
        low = np.min(bounds, axis=0)[:2]
        high = np.max(bounds, axis=0)[2:]
        pad = (high - low).max() * .075
        house, floor, room = uid.split("/")
        for j, (name, color, ax) in enumerate(zip(names, palette, axes[i])):
            item = methods.get(name) or {}
            flag = ""
            if name != "whole":
                flag = ("拆分" if item["applied"] else "回退") if "applied" in item else "缺失"
            if name in ("direct", "weak"):
                path = root / "masks" / str(seed) / mode / name / (uid + ".npz")
                if not _overlay(ax, path, predictions.get(name), centers):
                    flag += " · 掩码缺失"
            if name in figures:
                shape = figures[name]
                for part in getattr(shape, "geoms", (shape,)):
                    for ring in (part.exterior, *part.interiors):
                        ax.plot(*ring.xy, lw=2.2, color=color, zorder=2)
            ax.plot(*gt.exterior.xy, color="#172a42", ls=(0, (4, 2)), lw=1.1, zorder=3)
            ax.set(xlim=(low[0] - pad, high[0] + pad), ylim=(low[1] - pad, high[1] + pad),
                   aspect="equal")
            ax.set_axis_off()
            score = "N/A" if item.get("iou") is None else _val(item["iou"]) + "%"
            ax.set_title((flag + "   " + score).strip(), fontsize=10.5, pad=3,
                         fontproperties=font, color=color)
            box = ax.get_position(original=True)
            if i == 0:
                fig.text((box.x0 + box.x1) / 2, .892, titles[j], color=color,
                         ha="center", fontproperties=font, fontsize=13)
            if j == 0:
                fig.text(.020, (box.y0 + box.y1) / 2, f"{house}\n{floor[-2:]} 层\n{room[-2:]} 房",
                         fontproperties=font, fontsize=11, va="center", color="#1b334e")
    fig.text(.027, .014, "同一行使用相同坐标范围。数值为该种子的布局 IoU，逐房三种子均值另见文本。"
             "回退时沿用整房轮廓，门控前的原始预测仍保留。", fontproperties=font, fontsize=10)
    fig.savefig(out / (key + "_" + mode + ".png"), dpi=180)
    fig.clear()


def _effects(out, report):
    fig, font = _canvas(14.6, 8.4)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.19, right=.97, top=.84, bottom=.13, hspace=.45, wspace=.54)
    fig.text(.04, .936, "拆分带来的布局 IoU 变化", fontsize=20, fontproperties=font, color="#192f44")
    fig.text(.04, .89, "以相同机位、相同求解预算的整房估计为基准，正值表示改善。"
             "每个点按三种子均值配对，横线为住宅聚类自助法 95% 区间。", fontsize=12, fontproperties=font)
    names = ("direct", "direct_gate", "weak", "weak_gate")
    labels = ("源域续训", "源域续训＋收益门控", "外轮廓弱监督", "外轮廓弱监督＋收益门控")
    for i, mode in enumerate(MODE):
        for j, group in enumerate(("complex_test", "target_test")):
            ax = axes[i, j]
            table = report[mode]["groups"][group]["summary"]
            ax.axvline(0., lw=1.0, color="#576779", ls="--")
            for y, name in enumerate(names):
                row = table[name]["vs_matched"]
                ink = "#387597" if y < 2 else "#935499"
                if row["delta"] is None:
                    ax.text(.5, y, "N/A", transform=ax.get_yaxis_transform(), color=ink)
                    continue
                if row["ci95"] is not None:
                    lo, hi = np.asarray(row["ci95"]) * 100
                    ax.hlines(y, lo, hi, lw=2, color=ink)
                ax.plot(100 * row["delta"], y, "o", color=ink)
                ax.annotate(_val(row["delta"]) + f"  (n={row['n']})", (100 * row["delta"], y),
                            ha="center", xytext=(0, 8), textcoords="offset points", fontsize=9)
            ax.set_title(MODE[mode] + "   /   " + STRATA[group], fontproperties=font, fontsize=14)
            ax.set_yticks(np.arange(len(names)))
            ax.set_yticklabels(labels, fontproperties=font, fontsize=11)
            ax.set_ylim(3.55, -.85)
            ax.margins(x=.18)
            ax.grid(axis="x", alpha=.15)
            for side in ("top", "left", "right"):
                ax.spines[side].set_visible(False)
    fig.text(.04, .044, "横轴单位为百分点，坐标范围按子图单独设置。"
             "区间跨过零时，改善方向仍不确定。无开口记录房只评估布局质量。", fontproperties=font, fontsize=11)
    fig.savefig(out / "effects.png", dpi=200)
    fig.clear()


def make_report(root):
    """Require all runs before summarizing. Do not select by test scores."""
    root = Path(root)
    manifest = read(root / "manifest.json")
    universe = set(manifest["test"])
    if len(manifest["test"]) != len(universe):
        raise ValueError("Duplicate test room")
    for group in STRATA:
        if group == "without_1404":
            continue
        uids = manifest[group]
        if not set(uids) <= universe or len(set(uids)) != len(uids):
            raise ValueError("Invalid test stratum " + group)
    files = [root / "results" / str(seed) / (mode + ".json")
             for mode in (*MODE, "floors") for seed in SEEDS]
    report = dict(seeds=list(SEEDS), methods=LABEL, files={str(p.relative_to(root)): digest(p)
                  for p in [root / "manifest.json", *files]}, bootstrap=dict(unit="household",
                  seed=1, repeats=5000, confidence=.95), sensitivity_omits=SENSITIVE)
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    case_ids = [uid for uid in CASES if uid in universe]
    targets = sorted(manifest["target_test"])
    truth = rooms(case_ids + targets)
    for mode in MODE:
        entries = [read(root / "results" / str(seed) / (mode + ".json")) for seed in SEEDS]
        runs = [entry["rows"] for entry in entries]
        if any(set(run) - universe for run in runs):
            raise ValueError("Unknown test room in " + mode)
        report[mode] = _room_report(runs, manifest)
        report[mode]["gates"] = {str(seed): entry.get("gate") or {}
                                  for seed, entry in zip(SEEDS, entries)}
        if case_ids:
            _panels(root, out, mode, runs[0], case_ids, "0528", truth)
        for offset in range(0, len(targets), 6):
            _panels(root, out, mode, runs[0], targets[offset:offset + 6],
                    "targets_%02d" % (1 + offset // 6), truth)
    report["floors"] = _floor_report([read(root / "results" / str(seed) / "floors.json")["rows"]
                                       for seed in SEEDS])
    _effects(out, report)
    (out / "实验结果.txt").write_text(_text(report, manifest), encoding="utf-8")
    (out / "逐房对比.txt").write_text(_cases_text(report, manifest), encoding="utf-8")
    save(out / "summary.json", report)
    return report
