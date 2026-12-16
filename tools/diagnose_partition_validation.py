"""Inspect whether the two independently fitted shapes realize the predicted masks.

This diagnostic never changes training, selection, candidates or gain thresholds.
Only target validation houses are read. Results do not establish interior truth.
"""
import argparse
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from portallayout.continuation.inputs import SEEDS, read, save
from portallayout.continuation.reporting import paired, seed_means
from portallayout.partition import ROOT, data, inference
from portallayout.partition import reconstruction as backend
from portallayout.partition.report import _canvas, _overlay
from tools.preview_partition import LABEL, preview


def spatial_agreement(polygons, mask_file):
    parts = [Polygon(p) for p in polygons]
    overlap = parts[0].intersection(parts[1]).area
    ratio = overlap / min(p.area for p in parts)
    with np.load(mask_file, allow_pickle=False) as payload:
        label = payload["mask"]
        agreement = []
        for i, ring in enumerate(polygons, 1):
            inside = data._mask(ring, payload["origin"], payload["span"]).astype(bool)
            union = (inside | (label == i)).sum()
            agreement.append(float((inside & (label == i)).sum() / union) if union else None)
    return dict(overlap=overlap, fraction=ratio, areas=[p.area for p in parts], mask_iou=agreement)


def oracle_check(root, seed):
    """Use only the 16 labelled selection rooms for a backend error diagnostic."""
    folder = root / "validation" / str(seed)
    ids = read(root / "manifest.json")["selection"]
    records = read(folder / "selection.json")["rows"]
    if set(ids) != set(records):
        raise ValueError("Mismatched labelled diagnostic cases")
    gt = data.rooms(ids)
    report = {}
    for uid in ids:
        row = records[uid]
        pred = row["predictions"]["weak"]
        obs = inference.observation(root, "all", uid, seed)
        labels = data.targets(gt[uid], pred["view_ids"], np.array(pred["origin"]), pred["span"])
        reference = Polygon(gt[uid]["room_polygon"])
        base = row["methods"]["whole"]["iou"]
        results = {"whole": dict(iou=base)}
        for name, edge, refusion in (("camera", None, False), ("cut", labels["endpoints"], False),
                                     ("cut_group_fusion", labels["endpoints"], True)):
            geom, stats = backend.split(obs, seed, labels["membership"], edge, refusion)
            overlap = None
            if geom is not None:
                overlap = stats["overlap"] / min(Polygon(p).area for p in stats["polygons"])
            results[name] = dict(iou=inference.iou(geom, reference) if geom is not None else base,
                                 reason=stats["reason"], fraction=overlap)
        report[uid] = results
    save(folder / "oracle_selection.json", report)
    return report


def inspect(root, seed):
    folder = root / "validation" / str(seed)
    station = read(folder / "target_val.json")["rows"]
    ids = read(root / "manifest.json")["target_val"]
    if set(station) != set(ids):
        raise ValueError("Unexpected validation population")
    rows = {}
    for uid in ids:
        row = station[uid]
        split = row["methods"]["weak"]
        base = row["methods"]["whole"]["iou"]
        record = dict(whole=base, direct=row["methods"]["direct"]["iou"], weak=split["iou"],
                      refusion=base, applied=split["applied"], reason=split["reason"])
        rows[uid] = record
        if not split["applied"]:
            continue
        path = folder / "target_val/weak" / (uid + ".npz")
        obs = inference.observation(root, "all", uid, seed)
        proposal, stats = inference.candidate(obs, seed, row["predictions"]["weak"], refusion=True)
        gt = Polygon(data.rooms([uid])[uid]["room_polygon"])
        parts = split["diagnostics"]["polygons"]
        if abs(inference.iou(unary_union([Polygon(p) for p in parts]), gt) - split["iou"]) > 1e-6:
            raise ValueError("Mismatched validation polygons")
        record["shared"] = spatial_agreement(parts, path)
        record["group_fit"] = stats
        if proposal is not None:
            record.update(refusion=inference.iou(proposal, gt),
                          grouped=spatial_agreement(stats["polygons"], path))
    save(folder / "local_consistency.json", rows)
    return rows


def panels(root, seed, rows):
    base = root / "validation" / str(seed)
    ids = [u for u, r in rows.items() if r["applied"]]
    if not ids:
        return
    source = read(base / "target_val.json")["rows"]
    truth = data.rooms(ids)
    for start in range(0, len(ids), 5):
        part = ids[start:start + 5]
        fig, font = _canvas(13.5, 2.45 * len(part) + 2.2)
        axes = fig.subplots(len(part), 3, squeeze=False)
        fig.subplots_adjust(left=.135, right=.993, top=1 - 1.85 / fig.get_figheight(),
                            bottom=.045, hspace=.4, wspace=.15)
        def header(y, s, size):
            fig.text(.03, 1 - y / fig.get_figheight(), s, fontproperties=font, fontsize=size, color="#1b3144")
        header(.40, f"局部拟合是否保留了分区   /   弱监督   /   验证集   /   种子 {seed}", 17)
        header(.76, "蓝色和橙色对应两个预测区域。紫线为预测分界，虚线为真值外轮廓，内部没有真值。", 11)
        header(1.04, "重叠率为两个子轮廓的交集面积除以较小子轮廓面积。越接近 100%，较小轮廓被覆盖得越多。", 11)
        for i, uid in enumerate(part):
            row = source[uid]
            entry = rows[uid]
            station = inference.observation(root, "all", uid, seed)
            pred = row["predictions"]["weak"]
            gt = Polygon(truth[uid]["room_polygon"])
            arrays = [np.array(gt.exterior.coords), station["centers"], np.asarray(pred["endpoints"])]
            mask_file = base / "target_val/weak" / (uid + ".npz")
            _overlay(axes[i, 0], mask_file, pred, station["centers"])
            axes[i, 0].set_title("预测分区和机位归属", fontproperties=font, fontsize=11)
            for j, (name, title, diagnostics) in enumerate((
                ("shared", "沿用整房深度", row["methods"]["weak"]["diagnostics"]),
                ("grouped", "组内重新融合", entry["group_fit"])), 1):
                ax = axes[i, j]
                if name in entry:
                    overlap = entry[name]["fraction"]
                    for k, pts in enumerate(diagnostics["polygons"]):
                        poly = np.array(Polygon(pts).exterior.coords)
                        arrays.append(poly)
                        color = ("#006eae", "#df7312")[k]
                        ax.fill(*poly.T, alpha=.12, color=color)
                        ax.plot(*poly.T, color=color, lw=2.8 if not k else 1.75)
                    subtitle = f"重叠率 {overlap:.1%}"
                else:
                    subtitle = "局部拟合失败"
                ax.set_title(title + "    " + subtitle, fontproperties=font, fontsize=11)
            pts = np.concatenate(arrays)
            lo, hi = pts.min(0), pts.max(0)
            pad = .1 * max(hi - lo)
            for ax in axes[i]:
                ax.plot(*gt.exterior.xy, ls="--", c="#17243a", lw=1.1)
                ax.set(xlim=(lo[0]-pad, hi[0]+pad), ylim=(lo[1]-pad, hi[1]+pad), aspect="equal")
                ax.set_axis_off()
            box = axes[i, 0].get_position(original=True)
            h, level, u = uid.split("/")
            fig.text(.03, (box.y0 + box.y1) / 2, f"住宅 {h}\n{level[-2:]} 层 {u[-2:]} 房",
                     va="center", fontproperties=font, fontsize=11, color="#1b3144")
        fig.savefig(base / f"局部重叠_{1 + start // 5}.png", dpi=180)
        fig.clear()


def aggregate(root, seeds):
    m = read(root / "manifest.json")
    ids = m["target_val"]
    runs = [read(root / "validation" / str(s) / "local_consistency.json") for s in seeds]
    result = seed_means(runs, ("whole", "direct", "weak", "refusion"))
    summary = {}
    labels = dict(LABEL, refusion="联合分割＋外轮廓弱监督＋组内重新融合")
    text = ["目标域验证集诊断  |  全机位  |  未使用收益门控",
            "种子 " + "、".join(map(str, seeds)), "19 间房、18 户。分割真值未知，不能用轮廓提升证明内部边界正确。",
            "组内重新融合只对原来能完成弱监督拆分的房间重算。无法重建时沿用整房。",
            "逐房先取种子均值，再按住宅重采样。结果仅用于诊断。", ""]
    for k in ("whole", "direct", "weak", "refusion"):
        a = {u: {"iou": v["whole"]} for u, v in result.items()}
        b = {u: {"iou": v[k]} for u, v in result.items()}
        compare = paired(a, b, ids, "iou")
        summary[k] = compare
        if compare["n"] and compare["ci95"] is not None:
            lo, hi = compare["ci95"]
            text.append(f"{labels[k]}  {compare['estimate']:.2%}  相对整房 {compare['delta']*100:+.3f} 个百分点"
                        f"  区间 [{lo*100:+.3f}, {hi*100:+.3f}]  有效 {compare['n']}/{len(ids)}")
    summary["weak_vs_direct"] = paired(
        {u: {"iou": v["direct"]} for u, v in result.items()},
        {u: {"iou": v["weak"]} for u, v in result.items()}, ids, "iou")
    pair = summary["weak_vs_direct"]
    if pair["ci95"] is not None:
        lo, hi = pair["ci95"]
        text.append(f"弱监督相对仅源域续训 {pair['delta']*100:+.3f} 个百分点  "
                    f"95% 区间 [{lo*100:+.3f}, {hi*100:+.3f}]  "
                    f"改善 {pair['improved']}、退化 {pair['worsened']}、持平 {pair['tied']}")
    text.extend(["", "按测试前固定的源域选型方案，两个分支可能选中不同轮次。"
                 "每个种子都从同一联合模型分别续训 690 步。"])
    for seed, run in zip(seeds, runs):
        valid = [q for q in run.values() if q["applied"]]
        text.append(f"种子 {seed}  采用拆分 {len(valid)}/{len(run)}")
        for key, title in (("shared", "整房深度"), ("grouped", "组内重新融合")):
            values = [r[key]["fraction"] for r in valid if key in r]
            if values:
                text.append(f"{title}  重叠率中位数 {np.median(values):.2%}  "
                            f"范围 [{min(values):.2%}, {max(values):.2%}]  有效 {len(values)}/{len(valid)}")
    text.extend(["", "重叠率 = 两个拟合区域交集面积 / 较小拟合区域面积。高重叠可能意味着两个局部轮廓重复。"])
    text.extend(["", "源域 16 间选型房的内部指标，仅反映权重选型表现",
                 "模型\t分区 mIoU\t机位准确率\t整组正确率\t端点中位数\t联合命中率\t整房轮廓 IoU"])
    selection = [read(root / "validation" / str(s) / "selection.json")["rows"] for s in seeds]
    summary["selection"] = {}
    for arm in ("joint", "direct", "weak"):
        items = [{u: dict(v["partitions"][arm], iou=v["methods"][arm]["iou"])
                  for u, v in group.items()} for group in selection]
        keys = ["miou", "camera", "exact", "endpoint_m", "joint", "iou"]
        means = seed_means(items, keys)
        stats = {}
        cells = [LABEL[arm]]
        for k in keys:
            complete = [v[k] for v in means.values() if v[k] is not None]
            reducer = np.median if k == "endpoint_m" else np.mean
            number = float(reducer(complete)) if complete else None
            stats[k] = dict(n=len(complete), value=number)
            if number is None:
                cells.append("N/A")
            else:
                cell = f"{number:.3f} m" if k == "endpoint_m" else f"{number:.2%}"
                cells.append(cell + (f"（{len(complete)}/{len(means)}）" if len(complete) != len(means) else ""))
        summary["selection"][arm] = stats
        text.append("\t".join(cells))
    text.extend(["", "逐房目标域外轮廓 IoU  |  所有列都保留回退",
                 "房间\t整房拟合\t仅源域续训\t外轮廓弱监督\t弱监督组内重新融合\t弱监督拆分次数"])
    for uid, row in result.items():
        cells = ["N/A" if row[k] is None else f"{row[k]:.2%}" for k in ("whole", "direct", "weak", "refusion")]
        count = sum(int(run[uid]["applied"]) for run in runs)
        text.append("\t".join([uid, *cells, f"{count}/{len(runs)}"]))
    text.extend(["", "单列诊断  |  向局部拟合器提供真值  |  16 间源域选型房",
                 "固定输入机位和深度模型。无法拆分时计整房回退。仅在实际成功拟合的房次上计算重叠率。",
                 "方案\t布局 IoU\t相对整房变化（百分点）\t有效拆分房次\t重叠率中位数"])
    oracle = [read(root / "validation" / str(s) / "oracle_selection.json") for s in seeds]
    baseline = seed_means([{u: r["whole"] for u, r in run.items()} for run in oracle], ["iou"])
    for name, title in (("camera", "真值机位归属"), ("cut", "真值机位归属＋真值分界"),
                        ("cut_group_fusion", "真值机位归属＋真值分界＋组内重新融合")):
        values = seed_means([{u: r[name] for u, r in run.items()} for run in oracle], ["iou"])
        p = paired(baseline, values, m["selection"], "iou")
        valid = [r[name]["fraction"] for run in oracle for r in run.values() if r[name]["fraction"] is not None]
        median = f"{np.median(valid):.2%}" if valid else "N/A"
        if p["n"]:
            text.append(f"{title}\t{p['estimate']:.2%}\t{p['delta']*100:+.3f}\t"
                        f"{len(valid)}/{len(oracle)*len(baseline)}\t{median}")
        summary["oracle_" + name] = p
    out = root / "validation" / ("diagnostic_" + "_".join(map(str, seeds)))
    save(out / "paired.json", summary)
    (out / "重建诊断.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    args = p.parse_args()
    for s in args.seeds:
        preview(args.root, s)
        panels(args.root, s, inspect(args.root, s))
        oracle_check(args.root, s)
    aggregate(args.root, args.seeds)
