"""Create a per-seed development report without accessing the evaluation set."""
import argparse
from pathlib import Path

import numpy as np
from shapely.wkt import loads

from portallayout.continuation.inputs import SEEDS, read
from portallayout.continuation.reporting import paired
from portallayout.partition import ROOT, data, training
from portallayout.partition.report import _canvas, _overlay, REASONS

LABEL = {"whole": "整房拟合", "joint": "联合分割",
         "direct": "联合分割＋仅源域续训", "weak": "联合分割＋外轮廓弱监督"}


def preview(root, seed):
    folder = root / "validation" / str(seed)
    manifest = read(root / "manifest.json")
    selection = read(folder / "selection.json")
    validation = read(folder / "target_val.json")
    uids = manifest["target_val"]
    if set(validation["rows"]) != set(uids):
        raise ValueError("Incomplete target validation")
    rooms = data.rooms(uids)
    text = [f"复杂房间分割迁移初查  |  种子 {seed}  |  全机位  |  收益门控前",
            "16 间源域房用于选型。19 间目标验证房不提供内部真值，仅核对外轮廓。",
            "分区 mIoU 与整房轮廓 IoU 分开计量，机位归属按房间平均。以下均为验证结果。",
            "", "源域选型集", "模型\t训练轮数\t选中轮次\t分区 mIoU\t机位归属\t分组全对\t端点误差中位数\t联合成功率"]
    for name in ("joint", "direct", "weak"):
        record = training.selected(training.path(root, name, seed))
        p = selection["partition"][name]
        text.append(f"{LABEL[name]}\t{record['epochs']}\t{record['best_epoch']}\t{p['miou']:.2%}\t"
                    f"{p['camera']:.2%}\t{p['exact']:.2%}\t{p['median_endpoint_m']:.3f} m\t{p['joint']:.2%}")
    text.extend(["", "无开口记录的目标验证房", "模型\t轮廓 IoU\t有效房间\t采用拆分\t回退原因"])
    for name in LABEL:
        s = validation["summary"][name]
        score = f"{s['iou']:.2%}" if s['iou'] is not None else "N/A"
        reasons = "，".join(f"{REASONS.get(k, k)} {v} 间" for k, v in s["reasons"].items()) or "—"
        text.append(f"{LABEL[name]}\t{score}\t{s['valid']}/{s['n']}\t{s['applied']}\t{reasons}")
    text.extend(["", "相对整房拟合的逐房差异，按住宅重采样 5,000 次",
                 "模型\t平均差（百分点）\t95% 区间\t改善 / 退化 / 持平\t共同有效房间 / 住宅"])
    by_arm = {k: {uid: row["methods"][k] for uid, row in validation["rows"].items()} for k in LABEL}
    for arm in ("joint", "direct", "weak"):
        result = paired(by_arm["whole"], by_arm[arm], uids, "iou", repeats=5000)
        if result["ci95"] is None:
            text.append(f"{LABEL[arm]}\tN/A")
            continue
        lo, hi = result["ci95"]
        text.append(f"{LABEL[arm]}\t{result['delta'] * 100:+.3f}\t[{lo * 100:+.3f}, {hi * 100:+.3f}]"
                    f"\t{result['improved']} / {result['worsened']} / {result['tied']}"
                    f"\t{result['n']} / {result['houses']}")
    text.extend(["", "弱监督分支实际拆分的房间", "房间\t归属数量\t两子区重建重叠面积（平方米）\t相对整房变化（百分点）"])
    for uid in uids:
        r = by_arm["weak"][uid]
        if not r["applied"]:
            continue
        stats = r["diagnostics"]
        base = by_arm["whole"][uid]["iou"]
        delta = "N/A" if base is None else f"{(r['iou']-base)*100:+.3f}"
        text.append(f"{uid}\t{stats['counts']}\t{stats['overlap']:.2f}\t{delta}")
    text.extend(["", "单房间轮廓 IoU  |  拆分无效时保留整房结果",
                 "房间\t机位数\t" + "\t".join(LABEL.values())])
    for uid in uids:
        row = validation["rows"][uid]
        cells = []
        for name in LABEL:
            r = row["methods"][name]
            v = "N/A" if r["iou"] is None else f"{r['iou']:.2%}"
            cells.append(v + ("（回退）" if name != "whole" and not r["applied"] else ""))
        n = len(row["predictions"]["joint"]["view_ids"])
        text.append(f"{uid}\t{n}\t" + "\t".join(cells))
    (folder / "验证结果.txt").write_text("\n".join(text) + "\n", encoding="utf-8")

    for offset in range(0, len(uids), 5):
        ids = uids[offset:offset + 5]
        fig, font = _canvas(14, 2.65 * len(ids) + 2.1)
        axes = fig.subplots(len(ids), 3, squeeze=False)
        fig.subplots_adjust(left=.13, right=.98, top=.855, bottom=.035, hspace=.4, wspace=.08)
        def title(x, y, value, size, **kw):
            fig.text(x, y, value, fontproperties=font, fontsize=size, color="#153247", **kw)
        title(.035, .96, f"无开口记录房间   /   目标验证集   /   全机位   /   种子 {seed}", 17)
        title(.035, .926, "虚线为真值外轮廓，实线为重建。底色和圆点表示预测分区与机位归属，紫线表示预测分界。", 11)
        title(.035, .90, "本图展示收益门控前的结果。数字为外轮廓 IoU，内部拆分没有真值可核对。", 11)
        for i, uid in enumerate(ids):
            row = validation["rows"][uid]
            ring = np.asarray(rooms[uid]["room_polygon"])
            with np.load(root / "cache/all" / (uid + ".npz")) as cache:
                centers = cache["centers"]
            limits = [ring, centers]
            for j, name in enumerate(("whole", "direct", "weak")):
                ax = axes[i, j]
                method = row["methods"][name]
                if name != "whole":
                    meta = row["predictions"][name]
                    file = folder / "target_val" / name / (uid + ".npz")
                    _overlay(ax, file, meta, centers)
                    limits.append(np.array(meta["endpoints"]))
                    with np.load(file) as f:
                        y, x = np.nonzero(f["mask"])
                        if len(y):
                            limits.append(f["origin"] + np.stack((x, y), axis=1) * f["span"] / 256)
                if method["wkt"]:
                    geom = loads(method["wkt"])
                    for part in getattr(geom, "geoms", [geom]):
                        for boundary in (part.exterior, *part.interiors):
                            xy = np.asarray(boundary.coords)
                            limits.append(xy)
                            ax.plot(*xy.T, c="#057f78", lw=2)
                ax.plot(*np.vstack((ring, ring[0])).T, c="#222840", lw=1.2, ls="--")
                score = "N/A" if method["iou"] is None else f"{method['iou']:.2%}"
                flag = "" if not j else ("拆分" if method["applied"] else "回退")
                ax.set_title(f"{LABEL[name]}    {score}  {flag}", fontproperties=font, fontsize=11)
                ax.set_axis_off()
            pts = np.concatenate(limits)
            lo, hi = pts.min(0), pts.max(0)
            pad = (hi - lo).max() * .07
            for ax in axes[i]:
                ax.set(xlim=(lo[0]-pad, hi[0]+pad), ylim=(lo[1]-pad, hi[1]+pad), aspect="equal")
            box = axes[i, 0].get_position(original=True)
            h, floor, room = uid.split("/")
            title(.035, (box.y0 + box.y1)/2, f"住宅 {h}\n{floor[-2:]} 层 {room[-2:]} 房\n{len(centers)} 个机位", 11, va="center")
        fig.savefig(folder / f"无标注验证房_{offset // 5 + 1}.png", dpi=160)
        fig.clear()
    print("validation preview", folder, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--seed", type=int, choices=SEEDS, default=123)
    a = p.parse_args()
    preview(a.root, a.seed)
