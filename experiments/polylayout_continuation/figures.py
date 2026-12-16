"""Figures of paired effects and public test cases in the original metric coordinates."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .common import ROOT, manifest, read_room
from .report import LABELS


INK = "#18324a"
GRID = "#d8e2e9"
TEAL = "#05796f"
OCHRE = "#bf592e"
BLUE = "#295f9d"
STYLE = {"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False,
         "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK}


def effects(summary, path):
    groups = ("target_test", "hidden_test", "simple_test", "test", "target_val", "target_train")
    base = summary["baseline"]
    contrasts = [
        ("T4-" + base, "iou2d", "完整模型相对延伸深度", "整房平面 IoU", TEAL),
        ("T3-T2", "iou2d", "增加分界监督的作用", "整房平面 IoU", BLUE),
        ("T4-" + base, "weak_wall_recall", "完整模型相对延伸深度", "弱可见墙段召回", OCHRE)]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(15, 7.9))
        fig.subplots_adjust(left=.205, right=.98, top=.735, bottom=.19, wspace=.16)
        fig.text(.04, .935, "开口监督能否帮助恢复复杂房间？", size=21, weight="bold")
        fig.text(.04, .876, "同四图、同位姿的逐房差值     ·     三个种子先按房间平均     ·     横线为住宅聚类重采样的 95% 置信区间",
                 size=12, color="#3d5a72")
        for j, (ax, (comparison, metric, title, subtitle, color)) in enumerate(zip(axes, contrasts)):
            records = [summary["strata"][group]["paired"][comparison][metric] for group in groups]
            extent = max(abs(x * 100) for r in records for x in (r["ci95"] or [0.]))
            limit = max(2, np.ceil(extent * 1.13))
            ax.set_xlim(-limit, limit)
            ax.set_ylim(-.65, len(groups)-.27)
            ax.text(0, 1.10, title, size=13, weight="bold", transform=ax.transAxes)
            ax.text(0, 1.03, f"{subtitle}    {comparison}", size=10.5, color=color, transform=ax.transAxes)
            ax.axvline(0, color="#405e6c", linestyle="--", linewidth=1.)
            ax.axhspan(3.5, 5.5, color="#e9f5f3", zorder=-2)
            ax.axhline(1.5, color="#93aab9", linewidth=.8)
            for i, (group, r) in enumerate(zip(groups, records)):
                y = len(groups)-1-i
                if j == 0:
                    s = summary["strata"][group]
                    ax.text(-.06, y+.09, LABELS[group], weight="bold", fontsize=11, ha="right",
                            transform=ax.get_yaxis_transform())
                    ax.text(-.06, y-.21, f"{s['rooms']} 间  /  {s['houses']} 户", fontsize=9.5, ha="right",
                            color="#567084", transform=ax.get_yaxis_transform())
                if r["delta"] is None:
                    ax.text(0., y, "无配对样本", ha="center", fontsize=9)
                    continue
                effect = 100*r["delta"]
                if r["ci95"]:
                    left, right = (100*x for x in r["ci95"])
                    ax.errorbar(effect, y+.14, xerr=[[max(0, effect-left)], [max(0, right-effect)]],
                                fmt="o", color=color, capsize=3.5, elinewidth=2., markersize=6)
                else:
                    ax.plot(effect, y+.14, "o", color=color)
                ax.text(0., y-.22, f"{effect:+.2f}    n={r['n']}", fontsize=10.5, ha="center")
            ax.set_yticks([])
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
            ax.grid(axis="x", color=GRID, lw=.65, zorder=-1)
            ax.set_axisbelow(True)
            ax.set_xlabel("差值（百分点）", fontsize=10.5)
            for spine in ("top", "left", "right"):
                ax.spines[spine].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
        fig.text(.04, .073, "弱可见墙段指完整房间轮廓中仅 1–2 个机位具有无遮挡视线的部分。n 为相应指标的可配对房间数。", fontsize=10.5)
        fig.text(.04, .029, "底部两行为独立列出的敏感性分析。旧前端曾接触扩展留出住宅，部分无开口记录验证图用于早期选模。", fontsize=10.5)
        fig.savefig(path, dpi=175, facecolor="white", bbox_inches="tight", pad_inches=.23)
        plt.close(fig)


def _parts(geometry):
    if geometry.geom_type == "Polygon":
        if not geometry.is_empty:
            yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from _parts(part)


def _fill(ax, geometry, color):
    for part in _parts(geometry):
        ax.fill(*part.exterior.xy, color=color, linewidth=0.)
        for ring in part.interiors:
            ax.fill(*ring.xy, color="white", linewidth=0.)


def cases(root, out):
    methods = ("B0", "B3", "T1_123", "T4_123")
    titles = ("PolyLayout 整房", "延伸深度拟合", "单图深度修正后联合拟合", "完整模型")
    records = {name: {x["uid"]: x for x in json.loads(
        (root / "scores" / (name + ".json")).read_text())["rows"]} for name in methods}
    ids = manifest(root)["target_test"]
    def delta(uid):
        return records["T4_123"][uid]["iou2d"] - records["B3"][uid]["iou2d"]
    ordered = sorted([uid for uid in ids if all(records[m][uid]["iou2d"] is not None
                                               for m in methods)], key=delta)
    selected = [ordered[-1], ordered[(len(ordered)-1)//2], ordered[0]]
    rows = [(uid, f"{uid}      Δ IoU  {delta(uid)*100:+.2f} 个百分点",
             [records[name][uid] for name in methods]) for uid in selected]
    _matrix(root, out, titles, rows, "无开口记录的复杂测试房  ·  逐房对照",
            "按完整模型相对延伸深度的平面 IoU 差值排序，展示最大、下中位和最小三例。训练种子 123，行内使用相同米制坐标。")


def failure(root, out):
    uid = "1028/floor_02/complete_room_02"
    rows = []
    for seed in (123, 3407, 2026):
        runs = []
        for arm in ("T2", "T3", "T4"):
            path = root / "scores" / f"{arm}_{seed}.json"
            runs.append(next(row for row in json.loads(path.read_text())["rows"] if row["uid"] == uid))
        changes = json.loads((root / "explore" / f"T4_{seed}.json").read_text())
        runs.append(changes.get(uid, runs[-1]))
        rows.append((uid, f"训练种子  {seed}      T4 顶点数  {len(runs[2]['polygons'][0])}  →  {len(runs[3]['polygons'][0])}", runs))
    _matrix(root, out, ("跨视图 T2", "分界监督 T3", "完整模型 T4", "T4 加矩形复核"), rows,
            "同一房间的拓扑退化与复核  ·  探索实验",
            f"{uid}     在主检验后选取的失败案例。末列仅使用预测射线决定是否更换轮廓。各格标注平面 IoU。")


def review_examples(root, out):
    methods = ("B0", "T2_123", "T4_123")
    runs = [{r["uid"]: r for r in json.loads((root / "scores" / (m+".json")).read_text())["rows"]}
            for m in methods]
    reviewed = json.loads((root / "explore/T4_123.json").read_text())
    def gain(uid):
        return reviewed[uid]["iou2d"] - runs[-1][uid]["iou2d"]
    ids = sorted([u for u in manifest(root)["test"] if u in reviewed and reviewed[u]["review"]["stride_offset"]],
                 key=gain)
    rows = [(u, f"{u}     复核前后 Δ IoU   {gain(u)*100:+.2f} 个百分点",
             [run[u] for run in runs]+[reviewed[u]]) for u in (ids[-1],ids[len(ids)//2],ids[0])]
    _matrix(root, out, ("PolyLayout 整房", "跨视图 T2", "完整模型 T4", "T4 加矩形复核"), rows,
            "更换矩形轮廓的收益与代价  ·  探索实验",
            f"训练种子 123。全部 362 间测试房中有 {len(ids)} 间更换了 T4 的轮廓，按平面 IoU 增量展示最大、中位和最小三例。")


def _matrix(root, out, titles, rows, heading, description):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 4, figsize=(15.2, 12.2))
        fig.subplots_adjust(left=.052, right=.983, top=.805, bottom=.045, wspace=.12, hspace=.63)
        fig.text(.05, .949, heading, fontsize=20, weight="bold")
        fig.text(.05, .902, description, fontsize=11.5)
        legend = [Line2D([0],[0],c=INK,lw=1.4,ls="--",label="参考轮廓"),
                  Line2D([0],[0],c=TEAL,lw=2,label="估计轮廓"), Patch(color="#f6c1a0", label="遗漏区域"),
                  Patch(color="#b5cdec",label="多估区域"), Line2D([0],[0],marker="o",c=INK,lw=0,label="相机")]
        fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.045,.887), ncol=5, frameon=False)
        for i, (uid, label, records) in enumerate(rows):
            sample = read_room(root, uid, ("polygon", "centers"))
            gt = Polygon(sample["polygon"])
            preds = [unary_union([Polygon(p) for p in record["polygons"]]) for record in records]
            xmin, ymin, xmax, ymax = unary_union([gt] + preds).bounds
            margin = .12 * max(xmax-xmin, ymax-ymin)
            y = axes[i, 0].get_position().y1 + .032
            fig.text(.052, y, label, fontsize=12, weight="bold")
            for j, (ax, pred, record) in enumerate(zip(axes[i], preds, records)):
                _fill(ax, gt.intersection(pred), "#e9f5f3")
                _fill(ax, gt.difference(pred), "#f6c1a0")
                _fill(ax, pred.difference(gt), "#b5cdec")
                for poly in _parts(pred):
                    ax.plot(*poly.exterior.xy, color=TEAL, lw=1.8)
                ax.plot(*gt.exterior.xy, color=INK, lw=1.1, ls=(0,(4,2)))
                ax.scatter(*sample["centers"].T, s=29, c=INK, edgecolors="white", linewidths=.9, zorder=5)
                ax.set(xlim=(xmin-margin,xmax+margin), ylim=(ymin-margin, ymax+margin), aspect="equal")
                ax.set_title(f"{titles[j]}     {100*record['iou2d']:.2f}%", fontsize=10.5, color=INK)
                ax.axis("off")
        fig.savefig(out, facecolor="white", dpi=165, bbox_inches="tight", pad_inches=.22)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    report = args.root / "report"
    summary = json.loads((report / "summary.json").read_text())
    effects(summary, report / "paired_effects.png")
    cases(args.root, report / "room_examples.png")
    if (args.root / "explore/summary.json").exists():
        failure(args.root, report / "rectangles.png")
        review_examples(args.root, report / "review_examples.png")


if __name__ == "__main__":
    main()
