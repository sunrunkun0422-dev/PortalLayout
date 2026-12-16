"""Render an A/B/C/D/E case with the recorded gate decision and common metric scale."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from .dataset import iter_cases
from .gate import decide


INK = "#1b3042"
ORANGE = "#b4481d"
TEAL = "#197988"
PURPLE = "#795390"
CAM = "#182b41"
PARTS = ("#a7d7d2", "#efd1ac", "#c8c4dc")
REASONS = {"no_multiview_opening": "未形成跨视图开口对应", "no_supported_two_by_two_cut": "两侧机位支持不足",
           "ambiguous_cut": "分界存在歧义", "uncalibrated": "门控尚未校准",
           "predicted_gain_insufficient": "预期收益未过阈值", "disconnected_split": "子区预测不连通"}


def _pieces(geometry):
    if geometry is None or geometry.is_empty:
        return []
    return [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)


def _outline(ax, geometry, **kwargs):
    for piece in _pieces(geometry):
        for ring in [piece.exterior, *piece.interiors]:
            ax.plot(*ring.xy, **kwargs)


def _percent(value):
    return "—" if value is None else f"{100*value:.2f}%"


def comparison(record_path, output, gate_path=None):
    record_path, output = Path(record_path), Path(output)
    record = json.loads(record_path.read_text())
    uid = record["uid"]
    if record.get("mode") != "all_arms":
        raise ValueError("Comparison figure requires a completed all-arm case: " + uid)
    # Retrieve GT separately and verify the exact stored station sequence.
    case = next(iter_cases(record["split"], record["seed"], uids=[uid], overrides={uid:record["view_ids"]}))
    centers = np.asarray(record["centers"])
    if not np.allclose(centers, [v["center"] for v in case["views"]], atol=1e-7, rtol=0):
        raise ValueError("Displayed camera centers differ from the source record")
    if gate_path is None:
        gate_path = record_path.resolve().parents[4] / "gate.json"
    gate_path = Path(gate_path)
    model = json.loads(gate_path.read_text()) if gate_path.is_file() else None
    accepted, _, reason = decide(record, model)
    choice = "C_raw" if accepted else "A"
    labels = [("GT", "参考轮廓与标注分区"), ("A", "PolyLayout 整房"),
              ("B", "按机位距离分组"), (choice, "按预测开口决定是否分区"),
              ("D", "给定标注分区"), ("E_whole", "1D 径向深度整房拟合")]
    truth = case["truth"]
    gt = Polygon(truth["polygon"], truth["holes"])
    shapes = {}
    for key, _ in labels[1:]:
        sol = record["solutions"].get(key, {})
        shapes[key] = [Polygon(xy) for xy in sol.get("polygons", [])] if sol.get("status") == "ok" else []
    extent = unary_union([gt, *[p for pieces in shapes.values() for p in pieces],
                          *[Point(c) for c in centers]]).bounds
    xmin,ymin,xmax,ymax = extent
    margin = .1 * max(xmax-xmin, ymax-ymin)
    ink = INK
    with plt.rc_context({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
                         "axes.unicode_minus": False, "axes.labelcolor": ink, "text.color": ink}):
        fig, axes = plt.subplots(2, 3, figsize=(13.0, 10.6))
        fig.subplots_adjust(left=.07, right=.975, top=.855, bottom=.13, wspace=.31, hspace=.49)
        fig.text(.07,.97, f"四机位布局恢复   {uid}", fontsize=19, weight="bold", ha="left")
        source = "历史固定组合" if record.get("protocol") == "garage" else "自然抽样组合"
        fig.text(.07,.927, source + "     全景机位 " + "、".join(v.split("_")[-1] for v in record["view_ids"])
                 + "     所有面板使用相同全景、相机位姿和米制坐标", fontsize=11.2)
        for idx, ((key, title), ax) in enumerate(zip(labels, axes.flat)):
            letter = ("GT","A","B","C","D","E")[idx]
            ax.set_title(f"{letter}   {title}", loc="left", fontsize=12.6, weight="bold", pad=9)
            ax.set(xlim=(xmin-margin, xmax+margin), ylim=(ymin-margin, ymax+margin), aspect="equal")
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.grid(color="#e5e9eb", linewidth=.65)
            ax.set_axisbelow(True)
            ax.tick_params(colors="#526372", labelsize=8.5, length=2)
            for spine in ax.spines.values():
                spine.set_color("#c4cdd2")
            if idx % 3 == 0:
                ax.set_ylabel("Y（m）", fontsize=9.5)
            if idx == 0:
                for i, xy in enumerate(truth["subregions"].values()):
                    if xy:
                        xx, yy = Polygon(xy).exterior.xy
                        ax.fill(xx, yy, c=PARTS[i % len(PARTS)], alpha=.7, zorder=2)
                for opening in truth["openings"]:
                    ax.plot(*np.asarray(opening).T, color=PURPLE, linewidth=3, zorder=6)
                for v, p in zip(case["views"], centers):
                    ax.annotate(v["id"].split("_")[-1], p, xytext=(4, 4), textcoords="offset points",
                                fontsize=9, weight="bold", zorder=7)
                subtitle = "标注分区与内通口"
            else:
                polygons = shapes[key]
                for i, poly in enumerate(polygons):
                    xx, yy = poly.exterior.xy
                    ax.fill(xx, yy, color=PARTS[i % len(PARTS)], alpha=.62, zorder=2)
                    if len(polygons) > 1:
                        _outline(ax, poly, color=TEAL, lw=1., zorder=3)
                if polygons:
                    _outline(ax, unary_union(polygons), color=ORANGE, lw=2.0, zorder=4)
                    score = record["metrics"][key]
                    subtitle = ("平面 IoU " + _percent(score.get("iou2d")) + "     3D IoU " + _percent(score.get("iou3d")))
                else:
                    subtitle = "无可评预测"
                if idx == 3:
                    subtitle += "\n" + ("采用预测分区" if accepted else "回退至 A · " + REASONS.get(reason, reason))
            _outline(ax, gt, color=INK, lw=1.45, linestyle=(0,(4,2.6)), zorder=5)
            ax.scatter(*centers.T, s=30, color=CAM, edgecolor="white", linewidth=.7, zorder=6)
            ax.set_xlabel("X（m）\n" + subtitle, fontsize=9.3, labelpad=4)
        legend = [Line2D([],[],color=INK,lw=1.6,ls="--",label="整房真值"),
                  Line2D([],[],color=ORANGE,lw=2,label="预测并集外轮廓"),
                  Line2D([],[],color=TEAL,lw=1,label="预测子区边界"),
                  Line2D([],[],color=PURPLE,lw=3,label="标注内通口"),
                  Line2D([],[],marker="o",ls="",color=CAM,label="相机中心")]
        fig.legend(handles=legend, loc="lower center", ncol=5, bbox_to_anchor=(.5,.026),
                   frameon=False, fontsize=10, columnspacing=1.8)
        output.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=.20, facecolor="white",
                    metadata={"Description": f"ZInD {uid}. Contract {record['contract']}. C decision {reason}."})
        plt.close(fig)
    return output


def raw_split_comparison(record_path, output):
    """Training diagnostic for a proposed split, evaluated before gain gating."""
    record = json.loads(Path(record_path).read_text())
    proposal = record["proposal"]
    if record["split"] != "train" or not proposal.get("groups"):
        raise ValueError("Training split and a recorded cut proposal required")
    uid, ids = record["uid"], record["view_ids"]
    case = next(iter_cases("train", record["seed"], uids=[uid], overrides={uid: ids}))
    centers = np.asarray(record["centers"])
    if not np.allclose(centers, [v["center"] for v in case["views"]], rtol=0, atol=1e-7):
        raise ValueError("Input pose mismatch")
    gt = Polygon(case["truth"]["polygon"], case["truth"]["holes"])
    segment = np.asarray(proposal["segment"])
    groups = proposal["groups"]
    whole, split = [record["solutions"][arm] for arm in ("A","C_raw")]
    if whole["status"] != "ok" or split["status"] != "ok" or len(split["polygons"]) != 2:
        raise ValueError("Both predicted regions and a complete whole estimate are required")
    a = unary_union([Polygon(p) for p in whole["polygons"]])
    parts = [Polygon(p) for p in split["polygons"]]
    union = unary_union(parts)
    overlap = parts[0].intersection(parts[1])
    sa, sc = [record["metrics"][arm] for arm in ("A","C_raw")]
    for geom, scores in [(a, sa), (union, sc)]:
        if not np.isclose(geom.intersection(gt).area/geom.union(gt).area, scores["iou2d"], atol=2e-6, rtol=0):
            raise ValueError("Stored footprint and reported IoU differ")
    x0,y0,x1,y1 = unary_union([gt,a,union]).bounds
    margin = .12*max(x1-x0,y1-y0)
    side_colors = ("#197988", "#bb6c27")
    with plt.rc_context({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False,
                         "axes.labelcolor": INK, "text.color": INK}):
        fig, axes = plt.subplots(1, 3, figsize=(10.1, 6.7))
        fig.subplots_adjust(left=.07, right=.985, top=.80, bottom=.28, wspace=.22)
        fig.text(.07,.955, f"开口分区的四机位估计   {uid}", fontsize=17, weight="bold")
        fig.text(.07,.905, "训练个例，几何提案，未训练收益门控", fontsize=11.5)
        titles = ["四个独立机位与预测开口", "A   整房估计", "C_raw   自动分组估计"]
        for idx, (ax, title) in enumerate(zip(axes, titles)):
            ax.set(xlim=(x0-margin,x1+margin), ylim=(y0-margin,y1+margin), aspect="equal")
            ax.set_axisbelow(True)
            ax.grid(color="#e5e9eb", linewidth=.6)
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(6, integer=True))
            ax.tick_params(colors="#526372", labelsize=8, length=2)
            for spine in ax.spines.values():
                spine.set_color("#c4cdd2")
            ax.set_title(title, loc="left", fontsize=12.2, weight="bold", pad=9)
            if idx == 1:
                for p in _pieces(a):
                    ax.fill(*p.exterior.xy, c="#c8ddd7", zorder=2)
                _outline(ax, a, color=ORANGE, lw=2.0, zorder=5)
            elif idx == 2:
                for i, p in enumerate(parts):
                    ax.fill(*p.exterior.xy, c=PARTS[i], alpha=.67, zorder=2)
                    _outline(ax, p, color=side_colors[i], lw=1.1, zorder=4)
                for p in _pieces(overlap):
                    ax.fill(*p.exterior.xy, facecolor="none", edgecolor="#79857c", hatch="///", lw=0, zorder=3)
                _outline(ax, union, color=ORANGE, lw=2., zorder=5)
            _outline(ax, gt, color=INK, lw=1.45, ls=(0,(4,2.6)), zorder=6)
            if idx != 1:
                ax.plot(*segment.T, color=PURPLE, lw=2.7, marker="|", markersize=5, zorder=7)
            for i, members in enumerate(groups):
                points = centers[members]
                ax.scatter(*points.T, s=31, marker=("o","^")[i], c=side_colors[i],
                           edgecolor="white", linewidth=.6, zorder=8)
                if idx == 0:
                    for j in members:
                        # Adjacent camera labels sit on opposite sides of their pair.
                        offset = 5 if centers[j,0] >= points[:,0].mean() else -5
                        ax.annotate(ids[j].split("_")[-1], centers[j], xytext=(offset,4),
                                    ha="left" if offset>0 else "right", textcoords="offset points",
                                    fontsize=9.5, weight="bold", zorder=9)
            if idx == 0:
                ax.set_ylabel("Y（m）", fontsize=9)
                label = "   ".join("组" + str(i+1) + "  " + "、".join(ids[j].split("_")[-1] for j in g)
                                   for i,g in enumerate(groups))
            else:
                score = sa if idx == 1 else sc
                label = f"平面 IoU {_percent(score['iou2d'])}   多估 {score['extra_area_m2']:.2f} m²"
            ax.set_xlabel("X（m）\n" + label, fontsize=9)
        gain = 100*(sc["iou2d"]-sa["iou2d"])
        change = "下降" if gain<0 else "提升"
        fig.text(.07,.123, f"分区后平面 IoU {change} {abs(gain):.2f} 个百分点。"
                 f"斜线区域为两份子区预测的重叠，共 {overlap.area:.2f} m²。", fontsize=10.8)
        legend = [Line2D([],[],ls="--",color=INK,label="整房真值"),
                  Line2D([],[],lw=2,color=ORANGE,label="预测外轮廓"),
                  Line2D([],[],lw=2.6,color=PURPLE,label="预测开口"),
                  Line2D([],[],ls="",marker="o",color=side_colors[0],label="组1机位"),
                  Line2D([],[],ls="",marker="^",color=side_colors[1],label="组2机位")]
        fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.5,.035),ncol=5,frameon=False,fontsize=10)
        output = Path(output)
        output.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(output, dpi=185, bbox_inches="tight", pad_inches=.18, facecolor="white",
                    metadata={"Description": f"ZInD {uid}. Training geometric proposal before gating. Contract {record['contract']}."})
        plt.close(fig)
    return output


def paired_summary(summary_path, output):
    """Forest plot of within-room deltas. No individual test records are read."""
    summary = json.loads(Path(summary_path).read_text())
    if summary.get("baseline") != "A" or summary.get("protocol") != "natural":
        raise ValueError("Expected a natural four-view report with baseline A")
    cover = summary.get("formal_gate", {}).get("coverage", {})
    split = summary["split"]
    if split == "test" and (cover.get("planned") is None or cover["planned"] != cover.get("recorded")):
        raise ValueError("Full test coverage ledger and all room records required")
    method_names = {
        "B": "B　机位距离分组", "C": "C　自动开口门控",
        "D": "D　标注子区分组", "E_whole": "E　1D 整房拟合"}
    scopes = {"all":"全部四机位房间", "primary_unseen":"主分析 · 未展示住宅的共轴双区复杂房",
              "simple":"简单房间"}
    strata = summary["strata"]
    limits = [0.]
    for scope in scopes:
        for arm in method_names:
            m = strata.get(scope, {}).get("paired", {}).get(arm, {}).get("iou2d", {})
            if m.get("delta") is not None:
                limits.extend(100*float(v) for v in (m.get("ci95") or [m["delta"]]))
                limits.append(100*float(m["delta"]))
    low, high = min(limits), max(limits)
    pad = max(1., .1*(high-low))
    split_name = {"train":"训练集", "val":"验证集", "test":"测试集"}.get(split, split)
    context = (split_name + "全量四机位清单" if cover.get("planned") == cover.get("recorded") and
               cover.get("planned") is not None else split_name + "局部样本")
    with plt.rc_context({"font.family":["Noto Sans CJK JP", "DejaVu Sans"],
                         "axes.unicode_minus":False, "text.color":INK}):
        fig, axes = plt.subplots(3, 2, figsize=(11.5, 9), gridspec_kw={"width_ratios":[1.02,1.03]})
        fig.subplots_adjust(top=.817, bottom=.174, left=.168, right=.986, hspace=.70, wspace=.09)
        fig.text(.045,.951,"四机位布局估计的整房平面 IoU 差值",fontsize=19,weight="bold")
        fig.text(.045,.905,context + f"　·　基准 A 为整房 PolyLayout　·　室内平面面积交并比",fontsize=11)
        fig.text(.54,.855,"同组 A → 该方法均值",fontsize=10,weight="bold")
        fig.text(.705,.855,"配对差值及 95% 区间（百分点）",fontsize=10,weight="bold")
        fig.text(.955,.855,"房间 / 住宅",fontsize=10,weight="bold",ha="center")
        for group_idx,(scope, title) in enumerate(scopes.items()):
            forest, table = axes[group_idx]
            data = strata.get(scope, {})
            arms = data.get("arms", {})
            a = arms.get("A", {})
            ma = a.get("metrics", {}).get("iou2d", {})
            forest.set_title(f"{title}　 A 均值 {_percent(ma.get('mean'))}（{ma.get('n',0)} 房）",
                             fontsize=10.4, weight="bold", loc="left", pad=7)
            positions = [3,2,1,0]
            forest.set(xlim=(low-pad, high+pad), ylim=(-.52,3.48))
            forest.set_yticks(positions)
            forest.set_yticklabels(list(method_names.values()), fontsize=9.7)
            forest.tick_params(axis="y", length=0, pad=7)
            forest.tick_params(axis="x", colors="#526372", labelsize=8, length=3)
            forest.grid(axis="x", color="#e2e8eb", lw=.7)
            forest.axvline(0, color="#5e6c74", linestyle="--", lw=1., zorder=2)
            for spine in ("top","right","left"):
                forest.spines[spine].set_visible(False)
            forest.spines["bottom"].set_color("#c5cfd2")
            table.set(xlim=(0,1),ylim=forest.get_ylim())
            table.axis("off")
            for y,arm in zip(positions,method_names):
                m = data.get("paired", {}).get(arm, {}).get("iou2d", {})
                absolute = arms.get(arm, {}).get("metrics", {}).get("iou2d", {})
                n, houses = m.get("n",0), m.get("houses",0)
                means = "—"
                if n and n == absolute.get("n") and m.get("delta") is not None:
                    arm_mean = absolute["mean"]
                    means = _percent(arm_mean-m["delta"]) + " → " + _percent(arm_mean)
                table.text(.09,y,means,ha="center",va="center",fontsize=9.8)
                label = "—"
                if m.get("delta") is not None:
                    d = 100*m["delta"]
                    label = f"{d:+.2f}"
                    interval = m.get("ci95")
                    color = TEAL if arm == "C" else "#425767"
                    if interval is not None:
                        lower, upper = [100*v for v in interval]
                        forest.hlines(y, lower, upper, lw=2, color=color, zorder=3)
                        forest.vlines([lower,upper], y-.09, y+.09, lw=1, color=color, zorder=3)
                        label += f"   [{lower:+.2f}, {upper:+.2f}]"
                    else:
                        label += "   [不可估]"
                    forest.scatter([d],[y],marker="D" if arm=="C" else "o",color=color,s=34,zorder=4)
                table.text(.52,y,label,ha="center",va="center",fontsize=10)
                table.text(.94,y,f"{n} / {houses}",ha="center",va="center",fontsize=10)
        axes[-1,0].set_xlabel("相对整房 A 的平面 IoU 差值（百分点）", fontsize=10.3)
        fig.text(.045,.091,"每行使用该方法与 A 均可评分的相同房间。D 仅覆盖能以标注唯一确定两组机位的房间。",fontsize=9.6)
        fig.text(.045,.054,"点为逐房配对差的均值，横线为按住宅重采样的 95% 区间。单户无法估计区间，破折号表示无可用数值。",fontsize=9.6)
        output = Path(output)
        output.parent.mkdir(exist_ok=True, parents=True)
        meta = {"Description": f"ZInD {split} paired room-level 2D IoU; {summary.get('bootstrap')} house-cluster bootstrap replicates."}
        fig.savefig(output, dpi=185, bbox_inches="tight", pad_inches=.20, facecolor="white",metadata=meta)
        plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gate", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--training-split-proposal", action="store_true")
    modes.add_argument("--paired-summary", action="store_true", help="Read the natural protocol summary.json")
    args = parser.parse_args()
    if args.paired_summary:
        print(paired_summary(args.record, args.output))
    elif args.training_split_proposal:
        print(raw_split_comparison(args.record, args.output))
    else:
        print(comparison(args.record, args.output, args.gate))


if __name__ == "__main__":
    main()
