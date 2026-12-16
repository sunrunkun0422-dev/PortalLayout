"""Plot the original failure, ablations and floor changes from immutable predictions."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from portallayout.continuation import verify
from portallayout.continuation.inputs import ROOT, SEEDS, load, read, old, groups
from portallayout.continuation.reprojection import first_hits
from portallayout.continuation.reporting import NAMES, MODES
from tools.plot_continuation_floor import floor, paint, INK, BLUE, MISS, EXCESS, MUTED, text
from tools.report_spatial_study import OUT, write_csv

FLOOR = "0528/floor_01"
UID = FLOOR + "/complete_room_01"
RED = "#b94a38"
plt.rcParams.update(
    {"text.color": INK, "axes.labelcolor": INK, "ytick.color": MUTED, "xtick.color": MUTED}
)


def shape_panel(ax, g, sample, box, highlight=False):
    gt = Polygon(sample["polygon"])
    paint(ax, g.intersection(gt), "#dcf2ef")
    paint(ax, gt.difference(g), MISS)
    paint(ax, g.difference(gt), EXCESS)
    ax.plot(*gt.exterior.xy, color=INK, lw=1.1, ls="--")
    ax.plot(*g.exterior.xy, color=BLUE, lw=1.6)
    ax.scatter(*sample["centers"].T, s=13, color=INK, ec="white", lw=0.5, zorder=5)
    if highlight:
        i = list(sample["view_ids"]).index("pano_16")
        center = sample["centers"][i]
        end = center + sample["rays"][i, [4, 11]] * 11.5
        ax.fill(*np.vstack([center, end]).T, color=RED, alpha=0.18)
        ax.scatter(*center, s=55, color=RED, ec="white", zorder=6)
    x, y, a, b = box
    ax.set(xlim=(x - 0.45, a + 0.45), ylim=(y - 0.45, b + 0.45), aspect="equal")
    ax.axis("off")


def room_case():
    from tools.score_spatial_rooms import infer, evaluate

    sample = load(UID, "all")
    seed = SEEDS[0]
    run = read(ROOT / f"frozen/all/frozen_{seed}.json")["rows"][UID]
    i = list(sample["view_ids"]).index("pano_16")
    model = evaluate.load_model(old.ROOT, f"T2_{seed}", "cpu")
    d = infer(model, {UID: sample}, "cpu")[UID]
    corrected, mask, traces = verify.verify(sample, d, read(ROOT / "gate.json")["minimum"])
    if np.argwhere(mask).tolist() != run["audit"]["columns"]:
        raise ValueError("CPU replay and original mask differ")
    keys = ["base", "fixed", "rebuilt", "adaptive"]
    names = [
        "跨视图深度融合",
        "＋核验修正＋固定拓扑",
        "＋核验修正＋重新初始化",
        "＋核验＋自适应拓扑",
    ]
    polys = [Polygon(run[k]["polygons"][0]) for k in keys]
    bounds = unary_union(polys + [Polygon(sample["polygon"])]).bounds
    hits = first_hits(sample, run["adaptive"]["polygons"][0])
    order = np.arange(4, 12)
    rows = []
    for j in order:
        rows.append(
            dict(
                列=int(j),
                真值米=sample["gt"][i, j],
                近端米=sample["near"][i, j],
                远端米=sample["far"][i, j],
                融合米=d[i, j],
                近墙支持=traces["near_wall"][i, j],
                近墙前方可通行=traces["near_free"][i, j],
                远墙支持=traces["far_wall"][i, j],
                修正米=corrected[i, j],
                触发=mask[i, j],
                最终轮廓米=hits[i, j],
            )
        )
    write_csv(OUT / "ray_trace.csv", rows)
    fig = plt.figure(figsize=(15, 7.5))
    text(fig, 0.035, 0.94, "虚假延伸在跨视图核验后是否消失？", 19, weight="bold")
    text(
        fig,
        0.035,
        0.88,
        "住宅 0528  ·  一层 01 房  ·  全部 22 个机位  ·  冻结骨架  ·  种子 123    /    虚线为标注，蓝色为多估，橙色为漏估，红点为 16 号机位",
        11,
        MUTED,
    )
    for j, g in enumerate(polys):
        x = 0.025 + j * 0.245
        ax = fig.add_axes([x, 0.53, 0.23, 0.25])
        shape_panel(ax, g, sample, bounds, True)
        text(fig, x + 0.115, 0.80, names[j], 11.5, weight="bold", ha="center")
        text(
            fig,
            x + 0.115,
            0.507,
            "IoU  %.2f%%   ·   %d 个顶点"
            % (100 * run[keys[j]]["iou2d"], len(g.exterior.coords) - 1),
            10,
            BLUE,
            ha="center",
        )
    ax = fig.add_axes([0.06, 0.115, 0.51, 0.30])
    for values, label, color, ls in [
        (d, "融合墙距", RED, "o-"),
        (hits, "最终轮廓墙距", BLUE, "s-"),
        (sample["gt"], "标注墙距", INK, "--"),
        (sample["near"], "近端候选", "#b27b26", ".-"),
    ]:
        ax.plot(order, values[i, order], ls, label=label, color=color, lw=1.75, ms=5)
    ax.set(xlabel="16 号全景的环形序列列号", ylabel="墙距（米）", xticks=order, ylim=(0, 15))
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    ax.legend(frameon=False, ncol=4, fontsize=9, loc="lower center")
    text(fig, 0.625, 0.414, "独立机位投票", 13, weight="bold")
    for idx, (title, values) in enumerate(
        [
            ("列号", order),
            ("近墙支持", traces["near_wall"][i, order]),
            ("可通行反证", traces["near_free"][i, order]),
            ("远墙支持", traces["far_wall"][i, order]),
            ("实际修正", mask[i, order]),
        ]
    ):
        y = 0.36 - 0.046 * idx
        text(fig, 0.625, y, title, 10, MUTED)
        for j, v in enumerate(values):
            text(
                fig,
                0.713 + 0.034 * j,
                y,
                str(int(v)),
                10,
                RED if idx == 2 and v else INK,
                ha="center",
            )
    text(fig, 0.625, 0.093, "满足支持且没有反证的列必须相邻。", 10.5, BLUE, weight="bold")
    text(
        fig,
        0.625,
        0.05,
        "八列中实际修正 %d 列，最终轮廓仍有 %d 列多估超过两米。"
        % (mask[i, order].sum(), (hits[i, order] - sample["gt"][i, order] > 2).sum()),
        10.5,
    )
    fig.savefig(OUT / "ray_trace.png", dpi=155)
    plt.close(fig)


def target_cases():
    uids = sorted(groups()["target_test"])
    methods = ["base", "adaptive"]
    runs = [read(ROOT / f"frozen/four/frozen_{seed}.json")["rows"] for seed in SEEDS]

    def score(u, k):
        return np.mean([run[u][k]["iou2d"] for run in runs]) * 100

    uids.sort(key=lambda u: score(u, "adaptive") - score(u, "base"), reverse=True)
    fig, axes = plt.subplots(3, 6, figsize=(16, 9))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.82, bottom=0.064, hspace=0.44, wspace=0.16)
    text(fig, 0.025, 0.942, "无开口记录复杂房  /  固定四机位的全部 18 间", 19, weight="bold")
    text(
        fig,
        0.025,
        0.88,
        "跨视图深度融合  →  跨视图深度融合＋跨视图核验＋自适应拓扑    ·    数值为三个种子的平均 IoU，轮廓取种子 123，按平均增益排序",
        11,
        MUTED,
    )
    for u, ax in zip(uids, axes.ravel()):
        sample = load(u, "four")
        left, right = [Polygon(runs[0][u][k]["polygons"][0]) for k in methods]
        shape_panel(
            ax, right, sample, unary_union([left, right, Polygon(sample["polygon"])]).bounds
        )
        ax.plot(*left.exterior.xy, color=RED, lw=1, ls=":")
        a, b = [score(u, k) for k in methods]
        h, f, r = u.split("/")
        ax.set_title(f"{h}  /  {int(f[-2:])} 层 {r[-2:]} 房", fontsize=10.5, weight="bold")
        ax.text(
            0.5,
            -0.106,
            f"{a:.2f}%  →  {b:.2f}%",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color=BLUE if b - a > 0.005 else RED if a - b > 0.005 else MUTED,
            fontsize=10,
        )
    text(
        fig,
        0.025,
        0.022,
        "深色虚线为标注，红色点线为骨架，绿色实线为核验后的轮廓。蓝色为多估区域，橙色为漏估区域。各房独立缩放。",
        10,
        MUTED,
    )
    fig.savefig(OUT / "target_rooms.png", dpi=145)
    plt.close(fig)


def floors():
    seed = SEEDS[0]
    row = read(ROOT / f"floors/{seed}.json")["rows"][FLOOR]
    selected = read(ROOT / "floors/index.json")["selected"]
    geometry = {}
    for k, m in row["methods"].items():
        geometry[k] = {u[-2:]: Polygon(p) for u, p in m["polygons"].items()}
    gt, cams = {}, {}
    for u in row["diagnostics"]:
        s = load(u, "all")
        cams[u[-2:]] = s["centers"]
    from portallayout.continuation.inputs import inventory

    full = inventory()
    for u in row["diagnostics"]:
        gt[u[-2:]] = Polygon(full[u]["room_polygon"])
    if len(gt) != 9 or row["single"]:
        raise ValueError("This casebook expects nine multi-view rooms")
    box = unary_union([*gt.values(), *(p for r in geometry.values() for p in r.values())]).bounds
    fig, axes = plt.subplots(2, 3, figsize=(15, 11.2))
    fig.subplots_adjust(left=0.022, right=0.978, top=0.835, bottom=0.06, wspace=0.08, hspace=0.28)
    text(fig, 0.031, 0.952, "整层几何优化  /  住宅 0528 一层", 20, weight="bold")
    text(
        fig,
        0.031,
        0.902,
        NAMES[selected]
        + "＋跨视图核验＋自适应拓扑    ·    种子 123    ·    已知房间归属和位姿    ·    %d 个机位"
        % sum(map(len, cams.values())),
        11,
        MUTED,
    )
    floor(axes[0, 0], gt, gt, cams, box, "truth")
    axes[0, 0].set_title("标注平面与相机", weight="bold")
    for ax, k in zip(axes.ravel()[1:5], MODES):
        m = row["methods"][k]
        floor(ax, geometry[k], gt, cams, box, "overlay", True)
        ax.set_title(MODES[k], weight="bold")
        ax.text(
            0.5,
            -0.03,
            "整层 IoU %.2f%%    重叠 %.2f m²    漏估 %.2f m²"
            % (m["floor_iou"] * 100, m["overlap"], m["missed"]),
            transform=ax.transAxes,
            ha="center",
            fontsize=10,
            color=MUTED,
        )
    floor(axes[1, 2], geometry["joint"], gt, cams, box, "diff")
    axes[1, 2].set_title("重叠抑制＋共墙约束的误差分布", weight="bold")
    text(
        fig,
        0.029,
        0.023,
        "虚线为标注，斜线为房间重叠。右下图中蓝色为多估，橙色为漏估。所有面板采用相同比例。",
        10,
        MUTED,
    )
    fig.savefig(OUT / "floor_comparison.png", dpi=150)
    plt.close(fig)


def effects():
    report = read(OUT / "summary.json")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.subplots_adjust(left=0.24, right=0.97, top=0.737, bottom=0.15, wspace=0.21)
    text(fig, 0.033, 0.93, "复杂房间的配对增益  /  固定四机位与全部机位", 18, weight="bold")
    text(
        fig,
        0.033,
        0.855,
        "点为逐房平均 IoU 差值，横线为按住宅重采样的 95% 区间。每间房先平均三个种子。正值代表改善。",
        11,
        MUTED,
    )
    pairs = [
        ("frozen", "frozen>frozen_adaptive", "冻结骨架＋核验与拓扑选择"),
        ("learned", "backbone>reliable", "重训骨架＋候选可靠性监督"),
        ("learned", "backbone>interface", "重训骨架＋分界语义监督"),
        ("learned", "reliable>combined", "候选可靠性监督＋分界语义监督"),
        ("learned", "shifted>combined", "错位分界监督换为真实分界监督"),
        ("learned", "combined>combined_adaptive", "双监督骨架＋核验与拓扑选择"),
        ("learned", "backbone>combined_adaptive", "重训骨架＋双监督＋核验与拓扑选择"),
    ]
    for c, (ax, key, title) in enumerate(
        zip(
            axes,
            ["complex", "target_test"],
            ["全部复杂房  ·  268 间", "无开口记录复杂房  ·  18 间"],
        )
    ):
        for code, label, color, offset in [
            ("four", "固定四机位", BLUE, 0.14),
            ("all", "全部机位", "#c26834", -0.14),
        ]:
            for i, (stage, contrast, _) in enumerate(pairs):
                stat = report["rooms"][stage + "/" + code]["strata"][key]["effects"][contrast][
                    "iou2d"
                ]
                lo, hi = np.array(stat["ci95"]) * 100
                ax.plot([lo, hi], [-i + offset] * 2, c=color, lw=1.75)
                ax.scatter(
                    [100 * stat["delta"]],
                    [-i + offset],
                    s=29,
                    c=color,
                    label=label if not i else None,
                )
        ax.axvline(0, color=MUTED, ls="--", lw=0.9)
        ax.set_yticks(-np.arange(len(pairs)))
        ax.set_yticklabels([p[2] for p in pairs] if not c else [""] * len(pairs))
        ax.set_title(title, weight="bold", pad=14)
        ax.grid(axis="y", lw=0.5, alpha=0.24)
        ax.tick_params(axis="y", length=0, pad=10)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.set_xlabel("交并比变化（百分点）")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), frameon=False, ncol=2)
    text(
        fig,
        0.032,
        0.035,
        "两图横轴范围不同。测试房已用于上一轮诊断，本轮区间用于描述波动。",
        10,
        MUTED,
    )
    fig.savefig(OUT / "paired_effects.png", dpi=155)
    plt.close(fig)


def seed_panel():
    sample = load(UID, "all")
    names = ["冻结骨架", "冻结骨架＋核验与拓扑选择", "双监督骨架", "双监督骨架＋核验与拓扑选择"]
    cells = []
    for seed in SEEDS:
        row = []
        for stage, arm in [("frozen", "frozen"), ("learned", "combined")]:
            data = read(ROOT / f"{stage}/all/{arm}_{seed}.json")["rows"][UID]
            row.extend([data["base"], data["adaptive"]])
        cells.append(row)
    bounds = unary_union(
        [Polygon(x["polygons"][0]) for row in cells for x in row] + [Polygon(sample["polygon"])]
    ).bounds
    fig, axes = plt.subplots(3, 4, figsize=(15, 9))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.807, bottom=0.085, hspace=0.27, wspace=0.11)
    text(fig, 0.03, 0.942, "同一间房在不同训练种子下的延伸误差", 19, weight="bold")
    text(
        fig,
        0.03,
        0.884,
        "住宅 0528  ·  一层 01 房  ·  22 个机位    /    双监督为候选可靠性监督与分界语义监督。红点标出 16 号机位。",
        11,
        MUTED,
    )
    i = list(sample["view_ids"]).index("pano_16")
    rows = []
    for j, row in enumerate(cells):
        for col, record in enumerate(row):
            ax = axes[j, col]
            p = record["polygons"][0]
            shape_panel(ax, Polygon(p), sample, bounds, True)
            if not col:
                ax.text(
                    -0.16,
                    0.5,
                    "种子\n" + str(SEEDS[j]),
                    ha="center",
                    transform=ax.transAxes,
                    va="center",
                    weight="bold",
                )
            if not j:
                ax.set_title(names[col], pad=14, weight="bold", size=11)
            excess = first_hits(sample, p)[i, 4:12] - sample["gt"][i, 4:12]
            rows.append(
                dict(
                    种子=SEEDS[j],
                    方法=names[col],
                    交并比=record["iou2d"],
                    八列最大多估米=float(max(0, excess.max())),
                    超过两米列数=int((excess > 2).sum()),
                    越界面积比=record["external"],
                )
            )
            ax.text(
                0.5,
                -0.073,
                "IoU %.2f%%    最大多估 %.2f m" % (record["iou2d"] * 100, max(0, excess.max())),
                transform=ax.transAxes,
                ha="center",
                va="center",
                size=10,
                color=MUTED,
            )
    text(
        fig,
        0.03,
        0.028,
        "最大多估按第 4 至 11 列的最终轮廓墙距计算。各图同一比例，深色虚线为标注，蓝色为多估，橙色为漏估。",
        10,
        MUTED,
    )
    fig.savefig(OUT / "seed_comparison.png", dpi=150)
    plt.close(fig)
    write_csv(OUT / "case_seeds.csv", rows)


if __name__ == "__main__":
    room_case()
    target_cases()
    floors()
    effects()
    seed_panel()
