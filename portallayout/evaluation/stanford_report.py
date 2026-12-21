"""Offline paired-room inspector and static chart, using the scored XY plans."""
import csv
import json
from pathlib import Path

import numpy as np
from portallayout.evaluation.stanford_compare import DEST, RUN, read

INK = "#173143"
MUTED = "#536977"
PORTAL = "#00796f"
POLY = "#c05519"


def inspector(total, detail):
    with (DEST/"rooms.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(detail) == total["rooms"]
    for room, row in zip(detail, rows):
        assert row["scene"] == room["scene"]
        for key in ("iou2d","iou3d"):
            for name in ("portal","poly","delta"):
                k = name+"_"+key
                room[k] = float(row[k]) if row[k] else None
    template = Path(__file__).with_name("stanford_inspect.html").read_text()
    page = template.replace("__DATA__", json.dumps(detail, allow_nan=False)).replace("__TOTAL__",json.dumps(total))
    (DEST/"index.html").write_text(page)


def figure(summary, detail):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font_manager.fontManager.addfont(font_path)
    matplotlib.rcParams.update({"font.family":font_manager.FontProperties(fname=font_path).get_name(),
        "font.size":11, "text.color":INK, "axes.labelcolor":INK, "axes.titleweight":"bold",
        "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
        "axes.spines.bottom":False,"xtick.color":MUTED,"ytick.color":INK,"axes.unicode_minus":False})
    groups = summary["groups"]
    total = groups[0]
    fig = plt.figure(figsize=(14,9), facecolor="white")
    fig.text(.045,.941,"Stanford 双全景房间布局对照",fontsize=22,weight="bold")
    fig.text(.045,.896,"7 个分区  /  160 个长方体空间  /  已知米制位姿和房间归属  /  每房相同两个机位",color=MUTED,fontsize=12)
    fig.legend([Line2D([],[],lw=3,c=PORTAL),Line2D([],[],lw=3,c=POLY),
                Line2D([],[],lw=1.6,c=INK,ls='--')],["PortalLayout","PolyLayout","标注"],
               loc="upper right",bbox_to_anchor=(.97,.968),frameon=False,ncol=3)
    ax = fig.add_axes([.122,.506,.384,.312])
    cats = [total]+groups[1:8]
    vals = [r[p+"_iou2d"]*100 for r in cats for p in ("portal","poly")]
    ax.set_xlim(np.floor(min(vals)/5)*5-4,104)
    for i,r in enumerate(cats):
        a,b = [r[p+"_iou2d"]*100 for p in ("portal","poly")]
        ax.plot([a,b],[i,i],c="#c3cfd5",lw=2,zorder=1)
        for x,col in [(a,PORTAL),(b,POLY)]:
            ax.scatter([x],[i],c=col,s=44,zorder=2)
            sign = -1 if (x==min(a,b)) else 1
            ax.text(x+sign*.57,i,f"{x:.1f}",color=col,va="center",ha="right" if sign==-1 else "left",fontsize=10)
    ax.set_yticks(range(len(cats)),[("全部" if i==0 else r["group"].replace("area_","Area "))+
                  f'   ({r["rooms"]})' for i,r in enumerate(cats)])
    ax.set_ylim(len(cats)-.44,-.56)
    ax.grid(axis="x",color="#e4eaed")
    ax.tick_params(length=0,pad=7)
    fig.text(.045,.846,"各分区的房间平均平面 IoU（%）",weight="bold",fontsize=14)
    fig.text(.568,.846,"逐房配对结果",weight="bold",fontsize=14)
    for y,key,label in [(.777,"iou2d","平面 IoU"),(.682,"iou3d","三维 IoU")]:
        fig.text(.568,y,label,fontsize=13)
        for x,method,col in [(.69,"portal",PORTAL),(.79,"poly",POLY)]:
            fig.text(x,y,f'{total[method+"_"+key]:.2%}',fontsize=16,weight="bold",color=col)
        fig.text(.886,y,f'{total["delta_"+key]*100:+.2f} pp',fontsize=13)
        fig.text(.568,y-.036,f'共同有效 {total["common_"+key]} 间    ·    我方较高 {total["wins_"+key]} 间    ·    PolyLayout 较高 {total["losses_"+key]} 间',fontsize=10.5,color=MUTED)
    fig.text(.568,.58,'我方取三个冻结权重的指标均值，逐房独立拟合。',color=MUTED)
    fig.text(.568,.54,'PolyLayout 按分区联合优化，房间共享朝向。',color=MUTED)
    fig.text(.568,.50,'差值为我方减 PolyLayout，pp 表示百分点。',color=MUTED)
    fig.add_artist(Line2D([.045,.959],[.441,.441],transform=fig.transFigure,color="#d1dce0",lw=1))
    fig.text(.045,.393,"逐房轮廓",weight="bold",fontsize=14)
    fig.text(.156,.393,"按三种子平均平面 IoU 差排序，展示种子 123 的实际轮廓与得分。圆点为机位。",fontsize=11,color=MUTED)
    ordered=sorted([d for d in detail if d["delta_iou2d"] is not None],key=lambda d:d["delta_iou2d"])
    for j,(rank,txt) in enumerate([(0,"我方落后最多"),(.25,"差值第 25 百分位"),(.5,"差值中位附近"),(.75,"差值第 75 百分位"),(1,"我方领先最多")]):
        room = ordered[round(rank*(len(ordered)-1))]
        mid=.132+j*.184
        ax=fig.add_axes([mid-.082,.099,.164,.194])
        ax.set_aspect("equal")
        ax.axis("off")
        a,b = room["scores"]["portal_123"],room["scores"]["poly"]
        for ring,col in [(a["pred_xy"],PORTAL),(b["pred_xy"],POLY),(room["gt"],INK)]:
            if ring is None:
                continue
            x,y = np.asarray(ring+[ring[0]]).T
            ax.plot(x,y,c=col,ls='--' if col==INK else '-',lw=1.4 if col==INK else 2)
            if col!=INK:
                ax.fill(x,y,color=col,alpha=.06)
        ax.scatter(*np.asarray(room["centers"])[:,:2].T,c=INK,s=19,edgecolors="white",lw=.6,zorder=3)
        fig.text(mid,.344,txt,ha="center",weight="bold")
        fig.text(mid,.312,room["scene"].replace("area_","Area ").replace(":"," · "),ha="center",color=MUTED,fontsize=10)
        for pos,m,c in [(-.036,a,PORTAL),(.036,b,POLY)]:
            fig.text(mid+pos,.064,f'{m["iou2d"]:.2%}',ha="center",color=c,weight="bold")
    fig.text(.045,.016,"各房单独等比例显示，叠图保持相同米制坐标。完整逐房数据和种子切换见 index.html。",fontsize=9,color=MUTED)
    fig.savefig(DEST/"comparison.png",dpi=160)
    plt.close(fig)


def render():
    summary = read(DEST/"summary.json")
    detail = read(RUN/"detail.json")
    inspector(summary["groups"][0],detail)
    figure(summary,detail)
