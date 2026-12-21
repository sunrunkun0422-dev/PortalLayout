"""Summarize effect sizes on matched rooms without changing the locked methods."""
import csv
import gzip
from collections import defaultdict
from html import escape

import numpy as np

from portallayout.evaluation import round2_scores as scores, round2_statistics as stats


NAMES = {"test_4_room":"ZInD 测试 · 四图", "test_2_room":"ZInD 测试 · 双图",
         "calibration_4_room":"ZInD 校准 · 四图", "calibration_2_room":"ZInD 校准 · 双图",
         "stanford_2_room":"Stanford · 双图"}
METHODS = [("Z3/A7","Z3/A0"),("Z5/A7","Z5/A0"),("Z3/A7","Z3/C0"),("Z5/A7","Z5/C0"),
           ("Z3/A7","Z3/A4"),("Z3/A7","Z3/shift"),("Z3/A7","Z3/gaussian"),
           ("Z3/A7","Z3/single"),("Z3/rectangle","Z3/A0"),("Z3/A7","Poly/stock"),
           ("Z3/A4","Poly/room"),("Z5/A4","Poly/room")]


def distribution(rows,a,b):
    seeds=stats.SEEDS
    vals=[]
    for uid,methods in rows.items():
        if not {a,b}.issubset(methods):
            continue
        x,y=methods[a],methods[b]
        if all(s in x and (0 if b.startswith("Poly/") else s) in y for s in seeds):
            vals.append((uid,[x[s]-y[0 if b.startswith("Poly/") else s] for s in seeds]))
    if not vals:
        return None
    diff=np.array([d for u,d in vals])
    avg=diff.mean(1)
    lo,mid,hi=np.percentile(avg,[10,50,90])
    return dict(valid=len(vals),mean=float(avg.mean()),p10=float(lo),median=float(mid),p90=float(hi),
                worst=vals[avg.argmin()][0],worst_delta=float(avg.min()),
                best=vals[avg.argmax()][0],best_delta=float(avg.max()),
                **{"seed_"+str(k):float(d) for k,d in zip(seeds,diff.mean(0))})


def measure(out):
    with (out/"pairs.csv").open(encoding="utf-8-sig") as f:
        paired={(r["scope"],r["contrast"]):r for r in csv.DictReader(f)
                if r["subset"]=="all" and r["metric"]=="iou2d"}
    effects=[]
    for scope in NAMES:
        path=out/(scope+".csv.gz")
        if not path.exists():
            continue
        rows=defaultdict(lambda:defaultdict(dict))
        with gzip.open(path,"rt",encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["iou2d"]:
                    rows[r["uid"]][stats.key(r)][int(r["seed"])]=float(r["iou2d"])
        for a,b in METHODS:
            name=a+" - "+b
            item=distribution(rows,a,b)
            if item is None:
                continue
            ref=paired[scope,name]
            if int(ref["valid"])!=item["valid"] or abs(float(ref["delta"])-item["mean"])>1e-10:
                raise ValueError("Inconsistent paired scores "+scope+name)
            low,high=("omit_min","omit_max") if scope.startswith("stanford") else ("low","high")
            effects.append(dict(scope=scope,contrast=name,low=float(ref[low]),high=float(ref[high]),
                                wins=int(ref["wins"]),ties=int(ref["ties"]),losses=int(ref["losses"]),**item))
    return effects


def plot(out,rows):
    """A static figure for the paired A7 vs A0 difference, in percentage points."""
    rows=[r for r in rows if r["contrast"] in ("Z3/A7 - Z3/A0","Z5/A7 - Z5/A0")]
    if not rows:
        return
    limit=max(.10,np.ceil(max(abs(r[k]) for r in rows for k in ("low","high"))*1000)/10)
    mid=510
    x=lambda v:mid+235*v/limit
    bottom=126+len(rows)*44
    content=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{bottom+91}" viewBox="0 0 1100 {bottom+91}">',
             '<rect width="100%" height="100%" fill="#fff"/>',
             '<style>text{font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif;fill:#132b3b;font-size:15px}</style>']
    def label(left,y,value,css="",anchor="start"):
        content.append(f'<text x="{left}" y="{y}" text-anchor="{anchor}" style="{css}">{escape(value)}</text>')
    label(24,36,"完整精修相对原五候选的净变化", "font-size:24px;font-weight:bold")
    label(24,64,"每个房间先取三个训练种子的均值，再计算配对差。横轴为 2D IoU 百分点。")
    for pos,txt in ((24,"数据与预算"),(204,"模型"),(788,"均值与范围"),(996,"胜 / 负")):
        label(pos,99,txt,"font-weight:bold")
    for i in range(-2,3):
        k=limit*i/2
        pos=x(k)
        label(pos,99,"0" if not i else f"{k:+.2f}","","middle")
        color="#48586b" if i==0 else "#d8e3e7"
        content.append(f'<line x1="{pos}" y1="108" x2="{pos}" y2="{bottom}" stroke="{color}"/>')
    for i,r in enumerate(rows):
        y=135+44*i
        if not i%2:
            label(24,y+5,NAMES[r["scope"]])
        col="#007a6f" if r["contrast"].startswith("Z3") else "#8754ac"
        label(204,y+5,r["contrast"][:2],f"fill:{col};font-weight:bold")
        lo,d,hi=[100*r[k] for k in ("low","mean","high")]
        content.extend([f'<path d="M{x(lo)} {y} H{x(hi)}" stroke="{col}" stroke-width="3"/>',
                        f'<circle cx="{x(d)}" cy="{y}" r="5" fill="{col}"/>'])
        label(788,y+5,f"{d:+.3f}  [{lo:+.3f}, {hi:+.3f}]", "font-size:14px")
        label(996,y+5,f'{r["wins"]} / {r["losses"]}')
    label(24,bottom+29,"ZInD 横线为按住宅抽样的 95% 区间。Stanford 横线为每次剔除一区后的范围，不能作为置信区间。")
    label(24,bottom+55,"A7 使用完整墙距分布、图像边缘与房间组内方向。A0 保留同一模型的原始五候选解。")
    content.append("</svg>")
    (out/"effects.svg").write_text("\n".join(content))


def write(out):
    rows=measure(out)
    scores.csv_file(out/"effects.csv",rows)
    plot(out,rows)
