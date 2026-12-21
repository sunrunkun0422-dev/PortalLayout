"""Summarize frozen experiments with one vote per room, preserving seed pairing."""
from collections import defaultdict
import csv
from html import escape
from pathlib import Path
from statistics import mean

from portallayout.continuation import inputs
from portallayout.evaluation.benchmark_statistics import interval, TIE

ARMS = ("T2", "Z0", "Z1", "Z2", "narrow", "shift", "Z3", "Z4", "Z5", "Z6",
        "DINO_Z2", "DINO_Z3", "DINO_Z5", "DINO_Z6")
COMPARISONS = [("Z1","Z0"),("Z2","Z1"),("Z3","Z2"),("Z3","narrow"),("Z3","shift"),
               ("Z4","Z3"),("Z5","Z4"),("Z6","Z5"),("Z6","Z0"),("Z6","T2"),
               ("DINO_Z3","DINO_Z2"),("DINO_Z3","Z3"),("DINO_Z6","DINO_Z5"),("DINO_Z6","Z6")]
SPLITS = ("selection_2","selection_4","calibration_2","calibration_4","stanford_2")
CAPTION = ("ZInD 选型 · 双图", "ZInD 选型 · 四图", "ZInD 校准 · 双图", "ZInD 校准 · 四图",
           "Stanford 官方双图")
LABEL = dict(zip(ARMS,("历史 T2","重训 T2","多深度几何","单图列特征","窄带匹配","错位重训","宽带匹配",
                       "视图三态","独立穿越","有序穿越","DINO 单图","DINO 宽带","DINO 独立","DINO 有序")))


def _mean(xs):
    xs = list(xs)
    return mean(xs) if xs and all(x is not None for x in xs) else None


def samples(scores, arm, split):
    folder = scores
    if arm.startswith("DINO_"):
        folder, arm = folder/"dino", arm[5:]
    return {s: inputs.read(folder/f"{arm}_{s}"/(split+".json")) for s in inputs.SEEDS
            if (folder/f"{arm}_{s}"/(split+".json")).exists()}


def rooms(runs, seeds, key):
    ids = sorted(set.union(*(set(runs[s]) for s in seeds)))
    return {uid: _mean(runs[s].get(uid,{}).get(key) for s in seeds) for uid in ids}


def estimate(runs, split, arm):
    # Count unique rays once, then average their errors over the same seeds.
    s = list(runs)
    d = {k: rooms(runs, s, k) for k in ("one","five","n_valid","n_hard","rescued","damaged","mae_m")}
    ids = set.intersection(*(set(runs[i]) for i in s))
    valid = sum(d["n_valid"][u] for u in ids)
    hard = sum(d["n_hard"][u] for u in ids)
    def ratio(k, denom):
        return sum(d[k][u] for u in ids)/denom if denom else None
    def values(k):
        return [v for v in d[k].values() if v is not None]
    return dict(split=split, arm=arm, seeds=",".join(map(str,s)), n=len(d["one"]),
                n_one=len(values("one")), n_five=len(values("five")), one=_mean(values("one")),
                five=_mean(values("five")), rays=valid, hard=hard, rescue=ratio("rescued",hard),
                damage=ratio("damaged",valid-hard),
                mae_m=sum(d["mae_m"][u]*d["n_valid"][u] for u in ids if d["n_valid"][u])/valid
                if valid else None)


def contrast(left, right, split, key, name, seeds):
    common = {u:(left[u]-right[u]) for u in sorted(left.keys() & right.keys())
              if left[u] is not None and right[u] is not None}
    group = lambda u: u.split(":")[0] if split.startswith("stanford") else u.split("/")[0]
    groups = sorted({group(u) for u in common})
    omit = [mean(v for u,v in common.items() if group(u)!=g) for g in groups] if len(groups)>1 else []
    skip5 = [v for u,v in common.items() if group(u) not in ("area_5a","area_5b")]
    is_stanford = split.startswith("stanford")
    lo,hi = (None,None) if is_stanford else interval(list(common.items()))
    result = dict(split=split, name=name, fit=key, seeds=",".join(map(str,seeds)), n=len(left.keys()|right.keys()),
                  common=len(common), groups=len(groups), delta=_mean(common.values()), low=lo, high=hi,
                  omit_min=min(omit,default=None),omit_max=max(omit,default=None),
                  omit5=_mean(skip5) if is_stanford else None, wins=sum(v>TIE for v in common.values()),
                  ties=sum(abs(v)<=TIE for v in common.values()),losses=sum(v< -TIE for v in common.values()))
    return result,common


def summarize(scores):
    stats, pairs, per_seed, detailed, examples = [],[],[],[],[]
    for split in SPLITS:
        available = {arm:samples(scores,arm,split) for arm in ARMS}
        available = {k:v for k,v in available.items() if v}
        for arm,runs in available.items():
            stats.append(estimate(runs,split,arm))
            for s,r in runs.items():
                per_seed.append(estimate({s:r},split,arm))
                detailed.extend(dict(split=split,arm=arm,seed=s,uid=u,**{k:x[k] for k in
                      ("one","five","n_valid","n_hard","rescued","damaged","mae_m","failed","choice")})
                                for u,x in r.items())
        for a,b in COMPARISONS:
            if a not in available or b not in available:
                continue
            seeds = [s for s in inputs.SEEDS if s in available[a] and s in available[b]]
            if not seeds:
                continue
            for fit in ("one","five"):
                l, r = [rooms(available[k],seeds,fit) for k in (a,b)]
                row,common = contrast(l,r,split,fit,a+" − "+b,seeds)
                pairs.append(row)
                if fit == "five" and common and (a,b) in [("Z1","Z0"),("Z3","Z2"),("Z6","Z5"),("DINO_Z6","Z6")]:
                    run = seeds[0]
                    for u in (max(common,key=common.get), min(common,key=common.get)):
                        examples.append((row, u, run, a, b, available[a][run][u],available[b][run][u],common[u]))
        if split == "stanford_2" and available:
            with (inputs.dataset.PROJECT/"experiments/stanford_comparison/rooms.csv").open(encoding="utf-8-sig") as f:
                original = {r["scene"]:r for r in csv.DictReader(f)}
            for arm,runs in available.items():
                for ref in ("C1","PolyLayout"):
                    old = {u:float(r["poly_iou2d"]) if ref!="C1" else
                           mean(float(r[f"portal_{s}_iou2d"]) for s in runs) for u,r in original.items()}
                    for fit in ("one","five"):
                        pairs.append(contrast(rooms(runs,runs,fit),old,split,fit,arm+" − "+ref,runs)[0])
    return stats, pairs, per_seed, detailed, examples


def _csv(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        if rows:
            w = csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def fmt(x):
    return "—" if x is None else f"{x*100:.3f}"


def example(e):
    row,u,seed,a,b,left,right,delta = e
    contours = [left["gt_xy"],right["xy"],left["xy"]]
    coords = [p for xy in contours if xy for p in xy]
    xx,yy = zip(*coords)
    scale = min(244/max(.001,max(xx)-min(xx)),170/max(.001,max(yy)-min(yy)))
    cx,cy = (min(xx)+max(xx))/2,(min(yy)+max(yy))/2
    svg = '<svg viewBox="0 0 270 196">'
    for xy,color,dash in zip(contours,("#17253b","#c66024","#007b79"),("","6,4","")):
        if xy:
            pts = " ".join(f"{135+(x-cx)*scale:.1f},{98-(y-cy)*scale:.1f}" for x,y in xy)
            svg += f'<polygon points="{pts}" stroke="{color}" stroke-width="2.3" stroke-dasharray="{dash}" fill="{color}" fill-opacity=".05"/>'
    return (f'<article><b>{escape(u)}</b><br>{row["name"]}　{delta*100:+.2f} 点（种子均差）'
            f'{svg}</svg><small>种子 {seed}　{b} {fmt(right["five"])} → {a} {fmt(left["five"])}</small></article>')


def write(scores, out, pilot=False):
    stats,pairs,seeds,detail,examples = summarize(scores)
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in zip(("summary","pairs","seeds","rooms"),(stats,pairs,seeds,detail)):
        _csv(out/(name+".csv"), rows)
    header = "小样本预实验" if pilot else "全量重训与冻结参照"
    note = ("训练清单前 128 房，种子 123，3 轮，共 12 次更新。仅在 103 房选型集测量早期学习，旧基线尚未收敛。"
            if pilot else "ZInD 训练 1,722 房，每种子 60 轮。每个对照使用双方已完成的共同种子，满 3 个种子才汇总为最终均值。T2 为历史权重，曾用全部 210 房选型。")
    lines = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>PortalLayout 模块对照</title>
<style>body{margin:auto;padding:3vw;max-width:1150px;color:#182a40;background:#f6f7f9;
font:16px/1.7 system-ui,sans-serif}h1,h2{line-height:1.3}h2{margin-top:2em;border-top:2px solid #163c51;padding-top:1em}
small{color:#415d73}a{color:#006a6b}section{overflow:auto}table{background:white;border-collapse:collapse;
width:100%;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:.45em .8em;text-align:right;
border-bottom:1px solid #d9dfe6}th{color:white;background:#1e4157}td:first-child,th:first-child{text-align:left}
.grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(295px,1fr))}
article{padding:1em;background:#fff;font-size:14px}svg{display:block;width:100%;max-height:220px}
nav{display:flex;gap:1.3em;flex-wrap:wrap}.plus{color:#006f59}.minus{color:#a44621}</style>''',
             '<small>PORTALLAYOUT　/　ROUND 01</small><h1>'+header+'</h1><p>'+note+'</p>',
             '<p>已知房间分组和米制相机位姿。逐房平面 IoU 以百分数表示，差以百分点表示。每种子先按双图、四图单次 IoU 均值选同一轮，再逐房跨种子平均。只列已完成评分的模型。</p>',
             '<nav><a href="summary.csv">汇总</a><a href="pairs.csv">配对差</a><a href="seeds.csv">各个种子</a><a href="rooms.csv">逐房记录</a></nav>',
             '<p>双错指近端和远端误差都超过 25 厘米。挽回率按双错射线计，破坏率按原本至少一端正确的射线计。MAE 按有效射线计。五次拟合使用同样的采样和评分函数。</p>']
    for split in SPLITS:
        group = [row for row in stats if row["split"]==split]
        if not group:
            continue
        lines.append(f'<h2>{CAPTION[SPLITS.index(split)]}</h2>')
        if split == "stanford_2":
            lines.append('<p>原版 PolyLayout 与旧系统 C1 为历史参照，区域敏感性取逐一去掉一个区后的范围。历史上已经查看过这组结果。</p>')
        lines.append('<section><table><tr><th>方法</th><th>种子</th><th>一次 / 五次 / 总房</th><th>一次 IoU</th><th>五次 IoU</th><th>MAE 厘米</th><th>挽回 %</th><th>破坏 %</th></tr>')
        for x in group:
            lines.append(f'<tr><td>{x["arm"]}　{LABEL[x["arm"]]}</td><td>{x["seeds"]}</td><td>{x["n_one"]} / {x["n_five"]} / {x["n"]}</td>'+
                         ''.join('<td>'+fmt(x[k])+'</td>' for k in ("one","five","mae_m","rescue","damage"))+'</tr>')
        lines.append('</table></section>')
        subset = [row for row in pairs if row["split"]==split]
        if not subset:
            continue
        title = "留一区范围" if split=="stanford_2" else "住宅重采样 95% 区间"
        lines.append(f'<h3>同房配对差</h3><section><table><tr><th>方法差</th><th>拟合</th><th>共同种子</th><th>房间</th><th>平均差</th><th>{title}</th><th>胜 / 平 / 负</th></tr>')
        for x in subset:
            lo,hi = ("omit_min","omit_max") if split=="stanford_2" else ("low","high")
            color = "plus" if (x["delta"] or 0)>0 else "minus"
            lines.append(f'<tr><td>{x["name"]}</td><td>{1 if x["fit"]=="one" else 5}</td><td>{x["seeds"]}</td>'+
                         f'<td>{x["common"]}/{x["n"]}</td><td class="{color}">{fmt(x["delta"])}</td>'+
                         f'<td>[{fmt(x[lo])}, {fmt(x[hi])}]</td><td>{x["wins"]} / {x["ties"]} / {x["losses"]}</td></tr>')
        lines.append('</table></section>')
        cases = [e for e in examples if e[0]["split"]==split]
        if cases:
            lines.append('<details open><summary>五次拟合下差值最大和最小的房间　深色为真值，橙色虚线为对照，青色为新方法</summary><div class="grid">')
            lines.extend(map(example,cases))
            lines.append("</div></details>")
    lines.append('<p><small>区间使用 5,000 次按住宅整组抽样。选型集区间用于诊断。跨数据集不合并。当前实验按房间评估，未重算整层并集。</small></p></html>')
    temporary = out/"index.tmp"
    temporary.write_text("\n".join(lines))
    temporary.replace(out/"index.html")
