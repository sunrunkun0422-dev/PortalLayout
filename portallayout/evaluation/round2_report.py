"""Chinese, continuously refreshed tables. No decisions use target-domain observations."""
import csv
import gzip
from datetime import datetime, timedelta, timezone

from portallayout.evaluation import benchmark_cases as bc, round2_scores as scores, round2_statistics as stats

SCOPES = {
    "stanford_2_room":"Stanford 双图 160 房", "expanded_room":"Stanford 全图 160 房",
    "test_2_room":"ZInD 测试双图 362 房", "test_4_room":"ZInD 测试四图 362 房",
    "strict_floor":"ZInD 严格双图 14 层 × 5 抽", "floors_floor":"ZInD 全图 248 层",
    "strict_room":"严格双图逐房", "floors_room":"全图逐房",
    "calibration_2_room":"ZInD 校准双图 107 房","calibration_4_room":"ZInD 校准四图 107 房",
    "selection_2_room":"ZInD 选型双图 103 房","selection_4_room":"ZInD 选型四图 103 房",
}


def fmt(value,scale=100,sign=False):
    return ("N/A" if value is None or value=="" else
            format(scale*float(value),"+.3f" if sign else ".3f"))


def bounds(row):
    for low,high in (("omit_min","omit_max"),("low","high")) if row.get("scope","").startswith(
            ("stanford","expanded")) else (("low","high"),("omit_min","omit_max")):
        if row.get(low) not in (None,""):
            return "["+fmt(row[low],sign=True)+", "+fmt(row[high],sign=True)+"]"
    return "N/A"


def crossing_poly(root,out,status):
    results=[]
    for name in scores.PAIRED:
        if not (status[name] and status["poly_"+name]):
            continue
        with gzip.open(out/(name+"_room.csv.gz"),"rt",encoding="utf-8-sig") as f:
            meta={r["uid"]:r for r in csv.DictReader(f) if r["model"]=="Poly" and r["arm"]=="room"}
        base={uid:{"iou2d":float(r["iou2d"]) if r["iou2d"] else None} for uid,r in meta.items()}
        for model in ("Z5","Z6"):
            for supervision in ("true","none","roll"):
                tag=model+"_"+supervision
                folders=[root/"crossing/scores"/(tag+"_"+str(s)) for s in stats.SEEDS]
                if not all((p/"evaluated.json").exists() for p in folders):
                    continue
                runs=[bc.read(p/(name+".json")) for p in folders]
                if not all(d.keys()==base.keys() for d in runs):
                    raise ValueError("Inconsistent crossing and Poly coverage "+name)
                left={u:{"iou2d":stats.mean((d[u]["five"] for d in runs),complete=True)} for u in meta}
                row=stats.contrast({"x":left,"p":base},meta,sorted(meta),{"x":1,"p":-1},
                                   "iou2d",name.startswith("stanford"))
                results.append(dict(scope=name,contrast=tag+" - Poly/room",**row))
    scores.csv_file(out/"crossing_poly.csv",results)
    return results


def crossing(root,out,status):
    folder=root/"crossing/tables"
    lines=["", "## 等先验穿越实验", "",
           f"完成训练和评分的组数为 {status['crossing']}/18。每个方法均需三个种子，缺种子时不发布对应主对比。",""]
    if not status["crossing"]:
        return lines
    for name in ("summary","seeds","pairs","interaction","seed_pairs","rays"):
        file=folder/(name+".csv")
        if file.is_file():
            tmp=out/("crossing_"+name+".tmp")
            tmp.write_bytes(file.read_bytes())
            tmp.replace(tmp.with_suffix(".csv"))
    lines+=["[分组结果](crossing_summary.csv) · [穿越交互](crossing_interaction.csv) · [射线分层](crossing_rays.csv)",""]
    refs=crossing_poly(root,out,status)
    if refs:
        lines+=["[与逐房独立 Poly 的三种子同图差](crossing_poly.csv)","",
                "| 子集 | 五候选方法 | 房数 | 本组 | Poly | 差值 | 95% 区间或留区范围 |",
                "|---|---|---:|---:|---:|---:|---:|"]
        for r in refs:
            if "_true" in r["contrast"]:
                lines.append(f'| {r["scope"]} | {r["contrast"]} | {r["valid"]}/{r["n"]} | {fmt(r["left"])} | {fmt(r["right"])} | {fmt(r["delta"],sign=True)} | {bounds(r)} |')
        lines.append("")
    file=out/"crossing_interaction.csv"
    if not file.is_file():
        return lines
    with file.open(encoding="utf-8-sig") as f:
        items = [r for r in csv.DictReader(f) if r["fit"]=="five" and len(r["seeds"].split(","))==3]
    if items:
        lines+=["| 子集 | 穿越监督交互 | 有效房 | 差值 | 95% 区间或留区范围 | 97.5% 区间 |",
                "|---|---|---:|---:|---:|---:|"]
    for r in items:
        adj = ("["+fmt(r["low_975"],sign=True)+", "+fmt(r["high_975"],sign=True)+"]"
               if r["low_975"] else "N/A")
        lines.append(f'| {r["split"]} | {r["name"]} | {r["common"]}/{r["n"]} | {fmt(r["delta"],sign=True)} | {bounds(r)} | {adj} |')
    return lines


def report(root,out,status,summary,pairs):
    now=datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M CST")
    dest=out/"结果.md"
    history=[s for s in dest.read_text().splitlines() if s.startswith("> 修改记录：")] if dest.exists() else []
    index={(r["scope"],r["method"]):r for r in summary if r["subset"]=="all"}
    selected=[p for p in pairs if p["metric"]=="iou2d" and p["subset"]=="all"]
    count=sum(status[x] for x in scores.PAIRED)
    poly=sum(status["poly_"+x] for x in scores.PAIRED)
    news=f"逐房 {count}/7，独立 Poly {poly}/7，扩视图 {int(status['expanded'])}/1，整层 {int(status['floors'])}/1，训练及评分 {status['crossing']}/18。"
    lines=[f"> 修改记录：{now} - 更新实测结果。{news}",*history,"","# 第二轮布局实验","",
           news+"各子集在全部预测齐备后进入对照。","",
           "[实验设计和复现](实验方案与复现.md) · [逐房轮廓](index.html) · [各组指标](summary.csv) · "
           "[配对差与区间](pairs.csv) · [逐种子](seeds.csv) · [覆盖与失败](coverage.csv)","",
           "## 主要比较","",
           "每格为 2D IoU 百分数。A0 沿用上轮五候选，C0 在相同起点加五步点估计。"
           "A4 同时使用墙距分布与图像边缘，A7 再引入组内方向约束。Z3 使用跨视图匹配，Z5 增加独立穿越监督。"
           "逐房独立 Poly 对照 A4，区域或整层联合 Poly 对照 A7。待齐表示该对照尚未完成，横线表示协议不适用。","",
           "| 子集和逐项记录 | Z3 A0 | Z3 C0 | Z3 A4 | Poly 独立 | Z3 A7 | 联合 Poly | 旧系统 C | Z5 A7 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,title in SCOPES.items():
        def cell(method):
            r=index.get((k,method))
            if not r:
                return "待齐"
            x=fmt(r["iou2d"])
            return x if r["iou2d_n"]==r["n"] else f'{x} ({r["iou2d_n"]}/{r["n"]})'
        if (k,"Z3/A0") not in index:
            lines.append(f"| {title} | 待齐 | | | | | | | |")
            continue
        dual=k.startswith(("stanford","strict"))
        multi=dual or k.startswith(("expanded","floors"))
        row = [cell("Z3/"+a) for a in ("A0","C0","A4")]
        row.extend([cell("Poly/room") if k[:-5] in scores.PAIRED else "—",cell("Z3/A7"),
                    cell("Poly/stock" if dual else "Poly/joint") if multi else "—",
                    cell("C/C1" if dual else "C/C2") if multi else "—",cell("Z5/A7")])
        lines.append(f"| [{title}]({k}.csv.gz) | "+" | ".join(row)+" |")
    lines+=["","## 同输入配对差","",
            "差值按左减右计算，单位为百分点。ZInD 按住宅有放回重采样 5,000 次，Stanford 报告逐个剔除整区后的最小值和最大值。"
            "区间仅描述房屋抽样波动。固定种子的训练波动另列。亮点与负结果均按固定方法输出。","",
            "| 子集 | 对照 | 共同有效 | 左 | 右 | 差值 | 95% 区间或留区范围 | 胜 / 平 / 负 |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    names = ("Z3/A7 - Z3/C0","Z3/A7 - Z3/A0","Z3/A4 - Poly/room","Z3/A7 - Poly/stock",
             "Z3/A7 - Poly/joint","Z3/A7 - C/C1","Z3/A7 - C/C2","Z5/A7 - Z3/A7",
             "Z3/rectangle - Z3/A0","Z3/gaussian - Z3/A0","Z5/A7 - Z5/C0",
             "Z5/A4 - Poly/room","Z5/A7 - Poly/stock","Z5/A7 - Poly/joint")
    for k,title in SCOPES.items():
        for r in selected:
            if r["scope"]!=k or r["contrast"] not in names:
                continue
            lines.append(f'| {title} | {r["contrast"]} | {r["valid"]}/{r["n"]} | {fmt(r["left"])} | '
                         f'{fmt(r["right"])} | {fmt(r["delta"],sign=True)} | {bounds(r)} | {r["wins"]} / {r["ties"]} / {r["losses"]} |')
            if k=="test_4_room" and r["contrast"]==names[0]:
                adj = f'[{fmt(r["low_975"],sign=True)}, {fmt(r["high_975"],sign=True)}]'
                lines.append(f'| 同一主对比 | 家族校正 97.5% | | | | | {adj} | |')
    lines+=["","## 模块贡献与误差来源","",
            "下表按完整八格析因计算三个模块主效应，正数表示对同房 IoU 有利。详表含两两交互、三阶交互和等预算对照。","",
            "| 子集 | 模型 | 分布 | 边缘 | 共享方向 |", "|---|---|---:|---:|---:|"]
    for k,title in SCOPES.items():
        for model in ("Z3","Z5"):
            table={r["contrast"]:r for r in selected if r["scope"]==k}
            effects=[table.get(model+"/"+n) for n in ("distribution","edges","axis")]
            if all(effects):
                lines.append(f"| {title} | {model} | "+" | ".join(fmt(r["delta"],sign=True) for r in effects)+" |")
    lines+=["","| 子集 | 方案 | 2D | 3D | 3D 有效 | 墙偏移 cm | 角点 cm | 方向 ° | 墙数绝对误差 | 漏 / 多占 % |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,title in SCOPES.items():
        if not k.endswith("_room") or k.startswith(("selection","calibration")):
            continue
        for method in ("Poly/stock","Poly/joint","Poly/room","Z3/A0","Z3/C0","Z3/A4","Z3/A7",
                       "Z3/gaussian","Z3/hard","Z3/rectangle","Z3/mixed","Z3/height","Z5/A7"):
            r=index.get((k,method))
            if r is None:
                continue
            row=[fmt(r.get("iou2d")),fmt(r.get("iou3d")),f'{r.get("iou3d_n",0)}/{r["n"]}',
                 fmt(r.get("wall_offset_m")),fmt(r.get("corner_error_m")),fmt(r.get("axis_error_deg"),1),
                 fmt(r.get("wall_count_error"),1),fmt(r.get("missing_ratio"))+" / "+fmt(r.get("excess_ratio"))]
            lines.append(f"| {title} | {method} | "+" | ".join(row)+" |")
    lines+=crossing(root,out,status)
    lines+=["","划分缺少原始有效尺度或高度时相应项为 N/A。结果仅解释给定相机位姿和已知房间归属的布局拟合。"
            "扩视图使用本地变长适配。固定四墙、高斯和硬轴只用于诊断，保留选型时锁定的主方案。",""]
    tmp=dest.with_suffix(".tmp")
    tmp.write_text("\n".join(lines))
    tmp.replace(dest)
    bc.save(out/"progress.json",dict(updated=now,**status))
