"""Paired offline evaluation. No training, calibration or model selection here."""

import csv
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np


_FLOOR = (
    "inner_m",
    "inner_raw_m",
    "inner_coverage",
    "iou2d",
    "room_iou",
    "overlap_m2",
    "missing_m2",
    "excess_m2",
    "valid",
    "failed",
    "missing",
    "coverage",
)
_CLAIMS = (("C5", "M2"), ("C7", "C5"))
_REPEATS = 10000


@lru_cache(maxsize=4)
def _counts(n):
    return (
        np.random.default_rng(20261221).multinomial(n, np.ones(n) / n, size=_REPEATS).astype(np.int32)
    )


def _interval(clusters, estimate):
    """Resample households (Stanford areas), retaining each cluster's unit count."""
    n = len(clusters)
    if n < 2:
        return None, None, None
    totals = np.asarray([[sum(v), len(v)] for _, v in sorted(clusters.items())])
    samples = np.einsum("ij,jk->ik", _counts(n), totals)
    ds = samples[:, 0] / samples[:, 1]
    # Two-sided, centred paired bootstrap test of zero effect, with a +1 correction.
    p = (1 + int(np.count_nonzero(abs(ds - estimate) >= abs(estimate)))) / (_REPEATS + 1)
    low, high = np.percentile(ds, [2.5, 97.5])
    return float(low), float(high), p


def _paired(groups, dataset, budget, contrast, seed=None):
    """Pair at fixed room/floor, draw AND seed before either averaging operation."""
    treatment, control = contrast
    metrics = _FLOOR if dataset == "zind" else ("iou2d",)
    pairs = {m: [] for m in metrics}
    total = 0
    incomplete = 0
    draws = sorted({d for trials in groups.values() for d, _ in trials})
    seeds = [seed] if seed is not None else sorted({s for trials in groups.values() for _, s in trials})
    coverage_ok = True
    for group, trials in groups.items():
        cells = [trials.get((d, s), {}) for d in draws for s in seeds]
        units = (
            [None]
            if dataset == "zind"
            else sorted(
                {
                    room
                    for cell in trials.values()
                    for rec in cell.values()
                    for room in rec["metrics"]["rooms"]
                }
            )
        )
        total += len(units)
        if any(treatment not in cell or control not in cell for cell in cells):
            incomplete += len(units)
            continue
        aligned = [[cell[arm]["metrics"] for arm in contrast] for cell in cells]
        if dataset == "zind":
            coverage_ok &= all(
                a["valid"] >= b["valid"]
                and a["failed"] <= b["failed"]
                and a["inner_valid"] >= b["inner_valid"]
                for a, b in aligned
            )
        for room in units:
            rows = (
                aligned
                if room is None
                else [[m["rooms"].get(room, {}) for m in row] for row in aligned]
            )
            for name in metrics:
                entries = [(m.get(name), b.get(name)) for m, b in rows]
                if any(x is None or y is None for x, y in entries):
                    continue
                # Balanced seed sets within each draw, then equal weight per draw.
                avg = np.asarray(entries).reshape(len(draws), len(seeds), 2).mean(axis=1).mean(axis=0)
                pairs[name].append((group.split("/")[0], *avg))
    out = []
    for name, values in pairs.items():
        clusters = defaultdict(list)
        for house, x, y in values:
            clusters[house].append(x - y)
        ds = np.array([x - y for _, x, y in values])
        delta = float(ds.mean()) if values else None
        low, high, p = _interval(clusters, delta)
        sign = 1 if name in ("iou2d", "room_iou", "coverage", "inner_coverage", "valid") else -1
        out.append(
            dict(
                dataset=dataset,
                budget=budget,
                treatment=treatment,
                control=control,
                seed=seed,
                metric=name,
                unit="floor" if dataset == "zind" else "room",
                n=total,
                valid=len(ds),
                incomplete=incomplete,
                clusters=len(clusters),
                seeds=len(seeds),
                draws=len(draws),
                coverage_ok=coverage_ok,
                left=float(np.mean([x for _, x, _ in values])) if values else None,
                right=float(np.mean([y for _, _, y in values])) if values else None,
                delta=delta,
                low=low,
                high=high,
                p=p,
                p_holm=None,
                passed=None,
                wins=int((sign * ds > 1e-9).sum()),
                ties=int((abs(ds) <= 1e-9).sum()),
                losses=int((sign * ds < -1e-9).sum()),
            )
        )
    return out


def _claims(rows):
    """The two predeclared primary hypotheses share one Holm family."""
    values = {
        (r["treatment"], r["control"], r["metric"]): r
        for r in rows
        if r["dataset"] == "zind" and r["budget"] == "all"
    }
    primary = [values[c + ("inner_m",)] for c in _CLAIMS if c + ("inner_m",) in values]
    bound = 0.0
    for k, row in enumerate(sorted(primary, key=lambda r: 1.0 if r["p"] is None else r["p"])):
        if row["p"] is None:
            continue
        bound = max(bound, min(1.0, (len(_CLAIMS) - k) * row["p"]))
        row["p_holm"] = bound

        def metric(name):
            return values[row["treatment"], row["control"], name]

        iou = metric("iou2d")
        checks = {
            "inner": row["high"] < 0 and bound < 0.05,
            "paired": not row["incomplete"] and iou["valid"] == iou["n"],
            "iou": iou["low"] is not None and iou["low"] > -0.001,
            "coverage": row["coverage_ok"]
            and metric("coverage")["delta"] >= 0
            and metric("inner_coverage")["delta"] >= 0,
            "failed": metric("failed")["delta"] <= 0,
            "missing_area": metric("missing_m2")["delta"] is not None
            and metric("missing_m2")["delta"] <= 0.05,
            "selection": row["eligible"] != "failed",
            "portal_calibration": row["treatment"] != "C7" or row["portal_gate"] != "failed",
        }
        row["passed"] = all(checks.values())
        row["blocked_by"] = ",".join(k for k, ok in checks.items() if not ok)


def _csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _json(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=lambda x: x.tolist()
    ).replace("<", "\\u003c")


def _flags(groups):
    """Absent fields retain legacy diagnostic semantics. Explicit unknowns fail closed."""
    flags = defaultdict(lambda: defaultdict(set))
    for trials in groups.values():
        for cell in trials.values():
            for arm, row in cell.items():
                for key in ("eligible", "portal_gate"):
                    reported = "eligible" in row or "portal_gate" in row
                    flags[arm][key].add(bool(row.get(key)) if reported else None)
    return {
        arm: {
            k: "unreported" if values == {None} else "passed" if values == {True} else "failed"
            for k, values in keys.items()
        }
        for arm, keys in flags.items()
    }


def _case(path, trials):
    """Keep only one floor of geometry in memory. Never embed full meshes or images."""
    first = next(iter(next(iter(trials.values())).values()))
    shapes, index = [], {}

    def rings(records):
        result = {}
        for r, row in records.items():
            if not row or row.get("status", "ok") != "ok" or row.get("xy") is None:
                continue
            xy = np.round(np.asarray(row["xy"], dtype=float), 4)
            if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or not np.isfinite(xy).all():
                continue
            key = xy.tobytes()
            if key not in index:
                index[key] = len(shapes)
                shapes.append(xy.tolist())
            result[r] = index[key]
        return result

    body = dict(gt=rings(first["truth"]), shapes=shapes, runs={})
    for (draw, seed), by_arm in sorted(trials.items()):
        run = {}
        for arm, row in by_arm.items():
            edges = [{k: e[k] for k in ("a", "b", "kind", "prob")} for e in row.get("edges", ())]
            m = row["metrics"]
            run[arm] = dict(
                xy=rings(row["predictions"]),
                edges=edges,
                eligible=row.get("eligible"),
                portal_gate=row.get("portal_gate"),
                rooms={r: [a["iou2d"], a["inner_m"], a["status"]] for r, a in m["rooms"].items()},
                metrics={k: m[k] for k in _FLOOR},
            )
        body["runs"][str(draw) + "/" + str(seed)] = run
    path.write_text("showCase(" + _json(path.name) + "," + _json(body) + ");", encoding="utf-8")


def _write_measurements(out, records):
    with (out / "floors.csv").open("w", encoding="utf-8-sig", newline="") as f, (
        out / "rooms.csv"
    ).open("w", encoding="utf-8-sig", newline="") as g:
        floor_writer = room_writer = None
        for row in records:
            key = {
                k: row.get(k)
                for k in ("dataset", "group", "draw", "seed", "arm", "eligible", "portal_gate")
            }
            values = {k: v for k, v in row["metrics"].items() if k != "rooms"}
            if floor_writer is None:
                floor_writer = csv.DictWriter(f, fieldnames=[*key, *values])
                floor_writer.writeheader()
            if row["dataset"] == "zind":
                floor_writer.writerow(dict(key, **values))
            for room, stats in row["metrics"]["rooms"].items():
                if room_writer is None:
                    room_writer = csv.DictWriter(g, fieldnames=[*key, "room", *stats])
                    room_writer.writeheader()
                room_writer.writerow(dict(key, room=room, **stats))


def export(records, out, comparisons):
    """Write paired contrasts, draw/seed detail and a locally browsable split-view report."""
    out = Path(out)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    comparisons = list(dict.fromkeys(map(tuple, comparisons)))
    index = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for row in records:
        scope = (row["dataset"], "all" if row["draw"] == 0 else "two")
        cell = index[scope][row["group"]][row["draw"], row["seed"]]
        if row["arm"] in cell:
            raise ValueError("Duplicate arm in one floor/draw/seed")
        cell[row["arm"]] = row
    _write_measurements(out, records)
    pairs, seeds, cases, gates = [], [], [], {}
    for (dataset, budget), groups in sorted(index.items(), reverse=True):
        gates[dataset + "/" + budget] = _flags(groups)
        seed_ids = sorted({s for group in groups.values() for _, s in group})
        for contrast in comparisons:
            pairs.extend(_paired(groups, dataset, budget, contrast))
            for seed in seed_ids:
                seeds.extend(_paired(groups, dataset, budget, contrast, seed))
        for group, trials in sorted(groups.items()):
            filename = "%05d.js" % len(cases)
            _case(out / "cases" / filename, trials)
            # Sort by larger degradation first. The page keeps all draws and seeds inspectable.
            losses = []
            for contrast in comparisons:
                delta = []
                for by_arm in trials.values():
                    if not all(arm in by_arm for arm in contrast):
                        continue
                    a, b = (by_arm[arm]["metrics"] for arm in contrast)
                    metric = "inner_m" if dataset == "zind" else "room_iou"
                    if None not in (a[metric], b[metric]):
                        delta.append((a[metric] - b[metric]) * (1 if dataset == "zind" else -1))
                losses.append(float(np.mean(delta)) if len(delta) == len(trials) else None)
            cases.append(
                dict(dataset=dataset, budget=budget, group=group, file=filename, losses=losses)
            )
    for row in pairs + seeds:
        flags = gates[row["dataset"] + "/" + row["budget"]]
        row.update(flags.get(row["treatment"], dict(eligible="failed", portal_gate="failed")))
    _claims(pairs)
    _csv(out / "pairs.csv", pairs)
    _csv(out / "seeds.csv", seeds)
    summary = dict(comparisons=comparisons, pairs=pairs, bootstrap=_REPEATS, gates=gates)
    (out / "summary.json").write_text(_json(summary), encoding="utf-8")
    payload = dict(summary, cases=cases)
    (out / "index.html").write_text(_HTML.replace("__DATA__", _json(payload)), encoding="utf-8")
    return pairs


_HTML = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>整层约束 · 配对复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f7;color:#192f3d;font:15px/1.55 system-ui}
main{max-width:1300px;margin:auto;padding:22px}h1{font-size:26px;margin:0}h2{font-size:18px;margin:0 0 10px}
section{background:white;border:1px solid #d8e1e4;border-radius:12px;padding:14px;margin:14px 0;overflow:auto}
nav,.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:center}
select,button{padding:7px;border:1px solid #bbced5;border-radius:5px;color:inherit;background:white;max-width:100%}
a{color:#006864}p,small{color:#476373}small{display:block}strong{color:#006a60}
table{font-size:14px;white-space:nowrap;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:6px 9px;border-bottom:1px solid #e4ebee}th:first-child,td:first-child{text-align:left}
#maps{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:12px}
article{padding:8px;border:1px solid #dce5e7;border-radius:6px}svg{width:100%;display:block;background:#fafcfc}
.bad{color:#aa3521}.good{color:#007267}.key{font-size:13px;font-weight:bold}
@media(max-width:800px){#maps{grid-template-columns:1fr}main{padding:10px}}
</style>
<main><h1>整层约束 · 配对复核</h1>
<nav><a href="pairs.csv">配对统计</a><a href="seeds.csv">分种子</a>
<a href="floors.csv">逐层数据</a><a href="rooms.csv">逐房数据</a></nav>
<section><div class="controls">数据 <select id="scope"></select> 对照 <select id="contrast"></select></div>
<p id="note"></p><table id="summary"></table><p id="gate"></p>
<details open><summary>各方法的预先门控状态</summary><div id="flags"></div>
<small>门控反映选型和校准资格。最终结论另检查配对区间、覆盖与漏占面积。</small></details>
<small>差值为实验组减对照组。先对齐相同种子和抽样，先平均种子、再平均抽样。95% 区间按住宅或区域整组重采样 10,000 次。缺少可配对值时显示 N/A。</small>
<small>内墙距离按标注内墙每侧约 5 cm 一点计算，取到本房预测边界的距离。主指标截断至 1 m，缺失预测计 1 m。原始距离仅统计有效点。内墙点覆盖率另列。</small></section>
<section><h2>轮廓与约束</h2>
<div class="controls"><select id="order"><option value="1">退步最大优先</option><option value="-1">改进最大优先</option></select>
<select id="group"></select><select id="run"></select><label><input type="checkbox" checked id="lines">约束</label>
<label><input type="checkbox" checked id="labels">房间编号</label></div>
<p class="key">灰色虚线为标注，实线为选中方法。<span style="color:#8a4bc3">W 墙面</span> · <span style="color:#db6621">P 开口</span> · <span style="color:#b42a60">O 重叠</span>。悬停查看边的得分。</p>
<div id="maps"></div></section><section><h2>逐房检查</h2><table id="room"></table></section></main>
<script>
const data=__DATA__, el=id=>document.getElementById(id);
const fmt=(x,s=1)=>x==null?'N/A':(x*s).toFixed(4);
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const entries=(id,items)=>el(id).replaceChildren(...items.map(([v,t])=>new Option(t,v)));
const columns=['指标','有效 / 总数','对照组','实验组','差值','95% 区间','胜 / 平 / 负'];
function table(id,heads,rows){
  el(id).innerHTML='<thead><tr>'+heads.map(t=>'<th>'+esc(t)+'</th>').join('')+'</tr></thead><tbody>'+
    rows.map(a=>'<tr>'+a.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')+'</tbody>';
}
const metrics={inner_m:['内墙距离 (cm)',100],inner_raw_m:['原始内墙距离 (cm)',100],
 inner_coverage:['内墙点覆盖率 (%)',100],iou2d:['IoU (%)',100],room_iou:['层内平均房间 IoU (%)',100],
 missing_m2:['漏占 (m²)',1],excess_m2:['多占 (m²)',1],overlap_m2:['重复覆盖 (m²)',1],
 valid:['有效房数',1],failed:['失败房数',1],missing:['缺失房数',1],coverage:['预测覆盖率 (%)',100]};
const scope=r=>r.dataset+'/'+r.budget, selected=()=>data.comparisons[+el('contrast').value];
const isStan=()=>el('scope').value.startsWith('stanford');
let current=null, script=null;
function populate(){
 const k=+el('contrast').value,[a,b]=selected(),order=+el('order').value;
 const rows=data.pairs.filter(r=>scope(r)===el('scope').value&&r.treatment===a&&r.control===b);
 table('summary',columns,rows.map(r=>{const [label,f]=metrics[r.metric];return [label,r.valid+' / '+r.n,
  fmt(r.right,f),fmt(r.left,f),fmt(r.delta,f),'['+fmt(r.low,f)+', '+fmt(r.high,f)+']',r.wins+' / '+r.ties+' / '+r.losses]}));
 el('note').textContent=isStan()?'Stanford 按标注房间比较，区域仅用于分组，反例按逐区平均房间 IoU 排序。':
 'ZInD 按楼层比较，整层 IoU 基于房间并集，反例按截断内墙距离排序。';
 const claim=rows.find(r=>r.p_holm!=null);
 const reasons={inner:'内墙检验',paired:'配对完整性',iou:'整层 IoU 保护',coverage:'覆盖率',
   failed:'失败数',missing_area:'漏占面积',selection:'选型资格',portal_calibration:'开口校准'};
 el('gate').textContent=claim?'全图主检验 Holm 校正 p = '+fmt(claim.p_holm)+' · '+
 (claim.passed?'通过全部指标要求':'未通过 '+claim.blocked_by.split(',').map(k=>reasons[k]).join('、')):'该比较未作正式通过判定。';
 const flags=data.gates[el('scope').value];
 el('flags').replaceChildren(...Object.entries(flags).map(([arm,state])=>{
   const span=document.createElement('span');
   const ok=state.eligible==='passed'&&(arm!=='C7'||state.portal_gate==='passed');
   span.className=ok?'good':'bad';
   span.style.display='inline-block';span.style.marginRight='14px';
   span.textContent=arm+' · '+(ok?'通过门控':state.eligible==='unreported'?'未提供门控':'探索')+
        (arm==='C7'&&state.portal_gate==='failed'?'（开口未校准）':'');
   return span;
 }));
 const cases=data.cases.filter(r=>scope(r)===el('scope').value);
 cases.sort((x,y)=>(order*y.losses[k]||0)-(order*x.losses[k]||0));
 cases.sort((x,y)=>Number(x.losses[k]==null)-Number(y.losses[k]==null));
 entries('group',cases.map(r=>[r.file,r.group+' · '+(r.losses[k]==null?'N/A':
 (r.losses[k]>1e-9?'退步 ':r.losses[k]<-1e-9?'改进 ':'持平 ')+fmt(Math.abs(r.losses[k]),100)+(isStan()?' 点':' cm'))]));
 load();
}
function load(){
 current=null; el('maps').textContent='加载中…';el('room').replaceChildren();el('run').replaceChildren();
 if(script)script.remove();script=document.createElement('script');script.src='cases/'+el('group').value;
 script.onerror=()=>el('maps').textContent='缺少对应的本地案例文件';document.body.append(script);
}
function showCase(file,obj){
 if(el('group').value!==file)return;
 const resolve=rings=>{for(const key of Object.keys(rings))rings[key]=obj.shapes[rings[key]]};
 resolve(obj.gt);for(const run of Object.values(obj.runs))for(const row of Object.values(run))resolve(row.xy);
 current=obj;
 entries('run',Object.keys(obj.runs).map(k=>[k,'抽样 / 种子 '+k]));render();
}
function render(){
 if(!current)return;
 const run=current.runs[el('run').value],[a,b]=selected(),gt=current.gt,names=Object.keys(gt);
 const both=[run[b],run[a]],pts=[gt,...both.map(r=>r?.xy||{})].flatMap(r=>Object.values(r).flat());
 if(!pts.length){el('maps').textContent='无有效几何';return}
 const X=pts.map(p=>p[0]),Y=pts.map(p=>p[1]),x=Math.min(...X),y=Math.max(...Y);
 const scale=360/Math.max(Math.max(...X)-x,y-Math.min(...Y),.01);
 const at=p=>[20+(p[0]-x)*scale,20+(y-p[1])*scale];
 const colors={W:'#8a4bc3',P:'#db6621',O:'#b42a60'};
 function draw(title,r,color,ref){
  if(!r)return '<article>'+esc(title)+' · 缺失</article>';
  const poly=(ring,style)=>'<polygon points="'+ring.map(p=>at(p).join(',')).join(' ')+'" '+style+'/>';
  let h=ref?'':Object.values(gt).map(p=>poly(p,'stroke="#708791" fill="none" stroke-dasharray="4 3"')).join('');
  for(const [key,ring] of Object.entries(r.xy)){
   h+=poly(ring,'fill="'+color+'" fill-opacity=".08" stroke="'+color+'" stroke-width="1.7"');
   if(el('labels').checked&&ring.length){let [u,v]=at(ring.reduce((a,p)=>a.map((s,i)=>s+p[i]/ring.length),[0,0]));
    h+='<text x="'+u+'" y="'+v+'" text-anchor="middle" font-size="10">'+(1+names.indexOf(key))+'</text>'}
  }
  if(el('lines').checked)for(const e of r.edges){
   const [u,v]=at(e.a),[s,t]=at(e.b),c=colors[e.kind]||'#444';
   h+='<g stroke="'+c+'" fill="'+c+'"><title>'+esc(e.kind)+' · '+fmt(e.prob)+'</title><line x1="'+u+'" y1="'+v+'" x2="'+s+'" y2="'+t+'" stroke-width="2"/><circle cx="'+u+'" cy="'+v+'" r="2.4"/></g>';
  }
  return '<article><strong>'+esc(title)+'</strong><small>'+(ref?names.length+' 个标注房间':
    'IoU '+fmt(r.metrics[isStan()?'room_iou':'iou2d'],100)+'% · '+r.edges.length+' 条约束')+
    '</small><svg viewBox="0 0 400 400">'+h+'</svg></article>';
 }
 el('maps').innerHTML=draw('参考标注',{xy:gt,edges:[]},'#506779',true)+draw(b,run[b],'#28578c')+draw(a,run[a],'#00816e');
 table('room',['房间','对照 IoU (%)','实验 IoU (%)','对照内墙 (cm)','实验内墙 (cm)','对照 / 实验状态'],
  names.map((name,i)=>{const [l,r]=both.map(t=>t?.rooms[name]||[null,null,'缺失']);
   return [(i+1)+' · '+name,fmt(l[0],100),fmt(r[0],100),fmt(l[1],100),fmt(r[1],100),l[2]+' / '+r[2]]}));
}
entries('scope',[...new Set(data.cases.map(scope))].sort().reverse().map(s=>[s,s.replace('/all',' 全图').replace('/two',' 双图')]));
entries('contrast',data.comparisons.map(([a,b],i)=>[i,a+' − '+b]));
for(const id of ['scope','contrast','order'])el(id).onchange=populate;
for(const id of ['run','lines','labels'])el(id).onchange=render;
el('group').onchange=load;
if(data.cases.length&&data.comparisons.length)populate();
</script></html>"""
