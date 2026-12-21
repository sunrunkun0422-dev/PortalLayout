"""Self-contained comparison of actual draws and seeds, plus printable floor plans."""
from html import escape
import json
import math
from pathlib import Path
import re
from xml.etree import ElementTree

from portallayout.evaluation.benchmark_geometry import _footprint, floor_metrics

METHODS = {
    "GT": ["标注", "完整房间参考轮廓"],
    "A1": ["PolyLayout", "原版联合 · 双图"],
    "A2": ["PolyLayout", "变长联合 · 双图"],
    "A3": ["PolyLayout", "变长联合 · 全量"],
    "B1": ["PortalLayout", "墙距融合 · 双图"],
    "B2": ["PortalLayout", "墙距融合 · 全量"],
    "C1": ["PortalLayout", "核验与自适应拓扑 · 双图"],
    "C2": ["PortalLayout", "核验与自适应拓扑 · 全量"],
}
COLORS = ["#16887e", "#c3713b", "#536eb6", "#a65278", "#658641", "#9270b6",
          "#b28312", "#3189b0", "#ca5646", "#6c7589", "#0f918f", "#99653f"]
INK = "#17343b"
MUTED = "#516a72"


def _number(value):
    return float(value) if value is not None and math.isfinite(value) else None


def _pack(panel):
    """Intern repeated geometry across draws and seeds. Scores use unrounded XY."""
    group, dataset = panel["group"], panel["dataset"]
    if dataset not in ("zind", "stanford") or not re.fullmatch(r"[a-zA-Z0-9_/.-]+", group):
        raise ValueError("Invalid dataset or group")
    truth = panel["gt"]
    rooms = list(truth)
    if not rooms or set(rooms) != set(panel["counts"]):
        raise ValueError("Room count and reference disagree for " + group)
    counts = [int(panel["counts"][key]) for key in rooms]
    shapes, index, labels = [], {}, []

    def intern(record, is_gt=False):
        shape = _footprint(record)
        if shape is None:
            if is_gt:
                labels.append(None)
            return None
        if is_gt:
            point = shape.representative_point()
            labels.append([round(point.x, 4), round(point.y, 4)])
        ring = tuple((round(float(x), 4), round(float(y), 4)) for x, y in record["xy"])
        if ring not in index:
            index[ring] = len(shapes)
            shapes.append(ring)
        return index[ring]

    refs = [intern(truth[k], True) for k in rooms]
    draws = {}
    for draw, arms in panel["draws"].items():
        drawout = draws[str(draw)] = {}
        for arm, seeds in arms.items():
            by_seed = drawout[arm] = {}
            for seed, raw in seeds.items():
                if not set(raw) <= set(rooms):
                    raise ValueError("Unexpected predicted room in " + group)
                room_rows = []
                for i, key in enumerate(rooms):
                    pred = raw.get(key) or {}
                    sid = intern(pred)
                    if not counts[i] and sid is not None:
                        raise ValueError("Prediction for a zero-camera room in " + group)
                    score = _number(pred.get("iou2d")) if sid is not None else None
                    status = pred.get("status")
                    if not counts[i]:
                        note = "无机位"
                    elif not pred or status in ("missing", "unavailable", "no_prediction"):
                        note = "缺失"
                    elif sid is None:
                        note = "失败"
                    else:
                        note = "无评分" if score is None else ""
                    reason = str(pred.get("reason") or status or "") if note == "失败" else ""
                    room_rows.append([sid, score, note, reason])
                floor = None
                if dataset == "zind":
                    floor = floor_metrics(raw, truth)["iou2d"]
                by_seed[str(seed)] = dict(rows=room_rows, floor=_number(floor))
    return dict(dataset=dataset, group=group, rooms=rooms, counts=counts, shapes=shapes,
                labels=labels, gt=refs, draws=draws, file=group.replace("/", "_") + ".svg")


def _percent(value):
    return "N/A" if value is None else "%.2f%%" % (100 * value)


def _svg(panel):
    """One native-coordinate extent for all eight maps, including outlying predictions."""
    plans = {}
    for method in METHODS:
        seeds = panel["draws"].get("1", {}).get(method, {})
        plans[method] = seeds.get("poly" if method.startswith("A") else "123")
    seq = list(panel["gt"])
    for row in plans.values():
        if row:
            seq.extend(s[0] for s in row["rows"])
    pts = [p for i in seq if i is not None for p in panel["shapes"][i]] or [(0., 0.), (1., 1.)]
    xs, ys = zip(*pts)
    mx, my = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    scale = min(366 / max(max(xs) - min(xs), .01), 300 / max(max(ys) - min(ys), .01))
    units = next((n for n in (20, 10, 5, 2, 1, .5, .2, .1) if n * scale <= 90), .1)
    counts = panel["counts"]
    strict = min(counts) >= 2
    group = escape(panel["group"])
    title = "ZInD　" + group + "　/　整层布局对照"
    context = ("每房双图" if strict else "每房至多两图 · 单图轮廓共享") + "　·　抽图 1　·　PortalLayout 种子 123"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1760" height="1180" viewBox="0 0 1760 1180">',
           '<title>' + title + '</title>',
           '<rect width="1760" height="1180" fill="#f1f5f5"/>',
           '<g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif" fill="' + INK + '">']

    def text(x, y, value, size=16, weight=400, color=INK, extra=""):
        out.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" {extra}>{escape(str(value))}</text>')

    def polygon(idx, color, reference=False):
        if idx is None:
            return
        points = " ".join("%.2f,%.2f" % (205 + scale*(x-mx), 241 - scale*(y-my))
                          for x, y in panel["shapes"][idx])
        paint = ('fill="none" stroke="#364851" stroke-dasharray="4,3" stroke-width="1.1"'
                 if reference else
                 f'fill="{color}" fill-opacity=".24" stroke="{color}" stroke-width="2"')
        out.append(f'<polygon points="{points}" stroke-linejoin="round" {paint}/>')

    text(40, 54, title, 29, 700)
    text(40, 92, f'{len(counts)} 间房　·　全量 {sum(counts)} 张　·　双图组 {sum(min(x, 2) for x in counts)} 张'
         f'　·　单图 {counts.count(1)} 间　·　无机位 {counts.count(0)} 间', 17, 400, MUTED)
    text(1718, 54, context, 17, 500, MUTED, 'text-anchor="end"')
    text(1718, 92, "实线为本图轮廓　　虚线为标注　　同色同房号", 16, 400, MUTED, 'text-anchor="end"')
    for j, (method, (model, detail)) in enumerate(METHODS.items()):
        row = plans[method]
        ref = method == "GT"
        out.append(f'<g id="{method}" transform="translate({36 + j%4*426} {128 + j//4*496})">')
        out.append('<rect width="410" height="478" rx="14" fill="white" stroke="#d8e4e4"/>')
        text(22, 36, method, 21, 700, "#097970")
        text(74, 36, model, 20, 700)
        text(22, 65, detail, 16, 400, MUTED)
        if ref or row:
            ids = panel["gt"] if ref else [r[0] for r in row["rows"]]
            for i, idx in enumerate(ids):
                polygon(idx, COLORS[i % len(COLORS)])
            if not ref:
                for idx in panel["gt"]:
                    polygon(idx, None, True)
            for i, pos in enumerate(panel["labels"]):
                if pos:
                    text(205 + scale*(pos[0]-mx), 245 - scale*(pos[1]-my),
                         panel["rooms"][i].split("_")[-1], 12, 700,
                         INK if ids[i] is not None else "#a54536",
                         'text-anchor="middle" paint-order="stroke" stroke="white" stroke-width="3"')
            if ref:
                out.append(f'<path d="M22,441 h{units*scale:.2f}" stroke="{INK}" stroke-width="3"/>')
                text(31 + units*scale, 446, "%g m" % units, 16)
                text(388, 446, f"标注 {len(counts)} 间", 16, 400, MUTED, 'text-anchor="end"')
            else:
                text(22, 446, "整层 IoU  " + _percent(row["floor"]), 19, 700)
                text(388, 446, f"有效 {sum(i is not None for i in ids)}/{len(ids)}", 16, 400,
                     MUTED, 'text-anchor="end"')
        else:
            text(205, 244, "未运行", 20, 500, MUTED, 'text-anchor="middle"')
        out.append("</g>")
    text(40, 1152, "各图在同一米制坐标系内显示。无机位房保留在整层标注中，红色房号表示本图缺少有效轮廓。", 17, 400, MUTED)
    return "".join(out) + "</g></svg>"


def render(root, panels):
    """Build an offline report without dependencies on image files or a server."""
    root = Path(root)
    directory = root / "plans"
    directory.mkdir(parents=True, exist_ok=True)
    data, seen = [], set()
    for panel in panels:
        item = _pack(panel)
        key = item["dataset"], item["group"]
        if key in seen:
            raise ValueError("Duplicate panel " + item["group"])
        seen.add(key)
        if item["dataset"] == "zind":
            svg = _svg(item)
            doc = ElementTree.fromstring(svg)
            if {g.attrib["id"] for g in doc.iter() if "id" in g.attrib} != set(METHODS):
                raise ValueError("Incomplete static floor " + item["group"])
            (directory / item["file"]).write_text(svg, encoding="utf-8")
        data.append(item)
    if not data:
        raise ValueError("No layout panels")
    data.sort(key=lambda p: (p["dataset"] != "zind", p["group"]))
    payload = json.dumps(dict(panels=data, methods=METHODS, colors=COLORS),
                         ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (root / "index.html").write_text(_HTML.replace("__PAYLOAD__", payload.replace("<", r"\u003c")),
                                    encoding="utf-8")


_HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PortalLayout · 房间与整层布局对照</title>
<style>
*{box-sizing:border-box} [hidden]{display:none!important}
:root{--ink:#17343b;--dim:#526b72;--edge:#d6e2e2;--deep:#123b40;--teal:#08776d;--lite:#e4f4f1}
body{margin:0;background:#f1f5f5;color:var(--ink);font:14px/1.55 "Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
.wrap{max-width:1860px;margin:auto;padding:0 clamp(14px,2.8vw,48px)}
header{background:var(--deep);color:white;border-bottom:4px solid #62bdac}
header .wrap,.flex,.tools,.options,.title,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header .wrap{min-height:76px;justify-content:space-between;padding-block:12px}
.brand{font:700 21px Arial,sans-serif;letter-spacing:-.5px}
.brand svg{vertical-align:middle;margin-right:10px}
.brand span{font:500 15px "Noto Sans CJK SC",sans-serif;color:#c0dbd9;margin-left:14px}
small,.quiet,.legend{color:var(--dim);font-size:13px}
button,select,a{appearance:auto;cursor:pointer;color:var(--ink);border:1px solid var(--edge);border-radius:8px;padding:8px 12px;background:white;font:inherit}
button:hover,select:hover,a:hover{border-color:var(--teal);color:var(--teal)}
button:disabled{opacity:.45;cursor:default}
button:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid #d68b53}
a{text-decoration:none;color:var(--teal);font-weight:500}
header button{background:transparent;color:white;border:1px solid #547378}
header button:hover,header button[aria-pressed=true]{background:#effaf8;color:var(--deep)}
header button[aria-pressed=true]{font-weight:700}
.tools{margin:24px 0 16px;gap:13px;align-items:end}
.tools label{display:flex;flex-direction:column;color:var(--dim);font-size:12px;gap:5px}
.tools select{height:39px;font-size:14px;font-weight:500;max-width:100%}
#where,#room{min-width:195px} #prev,#next{width:36px;padding:7px;font-size:16px}
.spacer{flex:1}
.title{justify-content:space-between;gap:12px;margin-top:21px}
h1{margin:0;letter-spacing:-.5px;font-size:clamp(22px,2vw,30px);line-height:1.42}
h2{font-size:18px;margin:0} p{margin:5px 0 0}
.kicker{color:var(--teal);font-size:13px;font-weight:600;margin-bottom:3px}
#notes{margin:12px 0 18px;font-size:14px;color:#405f68}
.options{justify-content:space-between;padding-bottom:10px}
#methods{gap:6px} #methods button{padding:5px 12px;font-weight:600}
#methods [aria-pressed=true]{background:var(--deep);color:white;border-color:var(--deep)}
#methods .all{color:var(--teal);background:transparent}
input{accent-color:var(--teal);vertical-align:middle}
.legend{gap:13px}
.legend b{display:inline-block;width:22px;border-bottom:2px solid var(--teal);vertical-align:middle}
.legend b.dash{border-bottom:2px dashed #485f65}
#cards{display:grid;gap:12px;grid-template-columns:repeat(var(--cols,5),minmax(0,1fr));align-items:stretch}
.card,.sheet,dialog{border:1px solid var(--edge);background:white;border-radius:13px;box-shadow:0 2px 3px #10272e05}
.card{position:relative;padding:14px 14px 11px;min-width:0;display:flex;flex-direction:column;justify-content:space-between}
.card .map{width:100%;min-height:165px;max-height:44vh;display:block}
.card .code{border-radius:5px;font:bold 13px Arial;padding:4px 6px;margin-right:7px;color:#34545b;background:#eaf0f1}
.code.A{background:#fbefdf;color:#8f5122}.code.B{background:#e9effc;color:#385293}.code.C{background:#def3ee;color:#126d61}
.card strong{font-size:15px}.card .desc{display:block;margin-top:4px;font-size:12px}
.card .zoom{padding:0 6px;font-size:17px;color:var(--dim);float:right;border:none}
.card .zoom:hover{background:var(--lite)}
.foot{display:flex;align-items:baseline;justify-content:space-between;gap:5px;border-top:1px solid #edf1f1;padding-top:10px;flex-wrap:wrap}
.foot b{font-size:20px;line-height:1.2}
.foot small{font-size:12px}
.none{min-height:165px;display:grid;place-items:center;color:var(--dim);font-size:16px;flex:1}
.notrun{background:#f9fbfb}
.sheet{margin-top:22px;overflow:hidden}
.sheet .title{margin:0;padding:15px 18px}
.scroll{overflow:auto;max-height:65vh}
table{width:100%;border-collapse:separate;border-spacing:0;text-align:right;white-space:nowrap}
thead th{position:sticky;top:0;z-index:1;background:#eff5f5;font-weight:600;line-height:1.5}
th,td{padding:10px 15px;border-bottom:1px solid #e8eeee}
th small{display:block;font-size:12px;font-weight:400}
tbody tr:last-child td{border-bottom:0}
td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:white}
th:first-child{z-index:2;background:#eff5f5}
tbody tr:hover td,tbody tr.chosen td{background:var(--lite)}
td:first-child button{border:none;font-weight:600;background:transparent;padding:0}
.dot{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:8px}
.warning{color:#9f4930;font-weight:600}.tag{color:var(--teal);margin-left:5px;font-size:12px}
footer{margin:15px auto 32px;line-height:1.85}
dialog{width:min(96vw,1060px);max-width:96vw;max-height:94vh;color:var(--ink);padding:18px}
dialog::backdrop{background:#0a2029a8}dialog .map{width:100%;height:68vh}dialog button{float:right}
#subtitle{font-size:13px;color:var(--dim)}
@media(max-width:1190px){#cards{grid-template-columns:repeat(min(var(--cols),3),minmax(0,1fr))}.spacer{display:none}}
@media(max-width:770px){#cards{grid-template-columns:repeat(min(var(--cols),2),minmax(0,1fr))}.tools{gap:7px}
.brand span{font-size:13px}#room,#where{min-width:145px;max-width:62vw}.card{padding:10px}.card .zoom{padding:0 2px}
th,td{padding:8px}.card strong{font-size:13px}.foot b{font-size:18px}}
@media(max-width:440px){#cards{grid-template-columns:1fr}.brand span{display:none}header button{font-size:12px}.tools{margin-top:15px}}
</style></head>
<body>
<header><div class="wrap">
<div class="brand"><svg width="31" height="31" viewBox="0 0 32 32" fill="none" stroke-width="2.4">
<path d="M13 28H3V4H29V28H20 M17 4V13M17 18V22H29" stroke="#88dbc5"/><path d="M13 28V19H3" stroke="white"/></svg>PortalLayout<span>房间与整层布局对照</span></div>
<nav class="flex" id="tabs" aria-label="数据集"></nav></div></header>
<main class="wrap">
<div class="tools">
<button id="prev" title="上一组" aria-label="上一组">←</button>
<label><span id="groupname">住宅与楼层</span><select id="where"></select></label>
<button id="next" title="下一组" aria-label="下一组">→</button>
<label>查看范围<select id="room"></select></label>
<div class="spacer"></div>
<label>双图抽样<select id="draw"></select></label>
<label>PortalLayout 种子<select id="seed"><option>123</option><option>3407</option><option>2026</option></select></label>
</div>
<div class="title"><div><div class="kicker" id="context"></div><h1 id="name"></h1></div>
<a id="svgfile" target="_blank" rel="noopener">打开静态八图　↗</a></div>
<p id="notes"></p>
<div class="options"><div class="flex" id="methods"></div>
<div class="legend"><span><b></b> 当前轮廓</span><label><input id="outline" type="checkbox" checked> <b class="dash"></b> 标注</label>
<label><input id="labels" type="checkbox" checked> 房号</label></div></div>
<div id="cards"></div>
<section class="sheet"><div class="title"><h2>逐房平面 IoU</h2><div class="quiet" id="tabletip"></div></div>
<div class="scroll"><table><thead id="columns"></thead><tbody id="rows"></tbody></table></div></section>
<footer class="quiet"><div id="subtitle"></div>
<div>坐标保留原始米制位置，纵轴向上。每组图共用比例尺。图中对应所选抽样和种子的单次预测，没有对轮廓取平均。</div>
<div>双图组每房至多两个机位，全量组使用全部合格机位。切换抽样仅影响双图组，切换种子仅影响 PortalLayout。</div>
<div>未运行表示没有该组结果。缺失或失败的房间不记为零分。虚线保留参考轮廓，红色房号标示缺少有效预测的房间。</div>
</footer>
</main>
<dialog id="zoom"><button id="close">关闭</button><h2 id="zname"></h2><p id="zsub" class="quiet"></p><div id="zmap"></div></dialog>
<script type="application/json" id="payload">__PAYLOAD__</script>
<script>
"use strict";
const $=id=>document.getElementById(id);
const {panels,methods,colors}=JSON.parse($("payload").textContent);
const arms=Object.keys(methods), full=new Set(["A3","B2","C2"]);
const defaults=["GT","A1","A3","C1","C2"];
const esc=value=>String(value).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const fmt=x=>Number.isFinite(x)?(100*x).toFixed(2)+"%":"N/A";
const dot=i=>colors[i%colors.length];
const sum=arr=>arr.reduce((s,x)=>s+x,0);
const opt=(id,name)=>'<option value="'+esc(id)+'">'+esc(name)+'</option>';
const label=(p,i)=>p.rooms[i].replace(/^complete_room_/,"").split(":").pop();
const short=(p,i)=>p.dataset==="stanford"?String(i+1).padStart(2,"0"):label(p,i);
let p, options, focus=-1, shown=new Set(defaults), scale;
function selected(key){
  const draw=full.has(key)?"1":$("draw").value;
  return p.draws[draw]?.[key]?.[key.startsWith("A")?"poly":$("seed").value];
}
const current=()=>focus>=0?[focus]:p.rooms.map((_,i)=>i);
function shapeIds(key) {
  if(key==="GT")return p.gt;
  return selected(key)?.rows.map(x=>x[0]);
}
function extent(){
  let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
  for(const key of new Set(["GT",...shown])){
    const ids=shapeIds(key);
    if(!ids)continue;
    for(const i of current()){
      for(const [x,y] of p.shapes[ids[i]]||[]){
        x0=Math.min(x,x0); x1=Math.max(x,x1); y0=Math.min(y,y0); y1=Math.max(y,y1);
      }
    }
  }
  if(!Number.isFinite(x0))return {mx:0,my:0,k:1};
  return {mx:(x0+x1)/2,my:(y0+y1)/2,k:Math.min(325/Math.max(.01,x1-x0),259/Math.max(.01,y1-y0))};
}
function map(key){
  const ids=shapeIds(key);
  if(!ids)return '<div class="none">未运行</div>';
  const {mx,my,k}=scale, list=current();
  const x=n=>(180+(n-mx)*k).toFixed(2),y=n=>(145-(n-my)*k).toFixed(2);
  let s='<svg class="map" viewBox="0 0 360 318" role="img" aria-label="'+key+' 平面布局">';
  function poly(idx,i,reference){
    if(idx==null)return "";
    const path=p.shapes[idx].map(pt=>x(pt[0])+","+y(pt[1])).join(" ");
    const paint=reference?'fill="none" stroke="#374b55" stroke-width="1.3" stroke-dasharray="5 3"':
       'fill="'+dot(i)+'" fill-opacity=".24" stroke="'+dot(i)+'" stroke-width="2.2"';
    return '<polygon stroke-linejoin="round" points="'+path+'" '+paint+'><title>'+esc(label(p,i))+'</title></polygon>';
  }
  for(const i of list)s+=poly(ids[i],i,false);
  if(key!=="GT"&&$("outline").checked)for(const i of list)s+=poly(p.gt[i],i,true);
  if($("labels").checked)for(const i of list){
    const c=p.labels[i];
    if(c)s+='<text x="'+x(c[0])+'" y="'+y(c[1])+'" dy="4" text-anchor="middle" fill="'+(ids[i]==null?"#a54536":"#17343b")+
      '" font-weight="700" font-size="13" stroke="white" stroke-width="3" paint-order="stroke">'+esc(short(p,i))+'</text>';
  }
  if(list.every(i=>ids[i]==null)){
    const note=list.length===1?selected(key)?.rows[list[0]][2]:null;
    s+='<text x="348" y="303" text-anchor="end" fill="#9f4930" font-size="15">'+esc(note||"无有效轮廓")+'</text>';
  }
  const length=[50,20,10,5,2,1,.5,.2,.1,.05,.01].find(n=>n*k<=66)||.005;
  s+='<path d="M14 301h'+length*k+'" stroke="#39565e" stroke-width="2.4"/><text x="'+(22+length*k)+'" y="305" font-size="13" fill="#39565e">'+length+' m</text></svg>';
  return s;
}
function detail(key){
  const r=selected(key), list=current();
  if(key==="GT")return ["参考轮廓",list.filter(i=>p.gt[i]!=null).length+" 间"];
  if(!r)return ["未运行",""];
  if(focus>=0){const a=r.rows[focus];return [a[2]||fmt(a[1]),"房间 IoU"];}
  const scores=r.rows.map(a=>a[1]).filter(Number.isFinite);
  return [p.dataset==="zind"?fmt(r.floor):(scores.length?fmt(sum(scores)/scores.length):"N/A"),
         (p.dataset==="zind"?"整层":"逐房均值")+" · 有效 "+scores.length+"/"+list.length];
}
function cards(){
  scale=extent();
  $("methods").innerHTML=arms.map(k=>'<button data-arm="'+k+'" title="'+methods[k].join(" · ")+'" aria-pressed="'+shown.has(k)+'">'+k+'</button>').join("")+
    '<button class="all" data-arm="*">'+(shown.size===arms.length?"默认":"全部")+'</button>';
  $("cards").style.setProperty("--cols",shown.size===6?3:shown.size>6?4:shown.size);
  $("cards").innerHTML=arms.filter(k=>shown.has(k)).map(k=>{
    const [metric,caption]=detail(k), done=k==="GT"||selected(k);
    return '<article class="card '+(done?"":"notrun")+'"><div>'+(done?'<button class="zoom" aria-label="放大 '+k+'" data-zoom="'+k+'">⤢</button>':"")+
      '<span class="code '+k[0]+'">'+k+'</span><strong>'+methods[k][0]+'</strong><small class="desc">'+methods[k][1]+'</small></div>'+
      map(k)+'<div class="foot"><b>'+(done?esc(metric):"—")+'</b><small>'+esc(caption)+'</small></div></article>';
  }).join("");
}
function table(){
  $("columns").innerHTML="<tr><th>房间</th><th>全量机位</th>"+arms.slice(1).map(k=>"<th>"+k+"<small>"+methods[k][1]+"</small></th>").join("")+"</tr>";
  $("rows").innerHTML=p.rooms.map((room,i)=>{
    const cells=arms.slice(1).map(k=>{
      const a=selected(k)?.rows[i];
      if(!a)return '<td class="quiet">未运行</td>';
      return '<td class="'+(a[2]?"warning":"")+'" title="'+esc(a[3]||a[2]||"")+'">'+esc(a[2]||fmt(a[1]))+'</td>';
    }).join("");
    const where=p.dataset==="zind"?label(p,i):short(p,i)+"　"+label(p,i);
    const tag=p.counts[i]===1?"共享单图":p.counts[i]===0?"无机位":"";
    return '<tr class="'+(i===focus?"chosen":"")+'"><td><button data-room="'+i+'"><span class="dot" style="background:'+dot(i)+'"></span>'+esc(where)+
      '</button></td><td>'+p.counts[i]+(tag?'<span class="tag">'+tag+'</span>':"")+'</td>'+cells+"</tr>";
  }).join("");
}
function update(){
  const z=p.dataset==="zind", strict=p.counts.every(n=>n>=2), v=current().map(i=>p.counts[i]);
  const single=v.filter(n=>n===1).length, missing=v.filter(n=>!n).length;
  $("name").textContent=(z?p.group.replace("/floor_","　楼层 "):p.group.replace("area_","Area "))+
      (focus>=0?"　/　"+(z?"房间 ":"")+label(p,focus):"");
  $("context").textContent=z?"ZInD　/　"+(strict?"每房双机位完整对照":"每房至多两图 · 共享单图轮廓"):"Stanford 2D-3D-Semantics　/　有标注的长方体空间";
  $("notes").textContent=[v.length+" 间房","双图组 "+sum(v.map(n=>Math.min(n,2)))+" 张","全量 "+sum(v)+" 张",
    ...(single?["共享单图 "+single+" 间"]:[]),...(missing?["无机位 "+missing+" 间"]:[])].join("　·　");
  $("tabletip").textContent="点房名聚焦相应轮廓　·　"+(z?"楼层":"分区")+"共 "+p.rooms.length+" 间";
  $("subtitle").textContent=z?"整层 IoU 使用全部标注房间的并集，含无机位的房间。静态八图固定抽图 1 和种子 123。":
    "分区仅展示配套长方体空间，得分为有效房间的平均值。全量机位按标注框筛选，分区不计整层 IoU。";
  $("room").value=focus;
  $("svgfile").hidden=!z;
  $("svgfile").href="plans/"+p.file;
  cards();table();
}
function pick(index){
  $("where").selectedIndex=index;
  p=options[index];
  $("prev").disabled=index===0;$("next").disabled=index===options.length-1;
  const z=p.dataset==="zind";
  focus=z?-1:0;
  $("room").innerHTML=opt(-1,z?"整层":"分区标注空间")+p.rooms.map((r,i)=>opt(i,(z?"房间 ":short(p,i)+"　")+label(p,i))).join("");
  const draws=[...new Set(["1",...Object.keys(p.draws)])].sort();
  $("draw").innerHTML=draws.map(k=>opt(k,z?"抽图 "+k:"发布双图")).join("");
  $("draw").disabled=draws.length===1;
  update();
}
function switchDataset(ds){
  options=panels.filter(f=>f.dataset===ds);
  const z=ds==="zind";
  $("groupname").textContent=z?"住宅与楼层":"分区";
  $("where").innerHTML=options.map((f,i)=>opt(i,f.group+" · "+f.rooms.length+" 间")).join("");
  for(const t of $("tabs").children)t.setAttribute("aria-pressed",t.dataset.ds===ds);
  pick(Math.max(0,options.findIndex(f=>f.group==="0528/floor_01")));
}
for(const ds of ["zind","stanford"]){
  const items=panels.filter(f=>f.dataset===ds);
  if(!items.length)continue;
  const name=ds==="zind"?"ZInD　"+items.length+" 层":"Stanford　"+sum(items.map(f=>f.rooms.length))+" 间";
  $("tabs").insertAdjacentHTML("beforeend",'<button data-ds="'+ds+'">'+name+'</button>');
}
$("tabs").onclick=e=>{if(e.target.dataset.ds)switchDataset(e.target.dataset.ds)};
$("prev").onclick=()=>pick($("where").selectedIndex-1);
$("next").onclick=()=>pick($("where").selectedIndex+1);
$("where").onchange=e=>pick(e.target.selectedIndex);
$("room").onchange=e=>{focus=+e.target.value;update()};
$("rows").onclick=e=>{
  const b=e.target.closest("button[data-room]");
  if(b){focus=+b.dataset.room;update();$("name").scrollIntoView({block:"start"});}
};
$("seed").onchange=$("draw").onchange=update;
$("outline").onchange=$("labels").onchange=cards;
$("methods").onclick=e=>{
  const k=e.target.dataset.arm;
  if(!k)return;
  if(k==="*")shown=new Set(shown.size===arms.length?defaults:arms);
  else if(shown.has(k)){if(shown.size>1)shown.delete(k)}
  else shown.add(k);
  cards();
};
$("cards").onclick=e=>{
  const k=e.target.dataset.zoom;
  if(!k)return;
  $("zname").textContent=$("name").textContent+"　/　"+k+"　"+methods[k].join(" · ");
  $("zsub").textContent=detail(k).join("　")+"　"+$("draw").selectedOptions[0].text+"　PortalLayout 种子 "+$("seed").value;
  $("zmap").innerHTML=map(k);
  $("zoom").showModal();
};
$("close").onclick=()=>$("zoom").close();
switchDataset(panels[0].dataset);
</script></body></html>"""
