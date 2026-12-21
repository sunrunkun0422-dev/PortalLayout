"""Offline room overlays for scored, paired predictions. No fitting or re-scoring."""
from collections import defaultdict
import json
from pathlib import Path

from portallayout.evaluation import benchmark_cases as bc


def _shapes(root, key, group, with_poly):
    # Use the scorer's view-checked reads, including the isolated test_4 B0 replay.
    from portallayout.evaluation import round2_paired as source

    split, n = key.rsplit("_", 1)
    saved = bc.read(root / "predictions" / key / (group + ".json"))
    ids = saved["ids"]
    gt = source.paired_truth(split, group, list(ids))
    refs = source.stanford_baselines(group, ids) if split == "stanford" else {}
    if with_poly:
        refs["Poly", "room", 0] = source.poly_rooms(root, split, int(n), ids)
    for name, values in saved["predictions"].items():
        label, arm = name.split("/")
        model, seed = label.split("_")
        refs[model, arm, int(seed)] = values
    return ids, gt, refs


def _pack(rows, ids, truth, refs):
    """Deduplicate contours in each room. Millimetre rounding is for display only."""
    uid = rows[0]["uid"]
    shapes = {}

    def index(pred):
        if not pred or pred.get("xy") is None:
            return None
        coords = tuple(round(float(x) * 1000) for pt in pred["xy"] for x in pt)
        return shapes.setdefault(coords, len(shapes))

    gt = index(truth[uid])
    methods = {}
    for row in rows:
        model, arm, seed = row["model"], row["arm"], int(row["seed"])
        status, score = row["status"], row.get("iou2d")
        method = methods.setdefault(model + "/" + arm, {})
        if status == "ok" and score is not None:
            pred = refs[model, arm, seed][uid]
            method[seed] = [float(score), index(pred)]
        else:
            # Respect this score snapshot even if a GPU job has since finished.
            method[seed] = status if status != "ok" else "N/A"
    return dict(uid=uid, ids=ids[uid], gt=gt, shapes=list(shapes), methods=methods)


def _panel(root, key, rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["group"]][row["uid"]].append(row)
    panel = []
    for group, rooms in groups.items():
        with_poly = any(r["model"] == "Poly" and r["arm"] == "room" and r["status"] == "ok"
                        for batch in rooms.values() for r in batch)
        shapes = _shapes(root, key, group, with_poly)
        panel.extend(_pack(batch, *shapes) for batch in rooms.values())
    return panel


def render(root: Path, out: Path, paired: dict):
    """Write a self-contained page. Only scored room groups enter this snapshot."""
    keys = ("stanford_2", "test_4", "test_2", "selection_2", "selection_4",
            "calibration_2", "calibration_4")
    data = {k: _panel(root, k, paired[k]) for k in keys if paired.get(k)}
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    out.mkdir(parents=True, exist_ok=True)
    temp = out / ".index.html.tmp"
    temp.write_text(_PAGE + blob.replace("<", r"\u003c") + "</script><script>\n" +
                    _SCORES + _UI + "</script></body></html>\n", encoding="utf-8")
    temp.replace(out / "index.html")


_SCORES = """
const seeds = [123,3407,2026];
function record(room,method,seed){
  return room.methods[method]?.[method.startsWith("Poly/") ? 0 : seed] ?? "pending";
}
function mean(room,method){
  if(method.startsWith("Poly/")){
    const fixed=record(room,method,0);
    return Array.isArray(fixed)?fixed[0]:null;
  }
  const xs = seeds.map(s=>record(room,method,s));
  return xs.every(Array.isArray) ? xs.reduce((t,x)=>t+x[0],0)/3 : null;
}
function rank(rooms,primary,ref){
  return rooms.map(room=>{
    const a=mean(room,primary), b=mean(room,ref);
    return {room,a,b,d:a===null || b===null ? null : a-b};
  }).sort((a,b)=> (a.d===null)-(b.d===null) || b.d-a.d || a.room.uid.localeCompare(b.room.uid));
}
"""

_PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>逐房轮廓对比 · PortalLayout</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f7;color:#1b2c37;font:15px/1.55 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:28px 20px}h1,h2,p{margin:0}h1{font-size:27px}
h2{font:600 17px/1.5 ui-monospace,monospace;overflow-wrap:anywhere}small,p,label,summary{font-size:13px;color:#506575}
article,.controls{background:white;border:1px solid #d8e0e5;border-radius:14px;padding:18px}
.controls{margin:18px 0;display:grid;grid-template-columns:1.1fr 1.35fr 1.35fr .7fr;gap:12px}
.wide{grid-column:span 2}select,button,input{font:inherit;color:inherit;background:#fff;border:1px solid #c8d3db;
 border-radius:7px;padding:8px;min-width:0}input,select{display:block;width:100%;margin-top:3px;font-size:14px;color:#1b2c37}
button{cursor:pointer;font-size:13px}button:hover{background:#edf5f4}button:disabled{opacity:.45;cursor:default}
.actions,.legend{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.actions{justify-content:space-between}
.grid{display:grid;grid-template-columns:1.4fr 1fr;gap:16px}article{min-width:0}
svg{display:block;width:100%;margin:12px 0;background:#fafbfc;border-radius:10px}
.legend input{display:inline;width:auto;accent-color:currentColor}.legend label{cursor:pointer}
.legend span{display:inline-block;width:21px;vertical-align:middle;border-top:3px solid}
.ours,.positive{color:#007567}.ref,.negative{color:#b64912}.legend .ref span{border-top-style:dashed}
table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums;margin:12px 0}
th,td{padding:8px 4px;text-align:right;overflow-wrap:anywhere;border-bottom:1px solid #edf0f3}
th:first-child,td:first-child{text-align:left}tr.active{background:#eff6f7}
strong{display:block;font-size:31px;letter-spacing:-.02em}code{display:block;overflow-wrap:anywhere;font-size:13px}
#info{padding:10px;background:#f2f6f8;border-radius:7px}footer{margin-top:15px}
@media(max-width:840px){.grid{grid-template-columns:1fr}.controls{grid-template-columns:repeat(2,minmax(0,1fr))}
main{padding:14px}.controls,article{padding:12px}.wide{grid-column:span 2}}
</style></head><body><main>
<h1>逐房轮廓对比</h1>
<p id="coverage">等待已评分的房间组。此页为离线快照。</p>
<section id="viewer" hidden>
<div class="controls">
<label>评测集<select id="dataset"></select></label>
<label>本轮方法<select id="primary"></select></label>
<label>对照方法<select id="ref"></select></label>
<label>展示种子<select id="seed"><option>123</option><option>3407</option><option>2026</option></select></label>
<label class="wide">搜索房间或视图 ID<input type="search" id="query" placeholder="输入编号的一部分"></label>
<label class="wide">房间 · 按三种子平均 IoU 差从高到低排列<select id="room"></select></label>
<div class="actions wide"><button id="best">最大差值</button><button id="worst">最小差值</button>
<button id="prev">上一房</button><button id="next">下一房</button></div>
<p class="wide" id="info" aria-live="polite"></p></div>
<div class="grid" id="details">
<article>
<h2 id="uid"></h2>
<svg id="plot" role="img" aria-label="在同一米制坐标系下叠加的房间平面轮廓" viewBox="0 0 600 400"></svg>
<div class="legend">
<label><input type="checkbox" checked id="showGT"> <span></span> GT 真值</label>
<label class="ours"><input type="checkbox" checked id="showA"> <span></span> <b id="labelA"></b></label>
<label class="ref"><input type="checkbox" checked id="showB"> <span></span> <b id="labelB"></b></label>
</div><p id="unavailable"></p>
</article>
<article>
<small>三种子平均 IoU 差 · 本轮减对照</small><strong id="delta"></strong>
<p id="context"></p>
<table aria-label="逐种子平面 IoU"><thead><tr><th>种子</th><th id="headA" class="ours"></th>
<th id="headB" class="ref"></th><th>差值（百分点）</th></tr></thead><tbody id="scores"></tbody></table>
<p>输入视图 ID · 原始顺序</p><div id="cameras"></div>
</article></div>
<footer><p>所有平面 IoU 均取自评分表。PolyLayout 每房固定一次结果，其他方法须三个种子全部有效才计算均值。排序只使用完整配对，待跑和失败保留在末尾，均不补零。切换种子不改变排名。</p>
<p>轮廓沿用原始米制坐标，横轴向右、纵轴向上。仅绘图坐标四舍五入到毫米，图层可点选。选型和校准数据仅用于诊断。</p></footer>
</section></main><script type="application/json" id="payload">"""

_UI = r"""
const $ = id=>document.getElementById(id);
const data=JSON.parse($("payload").textContent);
$("payload").remove();
const names={stanford:"Stanford",test:"ZInD 测试",selection:"ZInD 选型",calibration:"ZInD 校准"};
const arms={room:"PolyLayout 逐房独立",stock:"PolyLayout 历史分区",C1:"历史完整系统",
  one:"单次拟合",A0:"原始五选一",C0:"点估计再优化",A1:"距离分布",A2:"图像边缘",
  A3:"软共享轴",A4:"分布＋边缘",A5:"分布＋软轴",A6:"边缘＋软轴",A7:"分布＋边缘＋软轴",
  single:"单点固定方差",gaussian:"单高斯",roll:"分布错位",shift:"边缘错位",
  hard:"硬共享轴",height:"高度联合优化",rectangle:"矩形",mixed:"混合候选"};
const label=m=>m+" · "+(arms[m.split("/")[1]]||"");
const fmt=x=>(100*x).toFixed(2)+"%";
const delta=x=>x===null ? "N/A" : (x>0?"+":"")+(100*x).toFixed(2);
const score=x=>Array.isArray(x) ? fmt(x[0]) : x==="pending" ? "待跑" :
  x==="missing" ? "缺失" : x==="N/A" ? x : "失败 · "+x;
let ranked=[];
function options(id,values,describe,preferred){
  $(id).replaceChildren(...values.map(v=>new Option(describe(v),v)));
  if(values.includes(preferred)) $(id).value=preferred;
}
function load(){
  const rows=data[$("dataset").value];
  const all=[...new Set(rows.flatMap(r=>Object.keys(r.methods)))];
  const ours=all.filter(m=>/^Z[35]\//.test(m));
  const choices=["Poly/room",...["Poly/stock","C/C1",...ours].filter(m=>all.includes(m))];
  const ready=all.includes("Poly/room");
  const preferred=ready?"Poly/room":all.includes("Poly/stock")?"Poly/stock":"Poly/room";
  options("primary",ours,label,$("primary").value || "Z3/A4");
  options("ref",choices,m=>label(m)+(m==="Poly/room"&&!ready?"（待跑）":""),preferred);
  $("query").value="";
  filter();
}
function filter(){
  const key=$("dataset").value, a=$("primary").value, b=$("ref").value;
  const uid=$("room").value, query=$("query").value.trim().toLowerCase();
  const rows=rank(data[key],a,b);
  const matched=rows.filter(r=>r.d!==null).length;
  $("coverage").textContent="已评分房间 "+rows.length+" · 完整配对 "+matched+
    " · 暂不可比 "+(rows.length-matched)+"　|　仅展示已完成组的离线快照";
  ranked=rows.filter(r=>[r.room.uid,...r.room.ids].join(" ").toLowerCase().includes(query));
  const valid=ranked.filter(r=>r.d!==null).length;
  $("info").textContent="筛选结果 "+ranked.length+" 房 · 可排序 "+valid+
    " 房 · 差值单位为百分点";
  options("room",ranked.map(r=>r.room.uid),id=>id,uid);
  ranked.forEach(({room,d},i)=>{
    $("room").options[i].text=delta(d)+"　"+room.uid;
  });
  $("best").disabled=$("worst").disabled=valid===0;
  $("worst").onclick=()=>go(valid-1);
  go($("room").selectedIndex);
}
function go(index){
  $("room").selectedIndex=index;
  $("prev").disabled=index<=0;
  $("next").disabled=index<0 || index===ranked.length-1;
  $("details").style.display=index<0 ? "none" : "";
  if(index<0)return;
  const {room,a,b,d}=ranked[index], seed=Number($("seed").value);
  const left=$("primary").value,right=$("ref").value;
  $("uid").textContent=room.uid;
  $("delta").textContent=d===null?"N/A":delta(d)+" 个百分点";
  $("delta").className=d>0?"positive":d<0?"negative":"";
  $("headA").textContent=$("labelA").textContent=left;
  $("headB").textContent=$("labelB").textContent=right;
  const shared=m=>["A3","A5","A6","A7","single","gaussian","roll","shift","hard",
    "height","rectangle","mixed"].includes(m.split("/")[1]);
  $("context").textContent=(right==="Poly/stock"?"历史 PolyLayout 在区内共享朝向。":
    right==="Poly/room"?"PolyLayout 用该房间的输入独立推理。":
    right==="C/C1"?"C1 来自历史系统的双图结果。":"")+
    ([left,right].some(shared)?"含共享轴的方案可使用同组其他房间的信息。":"");
  $("scores").replaceChildren();
  function add(cells,active){
    const tr=$("scores").insertRow();
    if(active) tr.className="active";
    cells.forEach(text=>tr.insertCell().textContent=text);
  }
  for(const s of seeds){
    const x=record(room,left,s),y=record(room,right,s);
    const diff=Array.isArray(x)&&Array.isArray(y)?x[0]-y[0]:null;
    add([s,score(x),score(y),delta(diff)],seed===s);
  }
  add(["均值",a===null?"N/A":fmt(a),b===null?"N/A":fmt(b),delta(d)]);
  $("cameras").replaceChildren(...room.ids.map((id,i)=>{
    const line=document.createElement("code");line.textContent=(i+1)+" · "+id;return line;
  }));
  const p=record(room,left,seed),q=record(room,right,seed);
  const polys=[room.shapes[room.gt],...[p,q].map(x=>Array.isArray(x)?room.shapes[x[1]]:null)];
  const messages=["GT",left,right].flatMap((name,i)=>polys[i]?[]:[name+" 无可绘轮廓"]);
  $("unavailable").textContent=messages.join(" · ");
  plot(polys);
}
function plot(polys){
  const svg=$("plot");svg.replaceChildren();
  const points=polys.filter(Boolean).flat();
  if(!points.length)return;
  const xx=points.filter((_,i)=>i%2===0),yy=points.filter((_,i)=>i%2===1);
  const x=Math.min(...xx),y=Math.min(...yy),w=Math.max(...xx)-x,h=Math.max(...yy)-y;
  const scale=Math.min(540/w,326/h);
  function element(tag,attrs){
    const item=document.createElementNS("http://www.w3.org/2000/svg",tag);
    for(const [key,value] of Object.entries(attrs))item.setAttribute(key,value);
    svg.appendChild(item);return item;
  }
  polys.forEach((poly,i)=>{
    if(!poly || !$(["showGT","showA","showB"][i]).checked)return;
    const points=poly.map((coord,k)=>k%2 ? 182-(coord-y-h/2)*scale : 300+(coord-x-w/2)*scale);
    element("polygon",{points:points.join(" "),stroke:["#344653","#007567","#c65117"][i],
      "stroke-linejoin":"round","stroke-width":[5,3,3][i],"stroke-dasharray":i===2?"8 5":"none",
      fill:i===0?"#dfe5eb":"none"});
  });
  const metres=[.1,.2,.5,1,2,5,10,20,50].filter(m=>m*1000*scale<130).pop();
  if(metres){
    const end=24+metres*1000*scale;
    element("path",{d:"M24 375 V385 M24 380 H"+end+" M"+end+" 375 V385",stroke:"#415563","stroke-width":2});
    element("text",{x:end+8,y:385,fill:"#415563"}).textContent=metres+" m";
  }
}
if(Object.keys(data).length){
  $("viewer").hidden=false;
  options("dataset",Object.keys(data),k=>{const [s,n]=k.split("_");return names[s]+" · "+n+" 图";});
  $("dataset").onchange=load;
  $("primary").onchange=$("ref").onchange=$("query").oninput=filter;
  for(const id of ["room","seed","showGT","showA","showB"])$(id).onchange=()=>go($("room").selectedIndex);
  $("best").onclick=()=>go(0);
  $("prev").onclick=()=>go($("room").selectedIndex-1);
  $("next").onclick=()=>go($("room").selectedIndex+1);
  load();
}
"""
