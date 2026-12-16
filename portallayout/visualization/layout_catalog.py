"""Export a local-only, on-demand panorama browser from the three dataset indexes."""
import csv
import json
from pathlib import Path, PurePosixPath
from urllib.parse import quote


def export_catalog(root: Path) -> Path:
    """Pack only browsing fields. No images or geometric annotations are embedded."""
    def rows(name):
        with (root / "index" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                yield (row["split"], row["house"], row["floor"]), row

    floors = {}
    for key, row in rows("floors"):
        split, house, floor = key
        floors[key] = dict(split=split, house=house, floor=floor, rooms={},
                           **{k: int(row[k]) for k in ("rgb", "posed", "metric", "strict_two", "partial_two")})
    for key, row in rows("rooms"):
        floors[key]["rooms"][row["room"]] = dict(views=[], **{
            k: int(row[k]) for k in ("rgb", "posed", "centers")})
    for key, row in rows("observations"):
        path = row["rgb_path"]
        if not path:
            continue
        if PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts or "\\" in path:
            raise ValueError("Unsafe catalog image path: " + path)
        floors[key]["rooms"][row["room"]]["views"].append(
            [row["pano"], quote(path), int(row["posed"]), int(row["draw_order"] or 0)])
    data = sorted(floors.values(), key=lambda f: (f["house"], f["floor"]))
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    dest = root / "index.html"
    dest.write_text(_PAGE.replace("__DATA__", payload), encoding="utf-8")
    return dest


_PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>整层全景目录 · PortalLayout</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:26px 4vw;max-width:1400px;background:#f3f5f3;color:#162f34;
font:14px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}header,nav,.line{display:flex;align-items:center;
gap:12px;justify-content:space-between;flex-wrap:wrap}h1,h2,h3,p{margin:0}h1{font-size:27px}h2{font-size:22px}
small,p,label{color:#586e75}small{font-size:13px}b,a{color:#006d62}a{text-underline-offset:4px}
main{display:grid;grid-template-columns:320px 1fr;align-items:start;gap:20px;margin-top:20px}
aside,article,dialog{background:white;border:1px solid #d7e2df;border-radius:14px;padding:20px;min-width:0}
button,input,select{font:inherit;color:inherit;border:1px solid #cddcd7;background:white;border-radius:7px;
padding:6px 10px;max-width:100%}button,select{cursor:pointer}button:hover{background:#e9f5f0}
button:disabled{opacity:.4;cursor:default}button:focus-visible{outline:2px solid #007a67}
input{width:100%;margin:4px 0 8px}select{flex:1;min-width:0;padding-inline:4px}
#list{margin:12px 0}#list button{display:flex;width:100%;justify-content:space-between;align-items:center;
padding:11px 8px;border:none}#list .active,.chosen{color:#fff;background:#126957}
#list .active small{color:#d6f5ee}.strip{padding:13px 15px;background:#edf6f2;margin:14px 0;border-radius:8px}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:left}
th,td{padding:9px 7px;border-bottom:1px solid #e3eae7}th{color:#537073;font-weight:500}
td button{padding:3px 10px;color:#076658}.grid{display:flex;gap:7px;flex-wrap:wrap;white-space:normal}
.grid button{font-size:13px;padding:6px 9px}.other{border-style:dashed;color:#586e75}
dialog{width:min(92vw,980px);color:inherit}dialog::backdrop{background:#132732ce}
img{display:block;width:100%;max-height:70vh;object-fit:contain;margin-top:14px}
footer{border-top:1px solid #d6dfdc;margin-top:22px;padding-block:16px}footer p+p{margin-top:6px}
@media(max-width:820px){main{grid-template-columns:1fr}#list{max-height:165px;overflow:auto}aside,article{padding:14px}}
</style>
<header><div><b>PortalLayout　/　ZInD</b><h1>整层全景目录</h1></div>
<div class="line"><span id="total"></span><button id="example">查看历史案例 0528</button></div></header>
<main><aside><label for="search">搜索住宅编号</label><input id="search" placeholder="例如 0528" type="search">
<div class="line"><select id="split" aria-label="住宅划分"><option value="">全部划分</option>
<option value="train">训练</option><option value="val">验证</option><option value="test">测试</option></select>
<select id="scope" aria-label="双图覆盖"><option value="">全部楼层</option><option>完整双图</option>
<option>部分双图</option><option>无双图对照</option></select></div>
<div id="list"></div><nav><button id="prev">上页</button><small id="page"></small><button id="next">下页</button></nav>
</aside><article id="detail"></article></main>
<footer><p><b>主集</b>　保留整层全部可读 RGB 全景。已知位姿输入另列，限有米制尺度、位姿和相机高度有效的室内全景。</p>
<p><b>完整双图</b>　楼层至少有两间房，每间房至少有两个独立可用机位。部分双图仅供对应房间比较，不能代表整层。</p>
<p>图像按需从本地读取。0528 一层曾用于诊断。　<a href="index/floors.csv">楼层表</a>　<a href="index/rooms.csv">房间表</a>　<a href="index/observations.csv">全景表</a></p></footer>
<dialog id="preview"><div class="line"><h3 id="caption"></h3><a target="_blank" rel="noopener" id="link">打开原图</a>
<form method="dialog"><button>关闭</button></form></div><img id="photo" alt="全景预览"></dialog>
<script type="application/json" id="data">__DATA__</script>
<script>
const $=id=>document.getElementById(id), data=JSON.parse($('data').textContent), size=9;
const names={train:'训练',val:'验证',test:'测试'}, scope=f=>f.strict_two?'完整双图':f.partial_two?'部分双图':'无双图对照';
const title=f=>f.house+' / '+f.floor, fmt=n=>n.toLocaleString('zh-CN');
function add(parent,tag,text='',cls=''){
  const el=document.createElement(tag); el.textContent=text; el.className=cls; parent.append(el); return el;
}
function showRoom(table,f,id,r){
  const row=add(table,'tr'), room=id.replace('complete_room_',''), labels=[], counts=new Map();
  for(const [pano] of r.views) counts.set(pano,(counts.get(pano)||0)+1);
  const seen=new Map();
  for(const [pano] of r.views){
    seen.set(pano,(seen.get(pano)||0)+1);
    labels.push(pano.replace('pano_','')+(counts.get(pano)>1?'·'+seen.get(pano):''));
  }
  const drawn=[1,2].map(order=>labels[r.views.findIndex(v=>v[3]===order)]);
  for(const x of [room,r.rgb,r.posed,r.centers,drawn.every(Boolean)?drawn.join('、'):'—']) add(row,'td',x);
  const toggle=add(add(row,'td'),'button','查看');
  toggle.disabled=!r.views.length;
  const more=add(table,'tr'), box=add(more,'td'); box.colSpan=6; more.hidden=true;
  toggle.onclick=()=>{
    more.hidden=!more.hidden; toggle.textContent=more.hidden?'查看':'收起';
    if(more.hidden||box.childElementCount) return;
    const grid=add(box,'div','','grid');
    r.views.forEach(([,src,posed,order],i)=>{
      const label='机位 '+labels[i]+(order?' · 抽取 '+order:!posed?' · 仅 RGB':'');
      add(grid,'button',label,order?'chosen':posed?'':'other').onclick=()=>{
        $('caption').textContent=title(f)+'　房间 '+room+'　'+label;
        $('photo').src=src; $('link').href=src; $('preview').showModal();
      };
    });
  };
}
function detail(f){
  const panel=$('detail'); panel.replaceChildren();
  if(!f) return add(panel,'p','没有符合条件的楼层，请调整筛选。');
  const head=add(panel,'div','','line'); add(head,'h2',title(f));
  add(head,'b',names[f.split]+'　·　'+scope(f));
  const rooms=Object.entries(f.rooms), picked=rooms.filter(([,r])=>r.centers>=2).length;
  add(panel,'div',rooms.length+' 间房　 /　'+f.rgb+' 张全景　 /　'+f.posed+' 张已知位姿可用　 /　'+
    (f.metric?'有米制尺度':'缺米制尺度'),'strip');
  add(panel,'p',picked+' 间房具备双机位。点「查看」选择机位预览，绿色实底为抽中机位。');
  const table=add(add(panel,'div','','scroll'),'table'), tr=add(table,'tr');
  for(const x of ['房间','RGB','室内可用','独立机位','双图机位号','预览']) add(tr,'th',x);
  for(const [id,r] of rooms) showRoom(table,f,id,r);
}
let filtered=[],page=0;
function render(selected=filtered[page*size]){
  const list=$('list'); list.replaceChildren();
  for(const f of filtered.slice(page*size,(page+1)*size)){
    const button=add(list,'button',title(f),selected===f?'active':'');
    add(button,'small',names[f.split]+' · '+f.rgb+' 张'); button.onclick=()=>render(f);
  }
  $('page').textContent=filtered.length+' 层　'+(filtered.length?page+1:0)+' / '+Math.ceil(filtered.length/size);
  $('prev').disabled=page===0; $('next').disabled=(page+1)*size>=filtered.length; detail(selected);
}
function filter(selected){
  const q=$('search').value.trim(), split=$('split').value, s=$('scope').value;
  filtered=data.filter(f=>f.house.includes(q)&&(!split||f.split===split)&&(!s||scope(f)===s));
  page=Math.floor(Math.max(0,filtered.indexOf(selected))/size); render(selected);
}
const example=data.find(f=>f.house==='0528'&&f.floor==='floor_01');
$('total').textContent=fmt(new Set(data.map(f=>f.house)).size)+' 户　'+fmt(data.length)+' 层　'+fmt(data.reduce((n,f)=>n+f.rgb,0))+' 张全景';
$('example').hidden=!example; $('example').onclick=()=>{$('search').value=$('split').value=$('scope').value=''; filter(example);};
for(const id of ['search','split','scope']) $(id).oninput=()=>filter();
$('prev').onclick=()=>{page--;render();}; $('next').onclick=()=>{page++;render();}; filter(example);
</script></html>"""
