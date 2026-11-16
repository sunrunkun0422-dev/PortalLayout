"""Build a local, prediction-blind review package from provisional labels."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

from PIL import Image, ImageDraw

from portallayout.datasets.zind_floor_dataset import safe_path
from .circular import CircularInterval


def make_review_package(labels, raw_root, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    images = out / "images"
    images.mkdir()
    records = []
    colors = {"door": "lime", "opening": "orange", "window": "cyan"}
    for index, label in enumerate(labels):
        path = safe_path(raw_root, label["image_relative_path"])
        with Image.open(path) as source:
            image = source.convert("RGB").resize((1024, 512), Image.BICUBIC)
        draw = ImageDraw.Draw(image)
        for i, instance in enumerate(label["instances"]):
            color = colors.get(instance["category"], "white")
            interval = CircularInterval.from_record(instance)
            for endpoint in (interval.start, interval.end):
                x = int(round(endpoint * 1024)) % 1024
                draw.line((x, 0, x, 511), fill=color, width=2)
            x = int(interval.start * 1024) % 1024
            draw.text((x, 5 + (i % 12) * 15), "{}:{}".format(instance["category"], i), fill=color)
        filename = "{:03d}.jpg".format(index)
        image.save(images / filename, quality=82)
        records.append({"pano_id": label["pano_id"], "image": "images/" + filename,
                        "source_issues": label["source_issues"], "instances": label["instances"],
                        "annotation_complete": label.get("annotation_complete", "unknown"),
                        "prior_review_note": label.get("review", {}).get("note", "")})
    serialized = json.dumps(records, ensure_ascii=False).replace("<", "\\u003c")
    storage_key = "portallayout-opening-review-" + hashlib.sha256(serialized.encode()).hexdigest()
    page = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>开口标注盲审</title><style>
body{font:15px sans-serif;max-width:1150px;margin:24px auto;line-height:1.5}
img{max-width:100%;border:1px solid #bbb} table{border-collapse:collapse;width:100%}
td,th{border:1px solid #bbb;padding:5px}input[type=number]{width:75px}
.warn{color:#92400e} textarea{width:95%}button{padding:6px;margin:4px}
</style><h1>全景开口标签盲审</h1>
<p>只显示 ZInD 投影标注：绿色 door、橙色 opening、青色 window；竖线是水平端点，不代表模型结果。door 的开闭状态与可见性分开：open 表示能看到门开启形成的门洞；closed 表示门关闭；partial 表示部分开启但无法确认门洞是否满足口径；无法判断选 unknown。主指标只统计 open，partial/unknown 暂不计入分母。只有确认全图标注完整后才勾选完整；添加漏标时填写归一化水平端点，支持 start &gt; end 跨接缝。校正水平边界后，DQ 训练还需要四个竖向端点。</p>
<label>审核人 <input id="reviewer" placeholder="姓名或代号"></label>
<button onclick="previous()">上一张</button><button onclick="next()">下一张</button>
<button onclick="download()">下载 JSONL 审核结果</button><p id="counter"></p>
<h2 id="title"></h2><img id="image"><p id="issues" class="warn"></p>
<label><input type="checkbox" id="reviewed" onchange="save()"> 本图已人工核对（可保留 unknown）</label>
<label><input type="checkbox" id="complete" onchange="save()"> 已确认该图目标清单完整</label>
<label><input type="checkbox" id="resolved" onchange="save()"> 已逐项核实并解决上列源数据问题</label>
<table><thead><tr><th>实例</th><th>类别</th><th>门开闭状态</th><th>审核</th><th>可见性</th><th>遮挡</th><th>起点 u</th><th>终点 u</th><th>竖向 top0,bottom0,top1,bottom1</th><th>备注</th></tr></thead><tbody id="rows"></tbody></table>
<button onclick="addRow()">添加漏标实例</button><p>图像备注 <input id="note" oninput="save()"></p>
<script>
const records=__DATA__, storageKey=__STORAGE_KEY__; let current=0;
let states=records.map(r=>({reviewed:false,complete:r.annotation_complete==='confirmed',resolved:false,note:r.prior_review_note||'',items:r.instances.map(x=>({id:x.instance_id,category:x.category,doorState:x.door_state||'unknown',status:x.review_status==='unreviewed'?'unknown':x.review_status,visibility:x.visibility,occlusion:x.occlusion||'unknown',start:x.u_start,end:x.u_end,full:x.full_circle,vertical:(x.vertical_endpoints||[]).join(','),note:x.review_note||''})),additions:[]}));
try{const old=JSON.parse(localStorage.getItem(storageKey)||'null');if(old&&old.states&&old.states.length===states.length){states=old.states;document.getElementById('reviewer').value=old.reviewer||''}}catch(e){}
function persist(){try{localStorage.setItem(storageKey,JSON.stringify({states:states,reviewer:document.getElementById('reviewer').value}))}catch(e){}}
document.getElementById('reviewer').oninput=persist;
function el(tag,props={}) {const n=document.createElement(tag); Object.assign(n,props); return n}
function select(values,value,fn){let x=el('select');values.forEach(v=>{let o=el('option',{value:v,textContent:v});x.appendChild(o)});x.value=value;x.onchange=e=>{fn(e);persist()};return x}
function show(){let r=records[current],s=states[current]; document.getElementById('counter').textContent=`${current+1} / ${records.length}`;document.getElementById('title').textContent=r.pano_id;document.getElementById('image').src=r.image;document.getElementById('issues').textContent='源数据问题: '+(r.source_issues.join('; ')||'无');document.getElementById('reviewed').checked=s.reviewed;document.getElementById('complete').checked=s.complete;document.getElementById('resolved').checked=s.resolved;document.getElementById('note').value=s.note;let body=document.getElementById('rows');body.replaceChildren();
 [...s.items,...s.additions].forEach((v,i)=>{let tr=el('tr');let id=el('td',{textContent:v.id||'新增 '+i});tr.appendChild(id);let fields=[select(['door','opening','window','unknown'],v.category,e=>{v.category=e.target.value}),select(['unknown','open','closed','partial'],v.doorState||'unknown',e=>{v.doorState=e.target.value}),select(['unknown','confirmed','rejected'],v.status,e=>{v.status=e.target.value}),select(['unknown','visible','not_visible'],v.visibility,e=>{v.visibility=e.target.value}),select(['unknown','none','partial','heavy'],v.occlusion,e=>{v.occlusion=e.target.value})];
 for(const key of ['start','end']){let x=el('input',{type:'number',min:'0',max:'0.999999999',step:'any',value:v[key]});x.oninput=e=>{v[key]=Number(e.target.value);v.full=false;persist()};fields.push(x)}let vert=el('input',{value:v.vertical,placeholder:'可留空'});vert.oninput=e=>{v.vertical=e.target.value;persist()};fields.push(vert);let note=el('input',{value:v.note});note.oninput=e=>{v.note=e.target.value;persist()};fields.push(note); fields.forEach(x=>{let td=el('td');td.appendChild(x);tr.appendChild(td)});body.appendChild(tr)});
}
function save(){let s=states[current];s.reviewed=document.getElementById('reviewed').checked;s.complete=document.getElementById('complete').checked;s.resolved=document.getElementById('resolved').checked;s.note=document.getElementById('note').value;persist()}
function previous(){save();current=Math.max(0,current-1);show()} function next(){save();current=Math.min(records.length-1,current+1);show()}
function addRow(){states[current].additions.push({id:null,category:'door',doorState:'unknown',status:'unknown',visibility:'unknown',occlusion:'unknown',start:0,end:0.1,full:false,vertical:'',note:''});persist();show()}
function convert(v,addition){if(v.status==='confirmed'&&v.visibility!=='visible')throw Error('confirmed 必须选择 visible');if(addition&&v.status==='rejected')throw Error('新增实例不能选择 rejected');if(!Number.isFinite(v.start)||!Number.isFinite(v.end)||v.start<0||v.start>=1||v.end<0||v.end>=1||(!v.full&&v.start===v.end))throw Error('水平端点无效');let q={category:v.category,status:v.status,visibility:v.visibility,occlusion:v.occlusion,note:v.note,interval:{u_start:v.start,u_end:v.end,wraps_seam:!v.full&&v.start>v.end,full_circle:v.full}};if(v.category==='door')q.door_state=v.doorState||'unknown';if(!addition)q.instance_id=v.id;if(v.vertical.trim()){q.vertical_endpoints=v.vertical.split(',').map(Number);if(q.vertical_endpoints.length!==4||q.vertical_endpoints.some(x=>!Number.isFinite(x)||x<0||x>1))throw Error('竖向端点需要四个 0 到 1 之间的数字')}return q}
function download(){save();let reviewer=document.getElementById('reviewer').value.trim();if(!reviewer){alert('请填写审核人');return}try{let now=new Date().toISOString();let rows=records.flatMap((r,i)=>{let s=states[i];if(!s.reviewed)return [];if(s.complete&&r.source_issues.length&&!s.resolved)throw Error(r.pano_id+' 源数据问题尚未确认');return [{pano_id:r.pano_id,reviewer:reviewer,reviewed_at:now,exhaustive:s.complete,resolved_source_issues:s.resolved?r.source_issues:[],instances:s.items.map(v=>convert(v,false)),additions:s.additions.map(v=>convert(v,true)),note:s.note}]});if(!rows.length)throw Error('请先勾选已人工核对的图像');let blob=new Blob([rows.map(x=>JSON.stringify(x)).join('\n')+'\n'],{type:'application/x-ndjson'});let a=el('a',{href:URL.createObjectURL(blob),download:'opening_reviews.jsonl'});a.click();URL.revokeObjectURL(a.href)}catch(e){alert(e.message)}} show();
</script></html>'''.replace("__DATA__", serialized).replace("__STORAGE_KEY__", json.dumps(storage_key))
    (out / "index.html").write_text(page, encoding="utf-8")
    return {"images": len(records), "prediction_blind": True, "index": "index.html"}
