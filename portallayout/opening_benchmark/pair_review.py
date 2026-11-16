"""Prediction-blind side-by-side review of multiple opening correspondences."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .pair_labels import pair_review_template
from .review import make_review_package


def make_pair_review_package(pair_inputs, labels, raw_root, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    templates = pair_review_template(pair_inputs, labels)
    views = {x["pano_id"]: x for x in labels}
    used_ids = sorted({x[k] for x in pair_inputs for k in ("pano_a", "pano_b")})
    used = [views[uid] for uid in used_ids]
    make_review_package(used, raw_root, out / "views")
    images = {uid: "views/images/{:03d}.jpg".format(index) for index, uid in enumerate(used_ids)}
    for row in templates:
        row["image_a"], row["image_b"] = images[row["pano_a"]], images[row["pano_b"]]
    data = json.dumps(templates, ensure_ascii=False).replace("<", "\\u003c")
    storage_key = "portallayout-opening-pair-review-" + hashlib.sha256(data.encode()).hexdigest()
    page = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>开口对应盲审</title><style>
body{font:15px sans-serif;max-width:1500px;margin:20px auto;line-height:1.5}.panos{display:flex;gap:12px}.panos img{width:49%;object-fit:contain;border:1px solid #aaa}button{padding:6px;margin:4px}select{max-width:410px}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:5px}
</style><h1>图像对共享开口盲审</h1><p>只使用图片和人工审核的单图标签；绿色 door、橙色 opening、青色 window。door 后的方括号表示该视角的开闭状态。可记录闭门的结构对应，但打开门主指标只统计两侧均明确 open 的真实对应；开闭未知不自动视为 open。默认 unknown；不能判断时保持 unknown。正对可添加多条一一对应，负对需两张图的开口清单都已完整审核且无未判定目标。</p>
<label>审核人 <input id="reviewer"></label><button onclick="prev()">上一对</button><button onclick="next()">下一对</button><button onclick="download()">下载图像对审核 JSONL</button>
<p id="counter"></p><p id="info"></p><div class="panos"><img id="a"><img id="b"></div>
<p>结论 <select id="label" onchange="save()"><option>unknown</option><option>positive</option><option>negative</option></select> <label><input type="checkbox" id="reviewed" onchange="save()"> 本图像对已人工核对</label> <label><input type="checkbox" id="complete" onchange="save()"> 已确认完整对应集合</label></p>
<table><thead><tr><th>左图已确认实例</th><th>右图已确认实例</th><th>操作</th></tr></thead><tbody id="rows"></tbody></table><button onclick="add()">添加共享开口</button><p>备注 <input id="note" oninput="save()"></p>
<script>const data=__DATA__,storageKey=__STORAGE_KEY__; let i=0;let states=data.map(()=>({reviewed:false,label:'unknown',complete:false,note:'',matches:[]}));
try{const old=JSON.parse(localStorage.getItem(storageKey)||'null');if(old&&old.states&&old.states.length===states.length){states=old.states;document.getElementById('reviewer').value=old.reviewer||''}}catch(e){}
function persist(){try{localStorage.setItem(storageKey,JSON.stringify({states:states,reviewer:document.getElementById('reviewer').value}))}catch(e){}}document.getElementById('reviewer').oninput=persist;
function make(tag,props={}){let n=document.createElement(tag);Object.assign(n,props);return n}
function select(choices,value,callback){let n=make('select');let empty=make('option',{value:'',textContent:'请选择'});n.appendChild(empty);choices.filter(x=>x.review_status==='confirmed'&&x.visibility==='visible').forEach(x=>n.appendChild(make('option',{value:x.instance_id,textContent:x.category+(x.category==='door'?' ['+(x.door_state||'unknown')+']':'')+' | '+x.instance_id})));n.value=value;n.onchange=e=>{callback(e);persist()};return n}
function show(){let r=data[i],s=states[i];document.getElementById('counter').textContent=`${i+1} / ${data.length}`;document.getElementById('info').textContent=r.relation_scope+' | '+r.pano_a+' ↔ '+r.pano_b;document.getElementById('a').src=r.image_a;document.getElementById('b').src=r.image_b;document.getElementById('label').value=s.label;document.getElementById('reviewed').checked=s.reviewed;document.getElementById('complete').checked=s.complete;document.getElementById('note').value=s.note;let body=document.getElementById('rows');body.replaceChildren();s.matches.forEach((m,j)=>{let tr=make('tr');let a=select(r.instance_choices_a,m.a,e=>m.a=e.target.value),b=select(r.instance_choices_b,m.b,e=>m.b=e.target.value);for(let n of [a,b]){let td=make('td');td.appendChild(n);tr.appendChild(td)}let td=make('td'),btn=make('button',{textContent:'删除'});btn.onclick=()=>{s.matches.splice(j,1);persist();show()};td.appendChild(btn);tr.appendChild(td);body.appendChild(tr)})}
function save(){let s=states[i];s.label=document.getElementById('label').value;s.reviewed=document.getElementById('reviewed').checked;s.complete=document.getElementById('complete').checked;s.note=document.getElementById('note').value;persist()}function prev(){save();i=Math.max(0,i-1);show()}function next(){save();i=Math.min(data.length-1,i+1);show()}function add(){states[i].matches.push({a:'',b:''});persist();show()}
function download(){save();let reviewer=document.getElementById('reviewer').value.trim();if(!reviewer){alert('请填写审核人');return}try{let time=new Date().toISOString();let rows=data.flatMap((r,j)=>{let s=states[j];if(!s.reviewed)return [];if(s.label!=='unknown'&&!s.complete)throw Error('已知关系需要完整对应集合: '+r.pair_id);if(s.label==='positive'&&!s.matches.length)throw Error('正对需要对应实例: '+r.pair_id);if(s.label==='negative'&&s.matches.length)throw Error('负对不能包含对应: '+r.pair_id);let corrs=s.matches.map(m=>{let a=r.instance_choices_a.find(x=>x.instance_id===m.a),b=r.instance_choices_b.find(x=>x.instance_id===m.b);if(!a||!b||a.category!==b.category)throw Error('请选择同类的已确认实例: '+r.pair_id);return {instance_a:m.a,instance_b:m.b,category:a.category}});return [{pair_id:r.pair_id,reviewer:reviewer,reviewed_at:time,label:s.label,correspondence_complete:s.complete,correspondences:corrs,note:s.note}]});if(!rows.length)throw Error('请先勾选已人工核对的图像对');let blob=new Blob([rows.map(x=>JSON.stringify(x)).join('\n')+'\n'],{type:'application/x-ndjson'});let a=make('a',{href:URL.createObjectURL(blob),download:'pair_reviews.jsonl'});a.click();URL.revokeObjectURL(a.href)}catch(e){alert(e.message)}} show();</script></html>'''.replace("__DATA__", data).replace("__STORAGE_KEY__", json.dumps(storage_key))
    (out / "index.html").write_text(page, encoding="utf-8")
    return {"pairs": len(templates), "images": len(used), "prediction_blind": True, "index": "index.html"}
