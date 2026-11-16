#!/usr/bin/env python3
"""Freeze new image holdout and prediction-blind review manifest; never reads predictions."""
import hashlib,json,os,pathlib,shutil
from portallayout.opening_benchmark.data import public_input
from portallayout.datasets.zind_floor_dataset import safe_path
from portallayout.utils.room_feature_cache import content_hash,write_json_atomic
from tools.opening_benchmark import get_house_labels

base=pathlib.Path('outputs/opening_recall_comparison_20261108');out=base/'controlled_round_20261115';out.mkdir(parents=True,exist_ok=True)
raw=pathlib.Path('/home/feixia/pythonProject/AAAsrk/zind/data');salve=pathlib.Path('/home/feixia/pythonProject/AAAsrk/salve/data/ZInD_HorizonNet_predictions/horizon_net');protocol_path=pathlib.Path('experiments/opening_recall_comparison_20261108/protocol_conservative.json');protocol=json.loads(protocol_path.read_text());previous=base/'frozen_test_full_500_20261110/inputs.jsonl';devpath=base/'fused_A_20261110/frozen_splits/calibration.labels.raw.jsonl'
manifest_path=out/'holdout/manifest.json'
if manifest_path.exists():
 m=json.loads(manifest_path.read_text())
 if m['protocol_sha256']!=content_hash(protocol_path) or m['previous_inputs_sha256']!=content_hash(previous):raise ValueError('frozen inputs changed')
 for name,sha in m['outputs_sha256'].items():
  if content_hash(manifest_path.parent/name)!=sha:raise ValueError('frozen holdout changed')
 print(json.dumps({'status':'existing_holdout_verified','selected':m['selected_images']}));raise SystemExit
labels,missing,source_hashes=get_house_labels(str(raw),protocol['test_candidate']);previous_ids={json.loads(s)['pano_id'] for s in previous.open() if s.strip()};eligible=[];excluded={'previously_selected':0,'source_issues':0,'missing_image':0,'missing_salve':0}
for row in labels:
 uid=row['pano_id']
 if uid in previous_ids:excluded['previously_selected']+=1;continue
 if row.get('source_issues'):excluded['source_issues']+=1;continue
 if not safe_path(str(raw),row['image_relative_path']).is_file():excluded['missing_image']+=1;continue
 if not (salve/row['house_id']/(pathlib.Path(uid).stem+'.json')).is_file():excluded['missing_salve']+=1;continue
 key=hashlib.sha256(('controlled-round-20261115\0holdout\0'+uid).encode()).digest();eligible.append((key,uid,row))
eligible.sort(key=lambda x:(x[0],x[1]));chosen=[x[2] for x in eligible[:500]]
if len({r['pano_id'] for r in chosen})!=len(chosen):raise ValueError('duplicate holdout identity')
if not chosen:raise ValueError('no available holdout images')
root=manifest_path.parent;root.mkdir(parents=True,exist_ok=True)
for name,rows in [('labels.raw.jsonl',chosen),('inputs.jsonl',[public_input(x) for x in chosen])]:
 path=root/name
 with path.open('x') as f:
  for row in rows:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
m={'schema_version':'controlled-opening.holdout.v1','status':'frozen','role':'heldout_images_in_previously_accessed_houses','sample_rule':'SHA256 controlled-round-20261115 and pano_id; no model outputs; exclude previously selected 500','requested_images':500,'selected_images':len(chosen),'eligible_after_exclusion':len(eligible),'selected_houses':len({r['house_id'] for r in chosen}),'missing_houses':missing,'excluded':excluded,'exposure':'old houses accessed; backbone and external pretraining exposure unknown','source_annotations_sha256':source_hashes,'protocol_sha256':content_hash(protocol_path),'previous_inputs_sha256':content_hash(previous),'outputs_sha256':{n:content_hash(root/n) for n in ('labels.raw.jsonl','inputs.jsonl')}};write_json_atomic(manifest_path,m)
# Blind, house-round-robin sample. Only images and projected GT go to reviewers.
def sample(rows,count,salt):
 groups={}
 for r in rows:groups.setdefault(r['house_id'],[]).append(r)
 key=lambda x:hashlib.sha256((salt+'\0'+x).encode()).hexdigest()
 for vs in groups.values():vs.sort(key=lambda r:key(r['pano_id']))
 houses=sorted(groups,key=key);picked=[]
 while len(picked)<count:
  changed=False
  for house in houses:
   if groups[house]:picked.append(groups[house].pop(0));changed=True
   if len(picked)==count:break
  if not changed:break
 return picked
dev=[json.loads(s) for s in devpath.open() if s.strip()];selected=[('development',r) for r in sample(dev,60,'controlled-review-dev')] + [('holdout',r) for r in sample(chosen,40,'controlled-review-holdout')]
review=out/'blind_review';images=review/'images';images.mkdir(parents=True,exist_ok=True);entries=[]
for idx,(role,row) in enumerate(selected):
 src=safe_path(str(raw),row['image_relative_path']);dst=images/('%03d.jpg'%idx)
 if not dst.exists():
  try:os.link(src,dst)
  except OSError:shutil.copyfile(src,dst)
 instances=[{k:v for k,v in item.items() if k in ('instance_id','category','u_start','u_end','wraps_seam','full_circle')} for item in row['instances'] if item['category'] in ('door','opening')]
 entries.append({'pano_id':row['pano_id'],'house_id':row['house_id'],'role':role,'image':'images/%03d.jpg'%idx,'instances':instances})
write_json_atomic(review/'manifest.json',{'schema_version':'controlled-opening.blind-review.v1','status':'pending_manual_review','sampling':'house-round-robin SHA256, independent of model outputs','roles':{'development_requested':60,'holdout_requested':40,'development_selected':sum(x['role']=='development' for x in entries),'holdout_selected':sum(x['role']=='holdout' for x in entries)},'holdout_manifest_sha256':content_hash(manifest_path),'development_labels_sha256':content_hash(devpath),'entries':entries})
# Page contains no predicted candidates, scores, or model names.
html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>门后可见性盲审</title><style>body{font:16px sans-serif;max-width:1200px;margin:auto}canvas{width:100%;height:auto;border:1px solid}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:6px}button{margin:5px;padding:7px}small{color:#555}</style><h1>门后特征可见性盲审</h1><p>图中线条仅是原始投影标注，不包含任何模型预测。判断是否能辨认门后空间的结构、家具或其他具体特征。局部可见选“部分可见”；无法判断保持“未知”。不按门标签推断开闭。可编辑水平端点并添加漏标；只有确认整图标注完整才勾选完整。记录只保存在浏览器，结束请下载 JSONL。</p><label>审核人 <input id="who"></label><button onclick="download()">下载审核 JSONL</button><button onclick="go(-1)">上一张</button><button onclick="go(1)">下一张</button><span id="counter"></span><br><canvas id="canvas" width="1024" height="512"></canvas><p><label><input type="checkbox" id="done">本图已审核</label> <label><input type="checkbox" id="complete">确认全图门和开口清单完整</label></p><table><thead><tr><th>实例／类别</th><th>门后特征</th><th>标注状态</th><th>起点 u</th><th>终点 u</th></tr></thead><tbody id="items"></tbody></table><button onclick="add()">添加漏标</button><p><small>红线=door，橙线=opening；每对线为水平端点。保存完整清单前请检查全景左右接缝。</small></p><script>const records=__DATA__;const key='controlled_opening_review_20261115_v1';let state=JSON.parse(localStorage.getItem(key)||'null')||records.map(r=>({done:false,complete:false,items:r.instances.map(x=>({...x,behind:'unknown',status:'unknown'}))}));let i=0;const el=(tag,attrs={})=>Object.assign(document.createElement(tag),attrs);function save(){state[i].done=document.getElementById('done').checked;state[i].complete=document.getElementById('complete').checked;localStorage.setItem(key,JSON.stringify(state))}function go(d){save();i=Math.max(0,Math.min(records.length-1,i+d));show()}function select(values,value,cb){let s=el('select');for(let [v,t] of values)s.add(el('option',{value:v,textContent:t}));s.value=value;s.onchange=()=>{cb(s.value);save();draw()};return s}function draw(){let c=document.getElementById('canvas'),ctx=c.getContext('2d'),img=new Image();img.onload=()=>{ctx.drawImage(img,0,0,1024,512);state[i].items.forEach((x,j)=>{ctx.strokeStyle=x.category==='door'?'red':'orange';ctx.lineWidth=3;for(let u of [x.u_start,x.u_end]){ctx.beginPath();ctx.moveTo(u*1024,0);ctx.lineTo(u*1024,512);ctx.stroke()}ctx.fillStyle=ctx.strokeStyle;ctx.font='bold 16px sans-serif';ctx.fillText(String(j+1),x.u_start*1024,20)})};img.src=records[i].image}function show(){document.getElementById('counter').textContent=`${i+1}/${records.length}  房屋 ${records[i].house_id}`;document.getElementById('done').checked=state[i].done;document.getElementById('complete').checked=state[i].complete;let body=document.getElementById('items');body.innerHTML='';state[i].items.forEach((x,j)=>{let tr=el('tr'),cells=Array.from({length:5},()=>el('td'));cells[0].textContent=`${j+1} ${x.instance_id||'新增'} ${x.category}`;cells[1].appendChild(select([['unknown','未知'],['visible','可辨认'],['partial','部分可见'],['not_visible','不可见']],x.behind,v=>x.behind=v));cells[2].appendChild(select([['unknown','未确认'],['confirmed','位置确认'],['rejected','不是此类目标']],x.status,v=>x.status=v));for(let k=0;k<2;k++){let key=k?'u_end':'u_start',inp=el('input',{type:'number',min:0,max:.999999,step:.0001,value:x[key]});inp.onchange=()=>{x[key]=Number(inp.value);save();draw()};cells[k+3].appendChild(inp)}cells.forEach(c=>tr.appendChild(c));body.appendChild(tr)});draw()}function add(){let category=prompt('类别：door 或 opening','door');if(!['door','opening'].includes(category))return;state[i].items.push({category,u_start:0,u_end:.1,behind:'unknown',status:'unknown',added:true});save();show()}function download(){save();let who=document.getElementById('who').value.trim();if(!who){alert('请填写审核人');return}let rows=[];for(let j=0;j<state.length;j++){let s=state[j];if(!s.done)continue;for(let x of s.items){if(!Number.isFinite(x.u_start)||!Number.isFinite(x.u_end)||x.u_start<0||x.u_start>=1||x.u_end<0||x.u_end>=1||x.u_start===x.u_end)throw Error('端点无效 '+records[j].pano_id)}rows.push({schema_version:'controlled-opening.review.v1',pano_id:records[j].pano_id,reviewer:who,reviewed_at:new Date().toISOString(),complete:s.complete,items:s.items})}if(!rows.length){alert('没有已审核图');return}let a=el('a',{href:URL.createObjectURL(new Blob([rows.map(x=>JSON.stringify(x)).join('\\n')+'\\n'],{type:'application/x-ndjson'})),download:'visible_behind_reviews.jsonl'});a.click();URL.revokeObjectURL(a.href)}show();</script></html>'''.replace('__DATA__',json.dumps(entries,ensure_ascii=False,separators=(',',':')))
(review/'index.html').write_text(html,encoding='utf8');print(json.dumps({'status':'created','holdout_images':len(chosen),'review_images':len(entries),'missing_houses':missing},ensure_ascii=False))
