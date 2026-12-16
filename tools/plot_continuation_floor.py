"""Make a local visual casebook from frozen floor inference JSONs, without rerunning models."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MPath
from shapely.geometry import shape
from shapely.geometry.polygon import orient
from shapely.ops import polylabel, unary_union

plt.rcParams.update({"font.family":["Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus":False,
                     "pdf.fonttype":42,"hatch.linewidth":.65})
INK="#142f45"
BLUE="#176964"
MUTED="#526e84"
MISS="#f5ae83"
EXCESS="#9cbdec"
COLORS=["#98d5cd","#f6cc70","#93b4e0","#e7a0ad","#b8c98b","#c3a2d8","#acc9ed","#ffd0a1","#a8ced2"]
LABELS={"gt":"标注平面","independent":"PolyLayout 逐房","joint":"PolyLayout 九房联合",
        "B3":"B3  延伸深度","T1":"T1  单图深度修正","T2":"T2  跨视图融合","T3":"T3  分界监督",
        "T4":"T4  完整模型","D":"T3  分类与融合解耦","V":"T4  视觉特征增强"}
for k in ("B3","T2","T3","T4","D"):
    LABELS[k+"_review"]=LABELS[k]+" + 矩形复核"


def parts(g):
    if g.is_empty:
        return
    if g.geom_type=="Polygon":
        yield g
    else:
        for part in getattr(g,"geoms",()):
            yield from parts(part)


def paint(ax,g,color,edge="none",lw=0,**kw):
    for part in parts(g):
        p=orient(part)
        rings=[MPath(list(r.coords),closed=True) for r in (p.exterior,*p.interiors)]
        ax.add_patch(PathPatch(MPath.make_compound_path(*rings),facecolor=color,
                               edgecolor=edge,lw=lw,**kw))


def outline(ax,regions,ls="-",color=INK,lw=1):
    for g in regions.values():
        for p in parts(g):
            ax.plot(*p.exterior.xy,color=color,lw=lw,ls=ls,zorder=4)


def overlap(regions):
    return unary_union([x.intersection(y) for x,y in combinations(regions.values(),2)])


def frame(ax,box):
    x,y,u,v=box
    ax.set(xlim=(x-.65,u+.65),ylim=(y-.85,v+.75),aspect="equal")
    ax.axis("off")
    ax.plot([x,x+2],[y-.47,y-.47],c=INK,lw=1.75,solid_capstyle="butt")
    ax.text(x+2.24,y-.47,"2 m",size=7.5,va="center",color=MUTED)


def floor(ax,regions,gt,cams,box,style,compact=False):
    frame(ax,box)
    if style=="diff":
        a,b=unary_union(list(gt.values())),unary_union(list(regions.values()))
        paint(ax,a.intersection(b),"#e2f2ed")
        paint(ax,a.difference(b),MISS)
        paint(ax,b.difference(a),EXCESS)
        outline(ax,gt,(0,(3,2)),INK,.85)
        outline(ax,regions,"-",BLUE,1.2)
    else:
        for k,g in sorted(regions.items(),key=lambda e:-e[1].area):
            paint(ax,g,COLORS[int(k)-1])
        if style=="overlay":
            outline(ax,gt,(0,(2.5,2)),"#687686",.9)
        outline(ax,regions,lw=1.05 if compact else 1.28)
    if style!="truth":
        paint(ax,overlap(regions),"none","#a04444",.3,hatch="////")
    if style=="truth":
        for row in cams.values():
            for x,y in row:
                ax.scatter(x,y,s=11 if compact else 17,color=INK,edgecolors="white",lw=.6,zorder=5)
    if style not in ("diff",):
        for k,g in regions.items():
            free=g.difference(unary_union([p for j,p in regions.items() if j!=k]))
            largest=max(parts(free),key=lambda p:p.area,default=g)
            pt=polylabel(largest if largest.area>max(.5,.09*g.area) else g,tolerance=.04)
            ax.text(pt.x,pt.y,k,ha="center",va="center",color=INK,weight="bold",size=7.5 if compact else 9,
                    bbox=dict(boxstyle="round,pad=0.1",fc="white",alpha=.88,ec="none"),zorder=6)


def text(fig,x,y,s,size=10,color=INK,weight="normal",ha="left"):
    fig.text(x,y,s,fontsize=size,color=color,weight=weight,ha=ha,va="center")


def legend(fig,diff):
    items=[Line2D([0],[0],color=INK,lw=1.4,label="预测边界"),
           Line2D([0],[0],color=MUTED,lw=1,ls="--",label="标注边界"),
           Line2D([0],[0],marker="o",lw=0,color=INK,label="输入机位",markersize=4),
           Patch(facecolor="white",edgecolor="#a04444",hatch="////",label="预测房间重叠")]
    if diff:
        items += [Patch(color=MISS,label="整层遗漏"),Patch(color=EXCESS,label="整层多估")]
    fig.legend(handles=items,loc="lower left",bbox_to_anchor=(.026,.022),frameon=False,ncol=len(items),
               fontsize=10,labelcolor=MUTED,handlelength=1.75,columnspacing=1.7)


def save(fig,pdf,p):
    fig.savefig(p,dpi=162,facecolor="white")
    pdf.savefig(fig)
    plt.close(fig)


def build(folder,meta,protocol,pdf,writer):
    case=json.loads((folder/(protocol+".json")).read_text())
    geo={name:{k:shape(g) for k,g in regions.items()} for name,regions in case["geometry"].items()}
    gt=geo["gt"]
    cam={k:[meta["images"][i]["xy"] for i in ids] for k,ids in case["selected"].items()}
    count=sum(map(len,cam.values()))
    paired=protocol=="pairs"
    title=("原机位复现" if paired else "全部机位恢复")+f"  ·  {count} 张全景"
    house=meta["house"]
    scores=case["scores"]
    ids=["gt","independent","joint","B3","T1","T2","T3","T4"] if paired else [
         "gt","B3","B3_review","T1","T2","T3","T4","D"]
    box=unary_union([p for d in geo.values() for p in d.values()]).bounds
    fig=plt.figure(figsize=(15,13.5))
    text(fig,.035,.959,f"住宅 {house}   /   一层      {title}",22,weight="bold")
    text(fig,.036,.914,"同色同号表示同一房间。各图共用米制坐标，分数依次为整层并集 IoU 和已恢复房间的平均 IoU。",12,MUTED)
    for i,name in enumerate(ids):
        r,c=divmod(i,4)
        left=.035+c*.239
        top=.865-r*.401
        text(fig,left+.109,top,LABELS[name],13,weight="bold",ha="center")
        if name=="gt":
            note=f"{len(gt)} 间房   /   {count} 个机位"
        else:
            s=scores[name]
            note=f"整层 {s['floor_iou']:.2%}    逐房 {s['mean_present']:.2%}"
        text(fig,left+.109,top-.029,note,10.5,BLUE,ha="center")
        ax=fig.add_axes((left,top-.371,.218,.323))
        floor(ax,geo[name],gt,cam,box,"truth" if name=="gt" else "overlay",True)
    legend(fig,False)
    text(fig,.965,.043,"已知房间归属与位姿   /   训练种子 123",10,MUTED,ha="right")
    save(fig,pdf,folder/(protocol+"_overview.png"))
    for name,s in scores.items():
        pred=geo[name]
        writer.writerow([protocol,name,LABELS[name],count,s["rooms"],s["floor_iou"],s["mean_present"],
                         s["missed_m2"],s["extra_m2"],s["excess_overlap_m2"],*[s["room_iou"][k] for k in sorted(gt)]])
        fig=plt.figure(figsize=(15.8,9.5))
        text(fig,.035,.94,LABELS[name],22,weight="bold")
        text(fig,.963,.94,f"住宅 {house}   /   一层     ·     {title}",13,MUTED,ha="right")
        text(fig,.036,.867,f"整层 IoU  {s['floor_iou']:.2%}      逐房平均  {s['mean_present']:.2%}      恢复  {s['rooms']} / {len(gt)} 间",15,BLUE,"bold")
        text(fig,.963,.867,f"遗漏 {s['missed_m2']:.2f} m²      多估 {s['extra_m2']:.2f} m²      重复占地 {s['excess_overlap_m2']:.2f} m²",11,MUTED,ha="right")
        for i,(title2,style) in enumerate([("标注与机位","truth"),("房间预测","pred"),("边界与覆盖误差","diff")]):
            x=.034+i*.315
            text(fig,x+.15,.79,title2,13,weight="bold",ha="center")
            ax=fig.add_axes([x,.207,.30,.55])
            floor(ax,gt if i==0 else pred,gt,cam,box,style)
        for j,k in enumerate(sorted(gt)):
            x=.052+j*.111
            val=s["room_iou"][k]
            text(fig,x,.153,k+" 号房",10,MUTED,ha="center")
            text(fig,x,.114,"缺失" if val is None else f"{val:.2%}",12,
                 "#ac4a2d" if val is None or val<.5 else INK,"bold","center")
        legend(fig,True)
        tag="历史存档  ·  已知位姿" if name in ("independent","joint") else "已知位姿与房间归属  ·  种子 123"
        text(fig,.964,.042,tag,10,MUTED,ha="right")
        save(fig,pdf,folder/(protocol+"_"+name+".png"))


def gallery(folder,meta):
    data={p:json.loads((folder/(p+".json")).read_text()) for p in ("pairs","all")}
    data.update(labels=LABELS,colors=COLORS,house=meta["house"],
                points={k:v["xy"] for k,v in meta["images"].items()})
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>整层平面对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7fa;color:#142f45;font:15px/1.6 system-ui,sans-serif}
main{max-width:1280px;margin:auto;padding:20px}h1{margin:0;font-size:25px}
p{color:#516d80;margin:8px 0 16px}.bar,section{display:flex;gap:12px;flex-wrap:wrap;align-items:center}
button,select{background:white;color:#25455d;font:inherit;border:1px solid #c4d4dc;padding:6px 10px;border-radius:6px;cursor:pointer}
button.on{background:#146962;border-color:#146962;color:white}
article{padding:15px 18px;background:white;border:1px solid #d9e3e9;border-radius:10px;flex:1;min-width:min(340px,100%)}
section{margin:16px 0}article select{width:100%;font-weight:600}svg{display:block;height:52vh;min-height:310px;width:100%}
output{display:block;color:#136964;margin:8px 0;font-weight:600}small{color:#536f83}label{cursor:pointer}
</style><main>
<h1 id="title"></h1>
<p>两侧可分别选择方案。点击房间编号查看局部，虚线为标注，实线为预测，圆点为输入机位。两图共用坐标和缩放比例。</p>
<div class="bar"><select id="set"></select><label><input type="checkbox" id="ref" checked>标注边界</label>
<label><input type="checkbox" id="cams" checked>输入机位</label></div>
<div class="bar" id="rooms" style="margin-top:12px;gap:6px"></div>
<section><article><select id="a"></select><output id="oa"></output><svg id="sa"></svg><small id="xa"></small></article>
<article><select id="b"></select><output id="ob"></output><svg id="sb"></svg><small id="xb"></small></article></section>
<p id="note"></p><small>已知房间归属和米制位姿。各房间独立估计后放入同一坐标系，原版九房联合除外。原版取历史结果，新增模型固定种子 123。整层分数按房间并集计算，逐房按房间编号配对。矩形复核和解耦版属于探索性方案。</small>
</main><script>
const d=PAYLOAD, get=id=>document.getElementById(id), ids=Object.keys(d.all.geometry.gt).sort();
let focusRoom='*';
const percent=x=>x==null?'缺失':(x*100).toFixed(2)+'%';
const count=x=>Object.values(x.selected).flat().length;
const xy=(r)=>r.coordinates[0].map(([x,y])=>[x,-y]);
get('title').textContent='住宅 '+d.house+'    /    一层房间对照';
get('set').innerHTML='<option value="all">全部机位 · '+count(d.all)+' 张</option><option value="pairs">原机位 · '+count(d.pairs)+' 张</option>';
for(const id of ['*',...ids]){
 const b=document.createElement('button');b.textContent=id==='*'?'整层':id+' 号';b.dataset.id=id;
 b.onclick=()=>{focusRoom=id;draw()};get('rooms').appendChild(b)
}
function select(){
 const pair=get('set').value==='pairs',cur=pair?d.pairs:d.all;
 for(const side of ['a','b']){
 const s=get(side);s.innerHTML=Object.keys(cur.geometry).map(m=>'<option value="'+m+'">'+d.labels[m]+'</option>').join('');
 s.value=pair?(side==='a'?'joint':'T4'):(side==='a'?'T2':'T4');s.onchange=draw}
 get('note').textContent=pair?'沿用上次每间两张图的机位，未增加其他机位。':'使用全部有效全景。超过四个机位时，每个机位结合最近三个邻居预测一次，再把全部深度共同拟合。两组的机位数量不同。';draw()
}
function draw(){
 const cur=d[get('set').value],g=cur.geometry, use=focusRoom==='*'?ids:[focusRoom];
 for(const b of get('rooms').children)b.classList.toggle('on',b.dataset.id===focusRoom);
 const pts=['gt',get('a').value,get('b').value].flatMap(k=>use.flatMap(i=>g[k][i]?xy(g[k][i]):[]));
 const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]),x=Math.min(...xs),y=Math.min(...ys),w=Math.max(...xs)-x,h=Math.max(...ys)-y;
 const pad=Math.max(w,h)*.06,sz=pad*.48;
 for(const side of ['a','b']){
 const m=get(side).value,r=cur.scores[m],svg=get('s'+side);
 get('o'+side).textContent=!r?'标注轮廓':focusRoom==='*'?'整层 '+percent(r.floor_iou)+'　逐房 '+percent(r.mean_present)+'　'+r.rooms+'/'+r.total+' 间':focusRoom+' 号房 IoU　'+percent(r.room_iou[focusRoom]);
 svg.setAttribute('viewBox',[x-pad,y-pad,w+2*pad,h+2*pad].join(' '));let html='';
 function poly(a,fill,stroke,dash,opacity){
 return '<polygon points="'+xy(a).join(' ')+'" vector-effect="non-scaling-stroke" fill="'+fill+'" fill-opacity="'+opacity+'" stroke="'+stroke+'" stroke-width="1.6" stroke-dasharray="'+dash+'"/>'}
 if(focusRoom!=='*'&&get('ref').checked)for(const k of ids)if(k!==focusRoom)html+=poly(g.gt[k],'#f6f8fa','#ccd7e0','4 3',1);
 for(const k of use)if(g[m][k])html+=poly(g[m][k],d.colors[Number(k)-1],'#185468','none',.78);
 if(get('ref').checked && m!=='gt')for(const k of use)html+=poly(g.gt[k],'none','#192a3a','5 4',0);
 if(get('cams').checked)for(const k of use)for(const i of cur.selected[k]){
 const [a,b]=d.points[i];html+='<circle cx="'+a+'" cy="'+(-b)+'" r="'+sz*.17+'" fill="#153044" stroke="white" stroke-width="'+sz*.035+'"><title>'+k+' 号 · '+i+'</title></circle>'}
 svg.innerHTML=html;
 get('x'+side).textContent=focusRoom!=='*'?'机位 '+cur.selected[focusRoom].map(i=>i.slice(5)).join('、'):!r?'按完整房间标注绘制':'遗漏 '+r.missed_m2.toFixed(2)+' m²　多估 '+r.extra_m2.toFixed(2)+' m²　重复占地 '+r.excess_overlap_m2.toFixed(2)+' m²';
 }}
get('set').onchange=select;get('cams').onchange=draw;get('ref').onchange=draw;select();
</script></html>"""
    (folder/"index.html").write_text(page.replace("PAYLOAD",json.dumps(data,ensure_ascii=False,allow_nan=False)))


def bundle(folder,meta):
    gallery(folder,meta)
    with ZipFile(folder.with_suffix(".zip"),"w",ZIP_DEFLATED) as z:
        for path in sorted(folder.iterdir()):
            if path.suffix in {".png",".csv",".json",".pdf",".html"}:
                z.write(path,path.name)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("house",choices=("0528","0880"))
    house=parser.parse_args().house
    folder=Path(__file__).resolve().parents[1]/"deliverables"/("layout_case_"+house)
    meta=json.loads((folder/"provenance.json").read_text())
    with PdfPages(folder/"plans.pdf") as pdf,(folder/"metrics.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["protocol","method","方法","全景数","恢复房间","整层IoU","逐房IoU均值","遗漏m2","多估m2","重复占地m2",
                         *[f"{k:02d}号IoU" for k in range(1,10)]])
        for protocol in ("pairs","all"):
            build(folder,meta,protocol,pdf,writer)
    bundle(folder,meta)
