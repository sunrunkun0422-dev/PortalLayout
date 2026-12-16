"""Plan views, with the same room colours and local XY definition as the 0528 casebook."""

from portallayout.evaluation.polylayout_floor import ROOT, OUT, read
from tools.plot_continuation_floor import (
    COLORS, INK, MUTED, BLUE, MISS, EXCESS, paint, text, parts, overlap, outline, plt, Line2D, Patch, PdfPages)
from shapely.geometry import shape
from shapely.ops import unary_union, polylabel

DEST = ROOT / "deliverables/polylayout_0528_all55"
ACCENT = "#09695E"
RED = "#99403F"
FAINT = "#DBE5E6"
FRAME = "#EDF2F3"


def marker(ax,xy,active=True,scale=1):
    ax.scatter(*xy,s=(21 if active else 13)*scale,facecolor=INK if active else "white",
               edgecolor="white" if active else "#64778A",linewidth=.82,zorder=6)


def frame(ax, extent, scale=True):
    x,y,u,v = extent
    ax.set(xlim=(x-.35,u+.35),ylim=(y-.85,v+.45),aspect="equal")
    ax.axis("off")
    if scale:
        ax.plot([x,x+2],[y-.49,y-.49],color=INK,lw=1.6,solid_capstyle="butt")
        ax.text(x+2.22,y-.49,"2 m",size=8,va="center",color=MUTED)


def show_rooms(ax, rooms, gt=None, names=True, hatch=True):
    for r,p in sorted(rooms.items(),key=lambda x:-x[1].area):
        paint(ax,p,COLORS[int(r[-2:])-1])
    if hatch:
        paint(ax,overlap(rooms),"none",RED,.22,hatch="////")
    outline(ax,rooms,lw=1.25)
    if gt:
        outline(ax,gt,(0,(3.2,2.4)),"#637584",.85)
    if names:
        for r,p in rooms.items():
            free = p.difference(unary_union([g for n,g in rooms.items() if n!=r]))
            region = max(parts(free),key=lambda g:g.area,default=p)
            label = polylabel(region if region.area>.12*p.area else p,tolerance=.025)
            ax.text(label.x,label.y,r[-2:],ha="center",va="center",color=INK,weight="bold",size=9,
                    bbox=dict(boxstyle="round,pad=.13",fc="white",ec="none",alpha=.93),zorder=8)


def difference(ax,rooms,reference):
    a,b = (unary_union(list(x.values())) for x in (reference,rooms))
    paint(ax,a.intersection(b),"#D8EDE6")
    paint(ax,a.difference(b),MISS)
    paint(ax,b.difference(a),EXCESS)
    outline(ax,reference,(0,(3,2)),INK,.85)
    outline(ax,rooms,color=ACCENT,lw=1.1)


def base(width, title, subtitle, tag):
    fig = plt.figure(figsize=(width,9.6),facecolor="white")
    text(fig,.035,.951,title,22,INK,"bold")
    text(fig,.965,.953,tag,11,ACCENT,"bold","right")
    text(fig,.036,.900,subtitle,11.8,MUTED)
    fig.add_artist(Line2D([.035,.965],[.867,.867],color=FAINT,lw=1.15))
    return fig


def footer(fig, items):
    fig.add_artist(Line2D([.035,.965],[.082,.082],color=FAINT,lw=1.1))
    fig.legend(handles=items,loc="center",bbox_to_anchor=(.50,.045),frameon=False,
               ncol=len(items),fontsize=10.3,labelcolor=MUTED,handlelength=1.55,columnspacing=1.85)


def keys():
    return [Line2D([0],[0],marker="o",color=INK,lw=0,markersize=5,label="选中机位"),
            Line2D([0],[0],marker="o",mfc="white",mec="#64778A",lw=0,markersize=5,label="其余机位"),
            Patch(facecolor="white",edgecolor=RED,hatch="////",label="预测房间重叠"),
            Line2D([0],[0],ls="--",color=INK,lw=1,label="标注边界"),
            Patch(color=MISS,label="整层漏估"),Patch(color=EXCESS,label="整层多估")]


def style_panel(fig, i, count, title, sub, extent):
    width = .945/count
    x = .0275 + (i+.5)*width
    text(fig,x,.827,title,14,INK,"bold","center")
    text(fig,x,.79,sub,10.6,ACCENT,"normal","center")
    ax = fig.add_axes([x-.474*width,.098,.948*width,.662])
    frame(ax,extent)
    return ax


def write(fig, name, pdf):
    fig.savefig(DEST / (name + ".png"),dpi=185,facecolor="white")
    pdf.savefig(fig)
    plt.close(fig)


def data():
    results = read(DEST/"results.json")["cases"]
    cases = {}
    for name in ("gt","wing_raw",*results):
        cases[name] = {f["id"]:shape(f["geometry"]) for f in read(DEST/"geometry"/(name+".geojson"))["features"]}
    inv = read(OUT / "inventory.json")
    cams = {int(i):v["center"] for i,v in inv["poses_zind_m"].items()}
    return results,cases,cams


def floors(results, cases, cams, pdf):
    gt = cases["gt"]
    bbox = unary_union([p for rooms in cases.values() for p in rooms.values()]).bounds
    fig = base(15.7,"PolyLayout 整层布局估计",
               "标注图上实心点为本次每房随机抽取的两张全景。已知位姿和房间归属。两组全量结果均为本地诊断。",
               "ZInD    /    0528    /    一层")
    ax = style_panel(fig,0,4,"标注平面","55 个机位   ·   9 间房",bbox)
    show_rooms(ax,gt,names=False,hatch=False)
    chosen = set(sum(results["draw_joint"]["selection"].values(),[]))
    for i,xy in cams.items():
        marker(ax,xy,i in chosen,1.2)
    for j,(mode,name) in enumerate([("draw_joint","抽 18 张 · 原版联合"),("all_single","全 55 张 · 逐房适配"),
                                     ("ragged_all","全 55 张 · 联合适配")],1):
        row = results[mode]
        sub = f"整层 {row['floor_iou']:.2%}    /    逐房 {row['mean_room_iou']:.2%}"
        ax = style_panel(fig,j,4,name,sub,bbox)
        show_rooms(ax,cases[mode])
    footer(fig,keys()[:3]+[Patch(facecolor="white",edgecolor="none",label="整层按面积并集计算 IoU，逐房按 9 间等权平均")])
    write(fig,"overview",pdf)
    for mode in ("draw_joint","all_single","ragged_all","prior_joint","prior_single","draw_single"):
        row = results[mode]
        n = row["panos"]
        subtitle = "已知机位和房间归属，按统一米制坐标绘制。"
        if mode=="ragged_all":
            subtitle += "共同优化朝向。变长适配与原版复算存在差异，此图仅供诊断。"
        elif mode=="all_single":
            subtitle += "各房使用全部机位独立估计，01 房采用分块计算。此图为本地诊断。"
        elif mode.startswith("draw"):
            subtitle += "按房随机抽取，每房 2 张，抽样种子为 1。"
        else:
            subtitle += "复核此前固定的每房 2 张全景。"
        fig = base(12.65,"PolyLayout   /   "+row["label"],subtitle,"ZInD    /    0528    /    一层")
        chosen = set(sum(row["selection"].values(),[]))
        ax = style_panel(fig,0,3,"标注与机位",f"{n} 张全景   ·   {4*n} 张透视图",bbox)
        show_rooms(ax,gt,names=False,hatch=False)
        for i,xy in cams.items():
            marker(ax,xy,i in chosen,1.16)
        ax = style_panel(fig,1,3,"布局估计",f"整层 IoU {row['floor_iou']:.2%}    /    逐房 {row['mean_room_iou']:.2%}",bbox)
        show_rooms(ax,cases[mode])
        ax = style_panel(fig,2,3,"平面误差",f"漏估 {row['missed_m2']:.2f} m²    /    多估 {row['extra_m2']:.2f} m²",bbox)
        difference(ax,cases[mode],gt)
        meta = keys()
        if n==55:
            meta.pop(1)
        meta.insert(-2,Line2D([0],[0],color=ACCENT,lw=1.4,label="预测边界"))
        footer(fig,meta)
        write(fig,mode,pdf)


def garage(results,cases,cams,pdf):
    r = "complete_room_07"
    modes = ["prior_joint","draw_joint","all_single","ragged_all"]
    wing = cases["wing_raw"]["partial_room_09"]
    gt = cases["gt"][r]
    bbox = unary_union([gt]+[cases[m][r] for m in modes]).bounds
    fig = plt.figure(figsize=(12.8,10.7))
    text(fig,.038,.954,"07 号车库的左翼恢复情况",21,INK,"bold")
    text(fig,.962,.954,"ZInD    /    0528    /    一层",11,ACCENT,"bold","right")
    text(fig,.039,.91,"虚线内为车库标注，点状底纹标出左翼。左翼覆盖率按预测覆盖的左翼面积计算，车库 IoU 同时计入多估面积。",11.5,MUTED)
    for j,mode in enumerate(modes):
        row = results[mode]
        col, line = j%2, j//2
        y,x = .86-.399*line,.258+.484*col
        text(fig,x,y,row["label"],13.5,INK,"bold","center")
        text(fig,x,y-.033,f"车库 IoU {row['rooms'][r]['iou']:.2%}     /     左翼覆盖 {row['wing_recall']:.2%}",10.6,ACCENT,"normal","center")
        ax = fig.add_axes([x-.23,y-.38,.46,.326])
        frame(ax,bbox)
        difference(ax,{r:cases[mode][r]},{r:gt})
        paint(ax,wing,"none","#607680",.28,hatch="..")
        sel = row["selection"][r]
        for k in results["all_single"]["selection"][r]:
            marker(ax,cams[k],k in sel,1.45)
            if len(sel)==2 and k in sel:
                ax.annotate(str(k),xy=cams[k],xytext=(3,4),textcoords="offset points",ha="left",va="bottom",
                            color=INK,size=9,weight="bold",bbox=dict(fc="white",ec="none",pad=1.3),zorder=9)
    items=keys()
    footer(fig,items[:2]+[Line2D([0],[0],color=ACCENT,lw=1.4,label="预测边界"),items[3],
                           Patch(color=MISS,label="车库漏估"),Patch(color=EXCESS,label="车库多估")])
    write(fig,"garage",pdf)


def render():
    plt.rcParams["pdf.fonttype"] = 3
    results,cases,cams = data()
    with PdfPages(DEST / "plans.pdf") as pdf:
        floors(results,cases,cams,pdf)
        garage(results,cases,cams,pdf)
    for name in ("draw_joint","all_single","ragged_all"):
        fig = plt.figure(figsize=(6.5,10.4))
        row = results[name]
        text(fig,.5,.955,"PolyLayout   /   "+row["label"],15,INK,"bold","center")
        text(fig,.5,.913,f"0528 一层　·　{row['tier']}　·　整层 IoU {row['floor_iou']:.2%}",11,ACCENT,"normal","center")
        ax = fig.add_axes([.04,.067,.92,.82])
        frame(ax,unary_union(list(cases[name].values())).bounds)
        show_rooms(ax,cases[name])
        text(fig,.5,.042,"已知位姿和房间归属   /   斜线为重叠区域",10,MUTED,"normal","center")
        fig.savefig(DEST/(name+"_plan.png"),dpi=210)
        plt.close(fig)


def interactive():
    """Standalone side-by-side room inspection using only exported metric polygons."""
    import json
    results,cases,cams = data()
    payload = {"m": results, "c": cams, "palette": COLORS, "p": {}, "labels": {}}
    for method,rooms in cases.items():
        if method == "wing_raw":
            continue
        payload["p"][method] = {r:list(p.exterior.coords) for r,p in rooms.items()}
        locs = {}
        for r,p in rooms.items():
            free = p.difference(unary_union([g for n,g in rooms.items() if n!=r]))
            area = max(parts(free),key=lambda x:x.area,default=p)
            pt = polylabel(area if area.area>.12*p.area else p,tolerance=.025)
            locs[r] = [pt.x,pt.y]
        payload["labels"][method]=locs
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>0528 一层 · PolyLayout 机位对比</title>
<style>
*{box-sizing:border-box}body{background:#f4f6f5;color:#142f45;font:15px/1.5 system-ui,"Noto Sans CJK SC",sans-serif;margin:0}
main{width:min(1100px,96%);margin:20px auto}h1{font-size:26px;margin:0}p{margin:6px 0;color:#526e84}
nav,.cards,header{display:flex;gap:12px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}
nav{margin:16px 0}select,button{font:inherit;background:white;border:1px solid #b6cbcd;border-radius:5px;padding:5px 9px;color:inherit;cursor:pointer}
button[aria-pressed=true]{background:#12645d;color:white}button:hover{border-color:#12645d}label{cursor:pointer}input{accent-color:#12645d}
.cards{align-items:stretch}.cards article{flex:1;min-width:310px;background:white;border:1px solid #dee6e6;border-radius:10px;text-align:center;padding:15px}
b{color:#12645d}svg{display:block;height:clamp(380px,56vh,720px);width:100%;margin:10px auto}
section{font-variant-numeric:tabular-nums;color:#24435a;margin:6px 0}.detail{font-size:14px;color:#526e84}.tag{font-size:14px;color:#12645d;font-weight:600}
@media (max-width:680px){nav{gap:6px}select{width:100%}.cards article{min-width:0;flex-basis:100%}}
</style>
<main><header><h1>PolyLayout 整层布局估计</h1><span class="tag">ZInD　/　0528　/　一层</span></header>
<p>两栏可以独立切换。选择房号，查看同一房间的预测边界和实际输入的机位。所有平面共用米制坐标。</p>
<nav id="controls"></nav>
<div class="cards"><article id="A"></article><article id="B"></article></div>
<p>深色实线为预测，虚线为标注。半透明色块叠加处为房间重叠。整层 IoU 按九房并集计算，逐房平均值采用等权平均。</p>
<p>已知米制位姿和完整房间归属。随机抽样以 55 张为候选，每房抽 2 张。55 图逐房的 01 房用了分块计算，55 图联合采用变长适配。两组全量结果均为本地诊断。</p>
</main>
<script>
const D=__DATA__, rooms=Object.keys(D.p.gt).sort(), by=id=>document.getElementById(id), num=x=>x.toFixed(2), pct=x=>num(x*100)+'%'
let focusRoom='all'
by("controls").innerHTML=['all',...rooms].map(r=>'<button data-r="'+r+'">'+(r==='all'?'整层':r.slice(-2))+'</button>').join('')+
 '<label><input type="checkbox" id="truth" checked> 标注</label><label><input type="checkbox" id="camera" checked> 机位</label>'
const toXY=([x,y])=>[x*40+54,682-y*40]
function draw(id){
 const m=by('s'+id).value, data=D.m[m], visible=focusRoom==='all'?rooms:[focusRoom]
 const g=D.p[m], svg=by('v'+id)
 const pts=a=>a.map(x=>toXY(x).join(',')).join(' ')
 const list=[...visible].sort((a,b)=>data.rooms[b].predicted_m2-data.rooms[a].predicted_m2)
 let out=''
 for(const r of list)out+='<polygon fill="'+D.palette[Number(r.slice(-2))-1]+'" fill-opacity=".7" stroke="#18344a" stroke-width="2" points="'+pts(g[r])+'"/>'
 if(by('truth').checked)for(const r of visible)out+='<polygon fill="none" stroke="#253f51" stroke-width="1.6" stroke-dasharray="6 4" points="'+pts(D.p.gt[r])+'"/>'
 if(by('camera').checked)for(const r of visible)for(const i of data.selection[r]){
    let [x,y]=toXY(D.c[i])
    out+='<circle cx="'+x+'" cy="'+y+'" r="4" fill="#142f45" stroke="white" stroke-width="1.3"><title>全景 '+i+'</title></circle>'
    if(focusRoom!=='all')out+='<text x="'+(x+4)+'" y="'+(y-5)+'" font-size="13" stroke="white" stroke-width="3" paint-order="stroke">'+i+'</text>'
 }
 if(focusRoom==='all')for(const r of list){
    let [x,y]=toXY(D.labels[m][r])
    out+='<text text-anchor="middle" font-weight="bold" x="'+x+'" y="'+(y+5)+'" fill="#142f45" stroke="white" stroke-width="4" paint-order="stroke" font-size="16">'+r.slice(-2)+'</text>'
 }
 svg.innerHTML=out+'<path stroke="#18344a" stroke-width="2" d="M18 750H98"/><text x="106" y="754">2 m</text>'
 let all=focusRoom==='all', q=all?data:data.rooms[focusRoom]
 by('n'+id).innerHTML=all?'整层 IoU <b>'+pct(q.floor_iou)+'</b>　逐房均值 <b>'+pct(q.mean_room_iou)+'</b>':focusRoom.slice(-2)+' 号房 IoU <b>'+pct(q.iou)+'</b>　标注 / 预测 '+num(q.gt_m2)+' / '+num(q.predicted_m2)+' m²'
 by('d'+id).textContent='漏估 '+num(q.missed_m2)+' m²　多估 '+num(q.extra_m2)+' m²'+(all?'　重复占地 '+num(q.repeated_m2)+' m²':'')
 by('i'+id).textContent=all?'9 间房 · '+data.panos+' 张全景 · '+data.panos*4+' 张透视图':'机位 '+data.selection[focusRoom].join('、')
}
for(const id of ['A','B']){
 by(id).innerHTML='<select aria-label="实验组 '+id+'" id="s'+id+'">'+Object.entries(D.m).map(([m,q])=>'<option value="'+m+'">'+q.label+'</option>').join('')+'</select><section id="n'+id+'"></section><svg id="v'+id+'" viewBox="0 0 415 770"></svg><div id="d'+id+'"></div><div class="detail" id="i'+id+'"></div>'
 by('s'+id).value=id==='A'?'draw_joint':'all_single'
}
function refresh(){document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.r===focusRoom));draw('A');draw('B')}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{focusRoom=b.dataset.r;refresh()})
document.onchange=refresh
refresh()
</script></html>"""
    (DEST/"index.html").write_text(page.replace("__DATA__",json.dumps(payload,ensure_ascii=False,allow_nan=False)))
