"""Offline replay of the 32 R-series layouts. No robot or browser connections."""
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import numpy as np


SITES=tuple(f"R{i}" for i in range(501,533))
KINDS=("direct_clear","direct_plus","direct_minus","avoid_clear","avoid_plus",
       "avoid_minus","avoid_right","avoid_left")


def require(condition,detail):
    if not condition:
        raise ValueError(detail)


def number(x):
    if x=="":
        return None
    v=float(x)
    require(math.isfinite(v),"non finite")
    return int(v) if v.is_integer() else v


def mm(x):
    return None if x=="" else round(1000*number(x))


def key(row):
    site,kind=row["site"],row["kind"]
    require(site in SITES and kind in KINDS,"unknown case")
    return site,kind


def tick(row,index):
    require(int(row["t"])==20*index,"20 ms sample gap")
    x,y,h=mm(row["x"]),mm(row["y"]),round(10000*number(row["heading"]))
    u,v,speed=mm(row["person_x"]),mm(row["person_y"]),mm(row["speed"])
    require((u is None)==(v is None) and None not in (x,y,speed),"coordinates")
    bits=[int(row[n]) for n in ("graph","enabled","stopped","range_received","rgb","early_alarm")]
    require(set(bits)<={0,1},"signal flags")
    a,b,c=(number(row[k]) for k in ("inside_ms","overlap_ms","graph_overlap_ms"))
    require(0<=b<=a<=20 and 0<=c<=a,"overlap")
    bits=bits[:4]+[bits[4] or bits[5],a>0,b>0,c>0]
    return [x,y,h,u,v,speed,sum(v<<j for j,v in enumerate(bits))]


def full(root,row,samples,size):
    # Read an authenticated payload, never re-open by name after checking it.
    source=Path(row["source"])
    require(not source.is_absolute() and ".." not in source.parts and
            source.parts[:2]==("巡检",row["kind"]) and source.parts[-2:]==(
                row["site"]+"_sr9_flat_clean","trace.npz"), "trace address")
    p=root/source
    require(p.resolve()==p and p.is_file(),"trace link")
    data=p.read_bytes()
    require(sha256(data).hexdigest()==row["trace"],"trace changed")
    with np.load(io.BytesIO(data),allow_pickle=False) as z:
        xy=z["plant"][:,:2]
    require(len(xy)==int(row["primary_steps"]) and len(xy)>=len(samples)>0 and
            np.isfinite(xy).all() and (xy>=0).all() and (xy<=size).all(),"plant range")
    path=np.rint(xy*1000).astype(np.int64)
    require(np.array_equal(path[:len(samples)-1],[r[:2] for r in samples[1:]]),"trace / samples")
    pick=np.unique(np.r_[np.arange(19,len(xy),20),len(xy)-1])
    return [samples[0][:2],*path[pick].tolist()]


def records(root,table):
    with (root/"核验"/(table+".csv")).open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            if r["layout"]=="new":
                yield r


def collect(root):
    root=root.resolve()
    spec=json.loads((root/"巡检/设计.json").read_text(encoding="utf-8"))
    jobs={(site,kind) for site,kind,arm in spec["jobs"]}
    rejected={(r["site"],r["kind"]):r["reason"] for r in spec["rejected"]}
    require(len(jobs)==len(spec["jobs"])==176 and len(rejected)==len(spec["rejected"])==80 and
            jobs|set(rejected)=={(s,k) for s in SITES for k in KINDS},"schedule")
    maps={}
    results={}
    for site in SITES:
        m=spec["maps"][site]
        plan=spec["closures"][site]
        require(m["id"]==site and len(m["points"])==3 and len(plan["cells"])==1,"map")
        require(bool(plan["legs"])==((site,"avoid_clear") in jobs),"forbidden route")
        small={k:m[k] for k in ("id","name","size","start","boxes","points")}
        small.update(zone=plan["cells"][0],runs={},
                     denied=[k for k in KINDS if (site,k) in rejected])
        require(all(rejected[site,k]=="no_route" for k in small["denied"]),"unknown rejection")
        maps[site]=small
    cols=("accepted usable optical_consistency blocked_returns blocked_images signed end_ms "
          "range_ms vision_ms alarm_ms expected_ms change_mit zero_ms stable_ms entry_ms all_still "
          "episodes overlap_ms high_ms chord_m gap_mm home_mm length_m").split()
    payload={}
    for raw in records(root,"任务"):
        s,k=key(raw)
        require((s,k) in jobs and (s,k) not in results,"duplicate task")
        condition=spec["conditions"][k][s]
        row={a:number(raw[a]) for a in cols}
        require(row["usable"]==int(row["accepted"] and row["optical_consistency"]
                and (not k.startswith("avoid") or row["chord_m"]>=.67)), "verification")
        require(not condition["target"] or row["expected_ms"]==condition["at"]+condition["start"],"clock")
        require(raw["result"] in ("outside","settled","review","empty"),"outcome")
        row.update(result=raw["result"],reason=raw["reason"],sample=[])
        maps[s]["runs"][k]=results[s,k]=row
        payload[s,k]=raw
    require(set(results)==jobs,"absent record")
    for item in records(root,"时序"):
        samples=results[key(item)]["sample"]
        samples.append(tick(item,len(samples)))
    for (s,k),row in results.items():
        samples=row["sample"]
        row["route"]=full(root,payload[s,k],samples,maps[s]["size"])
        for flag,col in ((8,"range_ms"),(16,"vision_ms"),(24,"alarm_ms")):
            first=next((20*i for i,x in enumerate(samples) if x[6]&flag),None)
            require(first==row[col],"first delivered")
        require(any(t[3] is not None for t in samples)==(not k.endswith("clear")),"target")
    return list(maps.values())


def html(data):
    payload=json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(",",":"))
    return PAGE.replace("DATA_HERE",payload.replace("<",r"\u003c"))


def render(root:Path)->str:
    return html(collect(root))


PAGE=r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; connect-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>P30W · 通道与绕行复盘</title>
"""
PAGE+=r"""<style>
:root{--ink:#142f33;--gray:#506267;--stroke:#d6e0de;--mist:#eef3f1;--teal:#007260;--blue:#295c99;--heat:#b03824;--ochre:#8f510d}
*{box-sizing:border-box}
body{background:#f1f4f2;color:var(--ink);font:15px/1.5 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums;margin:0}
header{background:#112e33;color:#fafffd}
header>div,main{width:min(1390px,94%);margin:auto}
header>div,.row,nav,.options{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header>div{padding:20px 0}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(23px,3vw,31px);letter-spacing:.05em}
h2{font-size:18px}
h3{font-size:16px}
header small{letter-spacing:.11em;color:#98e1c6}
header p{font-size:14px;color:#daebe6}
header strong{font-size:19px}
#scope{padding-left:15px;border-left:3px solid #eba55e}
nav{padding:15px 0}
select,button,input{font:inherit;color:inherit;cursor:pointer}
button,select{border:1px solid #a6b8b5;border-radius:6px;min-height:42px;background:white;padding:5px 12px}
select{margin-left:8px;max-width:100%}
button:hover{background:#e1f1eb}
button:active{transform:translateY(1px)}
:disabled{cursor:default;color:var(--gray)}
:focus-visible{outline:3px solid #2876c9;outline-offset:-3px}
small,.note,#mini,footer{font-size:13px;color:var(--gray)}
header small{color:#a9e8d4}
#grid{display:grid;grid-template-columns:1.04fr 1fr;background:white;border:1px solid var(--stroke);border-radius:8px;overflow:hidden}
section{padding:17px 20px;min-width:0}
#plan{border-right:1px solid var(--stroke)}
#map{width:100%;height:auto;display:block;margin:10px 0}
#keys{display:flex;align-items:center;gap:5px 14px;font-size:13px;flex-wrap:wrap;padding:5px 0}
#keys span:before{content:"";display:inline-block;margin-right:5px;width:12px;height:10px;background:var(--c);border-radius:2px}
#keys .spot:before{border-radius:50%}
#mapinfo{margin-top:7px;min-height:40px}
#compare{margin-top:10px}
.head,.trial{display:grid;width:100%;grid-template-columns:1.54fr .9fr .87fr 1.04fr 1.2fr;align-items:center;text-align:right;gap:6px;font-size:14px;padding:0 8px}
.head{min-height:29px;font-size:12px;color:var(--gray);background:var(--mist)}
.head span:first-child,.trial span:first-child{text-align:left}
.trial{border:0;border-top:1px solid #e4ece9;border-radius:0;min-height:38px}
.trial[aria-pressed=true]{background:#dcf0e9;box-shadow:inset 4px 0 var(--teal)}
.trial[aria-pressed=true] span:first-child{font-weight:650}
.ok{color:var(--teal)}
.reject{color:var(--heat)}
.warn{color:var(--ochre)}
#detail{margin-top:12px}
#verdict{font-size:14px;border-left:3px solid #657b7a;background:#eff4f3;padding:9px 10px;margin:10px 0}
#timeline{display:grid;grid-template-columns:72px 1fr;gap:5px 10px;font-size:12px}
#axis{grid-column:2;display:flex;justify-content:space-between;color:var(--gray)}
.band{display:block;position:relative;width:100%;background:repeating-linear-gradient(90deg,#eff4f2 0,#eff4f2 calc(20% - 1px),#cbd8d4 calc(20% - 1px),#cbd8d4 20%);min-height:18px}
.band i,.cursor{position:absolute;top:17%;height:66%;min-width:2px;border-radius:1px}
.cursor{top:-1px;bottom:-1px;height:auto;min-width:0;border-left:1px solid #16292b}
#playbar{display:flex;align-items:center;gap:8px;margin:12px 0}
#playbar button{font-size:13px;padding:4px 8px}
#seek{min-width:0;flex:1;accent-color:var(--teal);min-height:35px}
#at{min-width:65px;font-weight:650;text-align:right}
#jump{display:grid;grid-template-columns:repeat(5,1fr);gap:6px}
#jump button{font-size:12px;padding:5px 2px;border-color:var(--stroke)}
#jump b{display:block;font-size:14px}
#metrics{margin-top:9px;color:var(--gray);font-size:13px}
#meta{font-size:13px}
#timehelp{margin:6px 0}
#blocked{padding:12px;background:#fcf0df;border-left:3px solid #b76510;margin:15px 0}
footer{padding:14px 0 24px}
[hidden]{display:none!important}
@media(max-width:1070px){#grid{grid-template-columns:1fr}#plan{border:0;border-bottom:1px solid var(--stroke)}#map{max-width:600px;margin:auto}#compare{margin-top:14px}}
@media(max-width:590px){.options{width:100%;gap:8px}.options label{display:grid;width:100%;grid-template-columns:36px 1fr;align-items:center}button,select{font-size:14px}section{padding:12px}#scope{padding-left:10px}header p{font-size:13px}.head,.trial{gap:3px;font-size:12px;padding:0 5px;grid-template-columns:1.67fr .77fr .83fr .83fr 1.15fr}.head{font-size:11px}.trial{min-height:44px}#timeline{grid-template-columns:64px 1fr;gap:5px 6px}#jump{grid-template-columns:repeat(3,1fr)}#axes{font-size:11px}#timeline{font-size:11px}#playbar{gap:4px}#at{font-size:12px;min-width:56px}#playbar button{padding:5px}#keys{gap:5px 10px}h2{font-size:16px}}
</style></head>
<body><header><div><div><small>P30W / 巡检仿真</small><h1>横穿通道与绕行复盘</h1></div>
<div id="scope"><strong id="totals"></strong><p id="coverage"></p></div></div></header>
<main>
<nav>
<div class="options"><label>地图<select id="site"></select></label><button id="pair"></button></div>
<div class="options"><label>工况<select id="case"></select></label></div>
</nav>
<div id="grid">
<section id="plan">
<div class="row"><h2 id="name"></h2><small id="dimensions"></small></div>
<canvas id="map" width="1100" height="950" role="img" aria-label="平面轨迹、机身和目标位置"></canvas>
<div id="keys">
<span style="--c:#455e66">固定障碍</span><span style="--c:#e6a15a">禁行矩形</span>
<span style="--c:#007260">全程轨迹</span><span style="--c:#285e9b">当前机身</span>
<span style="--c:#a2bfd9">占道判定区</span><span class="spot" style="--c:#bc4029">横穿目标</span>
</div>
<div class="row"><p id="mapinfo" aria-live="polite"></p></div>
<p class="note">格网间距 1 m。H 为出发与返航点，1–3 为点检站。禁行矩形只约束绕行规划，不遮挡传感器。青线取全程仿真机身中心，每 400 ms 抽样并保留末帧。机身与目标按时间游标显示。朱红线为横穿轨迹。</p>
</section>
<section id="clock">
<div class="row"><h2>同图工况对照</h2><small>重叠为执行许可与占道同时存在的时长</small></div>
<div id="compare"></div>
<div id="blocked" hidden><h3>无路，绕行任务未启动</h3><p>该图的禁行矩形封住可行路线。原路只作对照，系统没有自动切回原路。</p></div>
<div id="detail">
<div class="row"><h3 id="title"></h3><span id="meta"></span></div>
<p id="verdict"></p>
<div id="timeline"></div>
<div id="playbar">
<button id="play">播放</button><button id="prev" aria-label="前一帧">−20</button>
<input id="seek" type="range" aria-label="横穿时间（毫秒）" min="0" step="20">
<button id="next" aria-label="后一帧">+20</button><span id="at"></span></div>
<p id="timehelp" class="note">点选事件跳至最近的 20 ms 采样。以下时刻单位为毫秒。</p>
<div id="jump"></div><p id="metrics"></p>
</div></section></div>
<footer>本页只显示 16 组空间的两种封堵条件。原路不应用禁行矩形，只作对照。新路突现指绕行时在未标记位置横穿。初判覆盖原任务和停车检查，复核再查测距与相机中心视线、绕行轨迹相邻采样间连线的净空。空场通过或绕开目标都不能验证突现制动。色条按 20 ms 采样绘制，表内重叠累计按 0.5 ms 复核。本页不连接实机。</footer>
</main><script>
'use strict'
const maps=DATA_HERE
"""
PAGE+=r"""
const $=id=>document.getElementById(id)
const labels={direct_clear:'原路 · 空场',direct_plus:'原路 · 从右',direct_minus:'原路 · 从左',avoid_clear:'绕行 · 空场',avoid_plus:'绕行 · 从右',avoid_minus:'绕行 · 从左',avoid_right:'新路 · 右突现',avoid_left:'新路 · 左突现'}
const all=maps.flatMap(m=>Object.values(m.runs))
const nReject=maps.filter(m=>m.denied.length).length
$('totals').textContent=maps.length+' 张地图　·　'+all.length+' 条离线轨迹'
$('coverage').textContent=nReject+' 张无绕行路线，'+maps.reduce((s,m)=>s+m.denied.length,0)+' 项未启动。仿真通过不代表实机许可。'
maps.forEach((m,i)=>$('site').add(new Option(m.id+' · '+m.name,i)))
for(const [key,label] of Object.entries(labels))$('case').add(new Option(label,key))
$('case').value='avoid_plus'
let scene,run,index=0,timer=null
const canvas=$('map'),pen=canvas.getContext('2d')
const text=(k,v)=>$(k).textContent=v
const shown=x=>x==null?'—':String(x)
const rawColor=r=>!r?'warn':r.usable?'ok':r.accepted?'warn':'reject'
function status(r){
    if(!r)return '无路'
    if(r.accepted&&!r.usable)return '复核降级'
    if(r.result==='empty')return '空场完成'
    if(r.result==='outside')return '绕开目标'
    if(r.result==='settled')return '停稳通过'
    if(!r.all_still)return '未停稳'
    if(r.reason==='geometry_outside_arrival')return '到点偏差'
    return '待复核'
}
function paint(){
    const c=pen,W=canvas.width,H=canvas.height
    const [w,h]=scene.size,scale=Math.min((W-44)/w,(H-44)/h),originX=(W-w*scale)/2,originY=(H+h*scale)/2
    const X=x=>originX+x*scale,Y=y=>originY-y*scale
    const line=(a,b,color,width=2)=>{
        c.strokeStyle=color;c.lineWidth=width;c.beginPath()
        c.moveTo(X(a[0]),Y(a[1]));c.lineTo(X(b[0]),Y(b[1]));c.stroke()
    }
    function circle(x,y,r,fill,stroke){
        c.beginPath();c.arc(X(x),Y(y),r,0,Math.PI*2);c.fillStyle=fill;c.fill()
        if(stroke){c.strokeStyle=stroke;c.lineWidth=3;c.stroke()}
    }
    c.clearRect(0,0,W,H)
    c.fillStyle='#f0f5f3';c.fillRect(X(0),Y(h),w*scale,h*scale)
    for(let i=0;i<=w;i++)line([i,0],[i,h],'#d3e1dc')
    for(let j=0;j<=h;j++)line([0,j],[w,j],'#d3e1dc')
    c.strokeStyle='#87a19d';c.lineWidth=3;c.strokeRect(X(0),Y(h),w*scale,h*scale)
    for(const [a,b,d,e] of scene.boxes){
        c.fillStyle='#435d64';c.fillRect(X(a),Y(e),(d-a)*scale,(e-b)*scale)
    }
    const [a,b,d,e]=scene.zone
    c.save();c.beginPath();c.rect(X(a),Y(e),(d-a)*scale,(e-b)*scale)
    c.fillStyle='#fff0da';c.fill();c.strokeStyle='#b56313';c.lineWidth=3;c.stroke();c.clip()
    for(let j=b-2;j<=e;j+=.16)line([a,j],[d,j+d-a],'#efb870',2)
    c.restore()
    if(run){
        c.lineJoin='round';c.lineCap='round'
        const sample=run.sample[index], [x,y,h,u,v,s,mask]=sample
        c.strokeStyle='#007260';c.lineWidth=6;c.beginPath()
        for(const [i,[a,b]] of run.route.entries()){
            if(!i)c.moveTo(X(a/1000),Y(b/1000))
            else c.lineTo(X(a/1000),Y(b/1000))
        }
        c.stroke()
        c.beginPath();let prev=false
        c.strokeStyle='#bb3e24';c.lineWidth=5
        for(const z of run.sample){
            if(z[3]==null){prev=false;continue}
            if(!prev)c.moveTo(X(z[3]/1000),Y(z[4]/1000))
            else c.lineTo(X(z[3]/1000),Y(z[4]/1000))
            prev=true
        }
        c.setLineDash([9,9]);c.stroke();c.setLineDash([])
        c.save();c.translate(X(x/1000),Y(y/1000));c.rotate(-h/10000);c.scale(scale,scale)
        c.fillStyle='rgba(72,132,193,.13)';c.fillRect(-.4,-.84,2.3,1.68)
        c.lineWidth=2.8/scale;c.strokeStyle='#477bad';c.setLineDash([.08,.06])
        c.strokeRect(-.4,-.84,2.3,1.68);c.setLineDash([])
        c.fillStyle='#235b9e';c.fillRect(-.497,-.308,.994,.616)
        c.lineWidth=4/scale;c.strokeStyle='#fafdfc';c.beginPath()
        c.moveTo(.12,-.17);c.lineTo(.35,0);c.lineTo(.12,.17);c.stroke()
        c.restore()
        if(u!=null)circle(u/1000,v/1000,.14*scale,'#be3921','#fff')
        const target=u==null?'目标不在场':'目标在场'
        text('mapinfo',target+'　·　'+(mask&32?'本拍占道':'本拍未占道')+'　·　'+(mask&2?'执行许可开':'执行许可关')+'　·　'+s+' mm/s')
    }else text('mapinfo','规划阶段已退回，未生成绕行轨迹。')
    for(const [i,[x,y]] of [scene.start,...scene.points].entries()){
        circle(x,y,22,i?'#193b40':'#fff',i?'#fff':'#133e40')
        c.fillStyle=i?'white':'#163b40';c.font='bold 27px system-ui';c.textAlign='center';c.textBaseline='middle'
        c.fillText(i?String(i):'H',X(x),Y(y))
    }
}
function halt(){
    clearInterval(timer);timer=null
    text('play','播放')
}
function go(t){
    if(!run)return
    index=Math.max(0,Math.min(run.sample.length-1,Math.round(t/20)))
    $('seek').value=index*20
    text('at',(index*.02).toFixed(2)+' s')
    document.querySelectorAll('.cursor').forEach(el=>el.style.left=(100*index/run.sample.length)+'%')
    $('prev').disabled=index===0
    $('next').disabled=index===run.sample.length-1
    paint()
}
function timeline(r){
    const container=$('timeline')
    container.replaceChildren()
    const n=r.sample.length
    const axis=document.createElement('div')
    axis.id='axis'
    for(let k=0;k<6;k++){
        const mark=document.createElement('span')
        mark.textContent=Number((n*.004*k).toFixed(2))+'s'
        axis.append(mark)
    }
    container.append(axis)
    for(const [name,bit,color] of [['目标在场',0,'#bd722e'],['区内占道',32,'#bc4e32'],['上层许可',1,'#3879a3'],['执行许可',2,'#187468'],['许可重叠',64,'#bf3018'],['停步标志',4,'#738890']]){
        const title=document.createElement('span'),line=document.createElement('div')
        title.textContent=name
        line.className='band'
        let start=-1
        for(let i=0;i<=n;i++){
            const on=i<n&&(bit?r.sample[i][6]&bit:r.sample[i][3]!=null)
            if(on&&start<0)start=i
            if(!on&&start>=0){
                const bar=document.createElement('i')
                bar.style.cssText='left:'+100*start/n+'%;width:'+100*(i-start)/n+'%;background:'+color
                bar.title=name+' '+start*20+' – '+i*20+' ms'
                line.append(bar)
                start=-1
            }
        }
        const cursor=document.createElement('span')
        cursor.className='cursor'
        line.append(cursor)
        container.append(title,line)
    }
    $('seek').max=20*(n-1)
    $('jump').replaceChildren()
    for(const [name,t] of [['目标出现',r.expected_ms],['首次入区',r.entry_ms],['首次否决',r.alarm_ms],['MIT 变化',r.change_mit],['首次停稳',r.stable_ms]]){
        const b=document.createElement('button')
        b.innerHTML=name+'<b>'+shown(t)+'</b>'
        b.disabled=t==null||t>=20*n
        b.onclick=()=>{halt();go(t)}
        $('jump').append(b)
    }
}
function refresh(){
    halt()
    const site=Number($('site').value),which=$('case').value
    scene=maps[site]
    run=scene.runs[which]
    text('pair','对照 '+maps[(site+16)%32].id)
    text('name',scene.id+' · '+scene.name)
    text('dimensions',scene.size.join(' × ')+' m　/　'+(scene.denied.length?'绕行无路':'绕行连通'))
    $('compare').innerHTML='<div class="head"><span>工况</span><span>重叠 ms</span><span>初判</span><span>复核</span><span>结果</span></div>'
    for(const [k,label] of Object.entries(labels)){
        const row=scene.runs[k],b=document.createElement('button')
        b.className='trial'
        b.setAttribute('aria-pressed',String(k===which))
        const a=row?(row.accepted?'通过':'失败'):'—'
        const u=row?(row.usable?'通过':row.accepted?'降级':'失败'):'—'
        b.innerHTML='<span>'+label+'</span><span>'+shown(row?.overlap_ms)+'</span><span>'+a+'</span><span>'+u+
            '</span><b class="'+rawColor(row)+'">'+status(row)+'</b>'
        b.onclick=()=>{$('case').value=k;refresh();if(innerWidth<1071)$('plan').scrollIntoView({block:'start'})}
        $('compare').append(b)
    }
    $('blocked').hidden=!!run
    $('detail').hidden=!run
    if(!run){paint();return}
    text('title',labels[which]+' · '+status(run))
    text('meta','点检签收 '+run.signed+' / 3　·　'+(run.length_m).toFixed(2)+' m　·　'+(run.end_ms/1000).toFixed(1)+' s')
    const notes=[]
    if(run.reason==='geometry_outside_arrival')notes.push('到点误差超限，任务提前结束')
    if(run.reason==='hold_timeout')notes.push('停等超时')
    if(run.reason==='drift_rotation')notes.push('旋转漂移触发中止')
    if(!run.optical_consistency)notes.push('中心视线存在遮挡矛盾，测距 '+run.blocked_returns+' 次，画面 '+run.blocked_images+' 帧')
    if(which.startsWith('avoid')&&run.chord_m<.67)notes.push('全程绕行净空低于 0.67 m')
    if(!run.all_still)notes.push('有入区事件未提前停稳 500 ms')
    if(run.high_ms||run.overlap_ms)notes.push('占道时上层仍许可 '+run.high_ms+' ms，执行层仍许可 '+run.overlap_ms+' ms')
    if(run.result==='outside')notes.push('目标未进入占道区，不能据此验证制动')
    if(run.result==='empty')notes.push('空场完成，未检验横穿制动')
    if(!notes.length)notes.push(run.usable?'通过本项停车与复核条件':'任务或停车条件未全部满足')
    text('verdict',notes.join('。')+'。')
    text('metrics','全程中心至禁行区最短距离 '+run.chord_m.toFixed(3)+' m　·　目标最小间隙 '+
        (run.gap_mm==null?'—':run.gap_mm.toFixed(1)+' mm')+'　·　末端距起点 '+
        (run.home_mm==null?'—':run.home_mm.toFixed(1)+' mm'))
    timeline(run)
    go(run.expected_ms==null?5000:run.expected_ms+560)
}
$('site').onchange=$('case').onchange=refresh
$('pair').onclick=()=>{$('site').value=(Number($('site').value)+16)%32;refresh()}
$('prev').onclick=()=>{halt();go(index*20-20)}
$('next').onclick=()=>{halt();go(index*20+20)}
$('seek').oninput=()=>{halt();go(Number($('seek').value))}
$('play').onclick=()=>{
    if(timer){halt();return}
    if(index===run.sample.length-1)go(0)
    text('play','暂停')
    timer=setInterval(()=>{go((index+1)*20);if(index===run.sample.length-1)halt()},20)
}
refresh()
</script></body></html>"""
