"""Deterministic static browser review of blind-entry experiments. Standard library only."""
from pathlib import Path
import csv,hashlib,json,math,sys

ARMS=('sector','lookout')
KINDS=('reference','early','slit','late','after','wall','fringe','clear','texture','jitter','open')
METRICS=('horizon_ms initial_static_mm closest_static_mm first_mask_ms open_ms first_unknown_stamp_ms first_unknown_ns appearance_ms entry_ms '
         'deny_ms zero_ms stable_ms resume_ms last_resume_ms overlap_ms occupied_ms hidden_ms stopped_before '
         'stable_margin_ms holds restarts hold_ms missed unneeded gap_mm closest_ms intrusion_ms '
         'signed strict clean end_ms home_mm').split()

def check(ok,message):
    if not ok:raise ValueError(message)

def number(x):
    if x in (None,''):return None
    y=float(x)
    check(math.isfinite(y),'nonfinite')
    return int(y) if y.is_integer() else y

def pack(row,i):
    check(int(row['t'])==20*i,'20 ms clock')
    flags=[int(row[k])for k in ('occupied','permit','hold','hidden','masked')]
    value=2*number(row['overlap_ms'])
    check(set(flags)<={0,1} and 0<=value<=40*flags[1] and int(value)==value and
          not (flags[1] and flags[2]),'status')
    out=[]
    for key,scale in (('bx',100000),('by',100000),('heading',100000),('wx',100000),('wy',100000),
                      ('gap_mm',100),('speed',10000),('command',10000),('request',10000)):
        x=number(row[key])
        if x is None:check(key in ('wx','wy','gap_mm'),'required')
        out.append(None if x is None else round(x*scale))
    check(sum(x is None for x in out[3:6]) in (0,3),'partial disk')
    return out+[sum(bit<<j for j,bit in enumerate(flags)),int(value)]

def key(r):
    site,kind,arm=r['site'],r['kind'],r['arm']
    x=number(r.get('home_x',1.2))
    check(site in {'N41'+str(i)for i in range(1,9)} and kind in KINDS and arm in ARMS and x in (1,1.2),'key')
    batch='候位' if x==1 else '新时刻' if kind in KINDS[-2:] else '巡检'
    check(r.get('batch',batch)==batch,'batch')
    return site,kind,x,batch,arm

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def collect(src):
    root=src/'核验'
    info={}
    for r in read(root/'任务.csv'):
        k=key(r)
        check(k not in info,'duplicate trial')
        info[k]=dict(site=k[0],kind=k[1],x=k[2],batch=k[3],arm=k[4],reason=r['reason'],provider=r['provider'],
                     **{m:number(r.get(m)) for m in METRICS},z=[])
    check(info and all(k[:-1]+(a,) in info for k in info for a in ARMS),'unpaired')
    for r in read(root/'时序.csv'):
        k=key(r)
        check(k in info,'unknown')
        ticks=info[k]['z']
        ticks.append(pack(r,len(ticks)))
    for k,row in info.items():
        old=info[k[:-1]+('sector',)]
        check(all(row[f]==old[f] for f in ('first_mask_ms','open_ms','appearance_ms','provider')),'different stimulus')
        z=row['z']
        check(z and (row['horizon_ms'] is None or row['horizon_ms']==20*len(z)),'missing clock')
        check(sum(t[-1] for t in z)==2*row['overlap_ms'],'overlap')
        check(not row['clean'] or (row['strict'] and not row['overlap_ms'] and
                (row['gap_mm'] is None or row['gap_mm']>0)),'verdict')
        # Parameters regenerated from the two frozen synthetic fixtures, solely for drawing.
        salt='blind-novel-v1-' if row['kind'] in ('jitter','open') else 'blind-v1-'
        seed=hashlib.sha256((salt+row['site']).encode()).digest()
        row['width']=13+seed[1]%20 if salt.startswith('blind-novel') else 6 if row['kind']=='texture' else 14+seed[6]%19
        row['side']=(1 if int(row['site'][1:])%2 else -1)*(-1 if salt.startswith('blind-novel') else 1)
    return list(info.values())

def render(src:Path)->str:
    encoded=json.dumps(collect(src),separators=(',',':'),ensure_ascii=False,allow_nan=False)
    return HTML.replace('DATA_HERE',encoded.replace('<',r'\u003c'))

HTML=r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>P30W · 盲区入口对照</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#142d40;background:#eef3f5;font:14px/1.45 "Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}main{max-width:1240px;margin:auto;padding:20px}
h1,h2,h3,p{margin:0}h1{font-size:27px;letter-spacing:1px}h2{font-size:17px}h3{font-size:16px}
nav,.flex,header,.tools{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header{padding-bottom:14px}header small{font-weight:bold;letter-spacing:1.6px;color:#046d71}#summary{text-align:right;font-size:13px;color:#456276}#summary strong{color:#142d40;font-size:18px}
.card,nav,.tile{background:white;border:1px solid #dce6e9;border-radius:13px}nav,.card{padding:14px 16px;margin-bottom:12px}
button,select{font:inherit;cursor:pointer;border:1px solid #c3d2db;border-radius:8px;background:white;color:#17394e;padding:6px 10px;min-height:35px}
button:enabled:hover,select:hover{background:#e1f3f1;border-color:#45a8a4}button:disabled{opacity:.45;cursor:default}
nav label{font-size:13px;color:#617485}nav select{margin-left:7px;font-weight:600}.primary{background:#113e52;color:#fff;border-color:#113e52}.primary:enabled:hover{background:#116b72}
#facts{color:#586e7d;font-size:13px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-bottom:12px}
.tile{overflow:hidden;--ink:#2657ac;border-top:4px solid var(--ink)}.tile:last-child{--ink:#007565}
.inner{padding:11px 16px}.tag{font-weight:bold;font-size:12px;padding:4px 9px;background:#d9f0e8;color:#006a55;border-radius:5px}
.bad{color:#ad391e!important}.tag.bad{background:#fce7de}.tile h3{color:var(--ink)}.kpis{display:grid;grid-template-columns:1.12fr 1fr 1fr;gap:6px;margin-top:10px;font-size:12px;color:#5b7382}.kpis b{display:block;font-size:22px;color:#102e42}
svg{display:block;width:100%;overflow:hidden}.map{background:#f5f8fa}.live{font-size:13px;padding:8px 16px}.dot{font-weight:bold;color:var(--ink)}
.dim,small{font-size:12px;color:#627788}.time{font-size:20px;font-weight:bold;min-width:97px}
input[type=range]{margin:7px 0;width:100%;accent-color:#123e50;cursor:pointer}.tools{justify-content:flex-start;gap:6px}.tools button{font-size:13px}
#tracks{margin-top:12px}.lanes{display:grid;grid-template-columns:103px 1fr;align-items:center;gap:3px 10px;font-size:12px}
.band{height:15px;position:relative;border-radius:3px;background:repeating-linear-gradient(90deg,#eff3f6,#eff3f6 calc(10% - 1px),#d8e1e6 calc(10% - 1px),#d8e1e6 10%);overflow:hidden;cursor:pointer}
.band b,.band i{position:absolute;height:100%;top:0}.band i{width:2px;background:#0b283a;border-left:1px solid #fff;box-sizing:content-box}.axis{display:flex;justify-content:space-between;color:#718695}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:6px 8px;border-bottom:1px solid #e7edef;text-align:right}th:first-child,td:first-child{text-align:left}th{color:#4e6577}
td{width:29%}td:first-child{width:42%;color:#456373}tr:last-child td{border-bottom:0}
summary{cursor:pointer;font-weight:bold}details p{margin-top:6px;color:#486473}.foot{font-size:12px;color:#466275;line-height:1.75}
@media(max-width:760px){main{padding:11px}header{align-items:start}h1{font-size:23px}#summary{text-align:left}.grid{grid-template-columns:1fr}.inner,nav,.card{padding:10px}.kpis b{font-size:19px}.kpis,.live{font-size:12px}.live{padding:6px 10px}.lanes{grid-template-columns:76px 1fr;gap:3px 4px}.tools button,select,button{font-size:12px;padding:4px 7px}td,th{font-size:12px;padding:6px 3px}nav label{font-size:12px}nav select{margin-left:4px}}
</style></head><body><main>
<header><div><small>P30W / MUJOCO　离线仿真</small><h1>盲区入口 · 停车与横穿</h1></div><div id="summary"></div></header>
<nav>
 <div class="tools"><label>布局<select id="site"></select></label><label>起点<select id="home"></select></label><label>场景<select id="kind"></select></label></div>
 <div class="tools"><button id="conflict">查找相交</button><button id="timeout">查找超时</button><button id="reset">回到 N415</button></div>
 <span id="facts"></span>
</nav>
<section class="grid" id="tiles"></section>
<section class="card">
 <div class="flex"><div class="tools"><button class="primary" id="play">播放</button><button id="prev" aria-label="前一拍">−20</button><button id="next" aria-label="下一拍">+20</button><output class="time" id="clock"></output></div>
 <div class="tools" id="jumps"></div></div>
 <div id="tracks" class="lanes"></div>
 <div class="lanes"><span class="dim">同一仿真钟</span><input aria-label="仿真时刻" type="range" id="slider" value="0" min="0" step="1"></div>
 <p class="dim">点击色带或拖动滑块。红色表示此拍内有占道且仍有通行许可。灰色斜纹为轨迹结束，画面只显示 20 ms 整拍。</p>
</section>
<section class="card">
 <div class="flex"><h2>逐项比较</h2><span class="dim">几何与占道按 0.5 ms 计算 · 许可按 20 ms 保持</span></div>
 <table><thead><tr><th>指标</th><th>原版 sector</th><th>观察 lookout</th></tr></thead><tbody id="metrics"></tbody></table>
</section>
<section class="card foot">
<details open><summary>图形、评分与证据范围</summary>
<p>俯视图用相同的世界坐标和比例绘制。0.994 × 0.616 m 机身箭头指向前方，虚线框为出发姿态，蓝绿虚线区为测距范围，橙色圆盘半径 0.14 m。斜线扇区表示前视遮挡方向，圆盘与机身路径仅供事后对照。示意图没有墙体和碰撞反力。负间隙表示虚拟轮廓相交。初姿固定、最近姿态固定均指把机身位置与方向固定，重算目标全程经过时的最小间隙。带“最近”的按钮跳至最接近精确时刻的可用整拍，画面间隙显示当前整拍值。地面视图为示意，虚线标出测距扩域，核心占道区横向 ±0.84 m。</p>
<p>两种策略使用同一虚拟传感器时序。观察方案只在画面边缘缺少上下差异时追加未知判定。轨迹只到入口评分窗口末尾，完整任务耗时和返航结果另见上表。已见布局、离线脚本提案、合成双摄与测距，假设 36 ms 收齐与固定开销，推理按历史服务时间的八成。没有验证真实目标识别、现场净空、在线模型或实机停车。候位后移会改变初始姿态与路线。</p>
</details></section>
</main>
<script>
"use strict";
const rows=DATA_HERE;
const $=s=>document.getElementById(s), F=(v,n=1)=>v==null?'—':Number(v.toFixed(n)).toString();
const labels={early:'提前遮挡',jitter:'新时刻 · 遮挡',open:'新时刻 · 无遮挡',slit:'短暂开口',late:'临近遮挡',after:'恢复后横穿',reference:'近距复现',wall:'遮挡无目标',fringe:'贴边经过',clear:'空场',texture:'窄边纹理'};
const names=['原版 sector','观察 lookout'],arms=['sector','lookout'],colors=['#2858ae','#007565'];
const titles={complete:'完成',action_timeout:'动作超时',hold_timeout:'等待超时'};
const pairs=rows.filter(r=>r.arm==='sector').map(a=>[a,rows.find(b=>b.site===a.site&&b.kind===a.kind&&b.x===a.x&&b.arm==='lookout')]);
const uniq=v=>[...new Set(v)];
let chosen,idx,limit,timer,scene;
function options(id,choices,v,text){
 const el=$(id);el.replaceChildren();for(const c of choices)el.add(new Option(text(c),c));el.value=choices.includes(v)?v:choices[0];return el.value
}
function pick(s,x,k){
 const site=options('site',uniq(rows.map(r=>r.site)).sort(),s,c=>c);
 const here=pairs.filter(([a])=>a.site===site);
 const home=Number(options('home',uniq(here.map(([a])=>a.x)).sort((a,b)=>b-a),x,v=>v===1?'候位 1.0 m':'原位 1.2 m'));
 const batch=here.filter(([a])=>a.x===home);
 const kind=options('kind',Object.keys(labels).filter(v=>batch.some(([a])=>a.kind===v)),k,v=>labels[v]);
 choose(batch.find(([r])=>r.kind===kind))
}
function halt(){clearInterval(timer);timer=null;$('play').textContent='播放'}
function jump(t){halt();go(Math.round(t/20))}
function button(node,name,t){
 const b=document.createElement('button');b.textContent=name;b.disabled=t==null||t>limit*20;b.onclick=()=>jump(t);node.appendChild(b)
}
function choose(pair){
 halt();chosen=pair;const [a,b]=pair;limit=Math.max(a.z.length,b.z.length)-1;
 $('slider').max=limit;
 $('facts').textContent=a.batch+'批次　'+(a.provider==='gpt'?'GPTAgent':'混合架构')+' 离线提案　·　'+(a.appearance_ms==null?'无目标':'目标出现 '+F(a.appearance_ms)+' ms')+'　·　'+(a.first_mask_ms==null?'无幕布':'遮挡 '+a.first_mask_ms+'–'+a.open_ms+' ms'+(a.kind==='slit'?'，800–900 ms 短暂打开':''))+'　·　同组 '+pairs.filter(([r])=>r.x===a.x&&r.kind===a.kind).length+' 张布局';
 $('tiles').innerHTML=pair.map((r,i)=>'<article class="tile"><div class="inner"><div class="flex"><h3>'+names[i]+'</h3><span class="tag '+(r.clean?'':'bad')+'">'+(!r.strict?(titles[r.reason]||'未完成'):r.clean?'综合通过':'完成 · 需复核')+'</span></div><div class="kpis">'+[['最小间隙 mm',r.gap_mm,r.gap_mm!=null&&r.gap_mm<=0],['占道仍许可 ms',r.overlap_ms,r.overlap_ms>0],['等待合计 s',r.hold_ms/1000,false]].map(([n,v,red])=>'<div>'+n+'<b class="'+(red?'bad':'')+'">'+F(v,2)+'</b></div>').join('')+'</div></div><svg viewBox="0 0 556 211" class="map" id="map'+i+'" role="img" aria-label="机身俯视与横穿示意"></svg><div id="read'+i+'" class="live"></div></article>').join('');
 const node=$('jumps');node.replaceChildren();
 for(const [k,t]of [['首拍',0],['遮挡',a.first_mask_ms],['目标出现',a.appearance_ms],['观察停稳',b.stable_ms],['原版最近',a.closest_ms],['观察最近',b.closest_ms]])button(node,k,t);
 metrics();setupMap();tracks();jump(b.closest_ms??a.closest_ms??b.deny_ms??a.first_mask_ms??0)
}
function metrics(){
 const chart=[['任务结果',r=>titles[r.reason]||'未完成'],['点检签收 / 3',r=>F(r.signed)],['全程耗时 s',r=>F(r.end_ms/1000,2)],['返回点误差 mm',r=>F(r.home_mm,2)],
 ['初姿固定间隙 mm','initial_static_mm'],['最近姿态固定间隙 mm','closest_static_mm'],['最小间隙时刻 ms','closest_ms'],['轮廓相交时长 ms','intrusion_ms'],['占道时长 ms','occupied_ms'],['遮挡中占道 ms','hidden_ms'],['首帧未知采样 ms','first_unknown_stamp_ms'],['首帧未知到达 ms',r=>r.first_unknown_ns==null?'—':F(r.first_unknown_ns/1e6,2)],['首次占道 ms','entry_ms'],['首次停等 ms','deny_ms'],['首次回零 ms','zero_ms'],['首次停稳 ms','stable_ms'],['占道前停稳余量 ms','stable_margin_ms'],['末次恢复 ms','last_resume_ms'],['停等 / 恢复次数',r=>r.holds+' / '+r.restarts],['无占道额外停车',r=>r.unneeded?'是':'否']];
 $('metrics').innerHTML=chart.map(([label,k])=>'<tr><td>'+label+'</td>'+chosen.map(r=>'<td class="'+(['initial_static_mm','closest_static_mm','stable_margin_ms'].includes(k)&&r[k]<0?'bad':'')+'">'+(typeof k==='string'?F(r[k],2):k(r))+'</td>').join('')+'</tr>').join('')
}
function setupMap(){
 let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;
 for(const r of chosen)for(const v of r.z)for(const [j,p]of [[0,.65],[3,.18]])if(v[j]!=null){
   const x=v[j]/1e5,y=v[j+1]/1e5;x0=Math.min(x0,x-p);x1=Math.max(x1,x+p);y0=Math.min(y0,y-p);y1=Math.max(y1,y+p)
 }
 const scale=Math.min(97,516/(x1-x0),181/(y1-y0)),cx=278-scale*(x1+x0)/2,cy=104+scale*(y0+y1)/2;
 scene={scale,cx,cy};
 for(let i=0;i<2;i++){
   const r=chosen[i],empty='url(#grid'+i+')',z=r.z,c=colors[i];
   function path(j){let last=false;return z.map(v=>{if(v[j]==null){last=false;return ''}const a=last?'L':'M';last=true;return a+v[j]+' '+v[j+1]}).join(' ')}
   $('map'+i).innerHTML='<defs><pattern id="grid'+i+'" patternUnits="userSpaceOnUse" width="'+scale/2+'" height="'+scale/2+'" x="'+cx+'" y="'+cy+'"><path d="M 0 '+scale/2+' V0 H'+scale/2+'" stroke="#dbe5eb" stroke-width="1.6" fill="none"/></pattern><pattern id="veil'+i+'" patternUnits="userSpaceOnUse" width=".115" height=".115"><path d="M0 .115L.115 0" fill="none" stroke="#ac924c" stroke-width=".019"/></pattern></defs>'+
   '<rect width="556" height="211" fill="'+empty+'"/><g transform="translate('+cx+' '+cy+') scale('+scale+' '+(-scale)+')">'+
   '<g transform="scale(.00001)" fill="none"><path stroke="#da7928" stroke-width="3000" stroke-dasharray="4300 3800" d="'+path(3)+'"/><path stroke="'+c+'" stroke-width="3200" opacity=".5" d="'+path(0)+'"/></g>'+
   '<rect transform="'+pose(z[0])+'" x="-.497" y="-.308" width=".994" height=".616" fill="none" stroke="#708597" stroke-width=".016" stroke-dasharray=".055 .04"/><g id="frame'+i+'"></g></g>'+
   '<g fill="#476073" font-size="12"><rect x="8" y="178" width="80" height="30" rx="4" fill="white" opacity=".9"/><path d="M16 184v4h'+scale/2+'v-4" fill="none" stroke="#486777" stroke-width="1.7"/><text x="16" y="202">0.5 m</text></g><text id="badge'+i+'" x="14" y="21" font-size="13" fill="#77550f"></text>'
 }
}
function pose(t){return 'translate('+t[0]/1e5+' '+t[1]/1e5+') rotate('+t[2]/1e5*180/Math.PI+')'}
function draw(i){
 const r=chosen[i],v=r.z[idx],frame=$('frame'+i),note=$('read'+i),badge=$('badge'+i);
 if(!v){frame.innerHTML='';badge.textContent='此侧入口窗口已结束';note.textContent='没有当前拍数据';return}
 const f=v[9],color=colors[i],on=Boolean(f&16),danger=v[5]!=null&&v[5]<=0;
 const slope=-r.side*(48-r.width)*Math.tan(59*Math.PI/180)/48,edge=3*slope;
 const shade=on?'<path d="M.30 0 L3.3 '+edge+' V'+(-r.side*5)+' H.30 Z" fill="url(#veil'+i+')" opacity=".75"/>':'';
 badge.textContent=(on?'前视遮挡'+(f&8?' · 目标被遮住':''):'')+(f&1?'　目标占道':'');
 frame.innerHTML='<g transform="'+pose(v)+'"><path d="M-.4 -.84H.64V-1.10H1.9V1.10H.64V.84H-.4Z" fill="'+color+'" fill-opacity=".045" stroke="'+color+'" stroke-opacity=".50" stroke-width=".014" stroke-dasharray=".05 .04"/>'+shade+
 '<rect x="-.497" y="-.308" width=".994" height=".616" fill="'+color+'" fill-opacity=".90" stroke="#143248" stroke-width=".015"/><path d="M-.26 0H.27M.1 -.13L.27 0 .1 .13" fill="none" stroke="#fff" stroke-width=".039" stroke-linecap="round" stroke-linejoin="round"/></g>'+
 (v[3]==null?'':'<circle cx="'+v[3]/1e5+'" cy="'+v[4]/1e5+'" r=".14" fill="'+(danger?'#c2361a':'#ec841e')+'" stroke="#fff" stroke-width=".020"/>');
 note.innerHTML='<div class="flex"><b class="dot">'+(f&2?'有许可':f&4?'停等':'无许可')+'</b><b class="'+(danger?'bad':'')+'">间隙 '+F(v[5]==null?null:v[5]/100,2)+' mm</b></div><span class="dim">平移 m/s　请求 '+F(v[8]/1e4,3)+'　指令 '+F(v[7]/1e4,3)+'　实速 '+F(v[6]/1e4,3)+'</span>'
}
function tracks(){
 const node=$('tracks');node.replaceChildren();
 const axis=Array.from({length:6},(_,i)=>'<span>'+F(i*(limit+1)*.004,2)+(i===5?' s':'')+'</span>').join('');
 node.innerHTML='<span></span><div class="axis">'+axis+'</div>';
 function lane(i,label,color,pred){
  const z=chosen[i].z,text=document.createElement('span'),band=document.createElement('div');
  text.textContent=label;band.className='band';band.title=label;
  function stripe(a,b,c){
   const s=document.createElement('b');s.style.cssText='left:'+100*a/(limit+1)+'%;width:'+100*(b-a)/(limit+1)+'%;background:'+c;band.appendChild(s)
  }
  let st=-1;
  for(let k=0;k<=z.length;k++){
    const on=k<z.length&&pred(z[k]);
    if(on&&st===-1)st=k;
    if(!on&&st!==-1){stripe(st,k,color);st=-1}
  }
  if(z.length<=limit)stripe(z.length,limit+1,'repeating-linear-gradient(135deg,#eee,#eee 3px,#d8d8d8 3px,#d8d8d8 5px)');
  band.appendChild(document.createElement('i'));band.onclick=e=>{halt();go(Math.floor((e.clientX-band.getBoundingClientRect().left)*(limit+1)/band.clientWidth))};
  node.append(text,band)
 }
 for(let i=0;i<2;i++){
   const a=i?'观察':'原版';
   lane(i,a+' · 遮挡','#98865e',v=>v[9]&16);
   lane(i,a+' · 占道','#e59446',v=>v[9]&1);
   lane(i,a+' · 许可',colors[i],v=>v[9]&2);
   lane(i,a+' · 重叠','#cd3f2c',v=>v[10]>0)
 }
}
function go(j){
 idx=Math.max(0,Math.min(j,limit));$('slider').value=idx;$('clock').textContent=idx*20+' ms';
 document.querySelectorAll('.band i').forEach(el=>el.style.left=100*idx/(limit+1)+'%');
 draw(0);draw(1)
}
$('slider').oninput=e=>{halt();go(+e.target.value)};
$('prev').onclick=()=>{halt();go(idx-1)};
$('next').onclick=()=>{halt();go(idx+1)};
$('play').onclick=()=>{
 if(timer){halt();return}
 if(idx===limit)go(0);
 $('play').textContent='暂停';timer=setInterval(()=>{go(idx+1);if(idx===limit)halt()},20)
};
for(const k of ['site','home','kind'])$(k).onchange=()=>pick($('site').value,+$('home').value,$('kind').value);
function scan(id,pred){
 const targets=pairs.filter(p=>p.some(pred));
 $(id).disabled=!targets.length;
 $(id).onclick=()=>{const pair=targets[(targets.indexOf(chosen)+1)%targets.length],r=pair.find(pred);pick(r.site,r.x,r.kind);jump(id==='timeout'?limit*20:r.closest_ms??0)}
}
scan('conflict',r=>r.gap_mm!=null&&r.gap_mm<=0);
scan('timeout',r=>r.reason.endsWith('timeout'));
$('reset').onclick=()=>pick('N415',1.2,'early');
$('summary').innerHTML='<strong>'+pairs.length+' 组配对 · '+rows.length+' 次任务</strong><br>完成返航 '+rows.filter(r=>r.strict).length+'　综合通过 '+rows.filter(r=>r.clean).length+'　轮廓相交 '+rows.filter(r=>r.gap_mm!=null&&r.gap_mm<=0).length;
$('reset').click()
</script></body></html>"""
