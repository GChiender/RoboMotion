"""Four-route, synchronous simulator evidence. Only designs and the 84 pose traces are read."""
import json
from pathlib import Path
import numpy as np
from s2r_detour.view import check,body,encode,KINDS,SITES

MODES=('old','shift','turn','both')


def bounds(q,yaw):
    """Extent of the body-frame occupancy zone over the entire time window."""
    check(q.ndim==2 and q.shape[1]>=2 and yaw.shape==(len(q),) and len(q)>0 and
          np.isfinite(q).all() and np.isfinite(yaw).all(),'bad extents')
    c,s=np.cos(yaw),np.sin(yaw)
    corners=np.vstack([q[:,:2]+np.column_stack([x*c-y*s,x*s+y*c])
                       for x in (-.40,1.90) for y in (-.84,.84)])
    return corners.min(0),corners.max(0)


def match(cfg,ref,mode,site,name):
    home=[.8 if mode in ('shift','both') else 1.,4.]
    check(cfg['horizon']==14000 and cfg['home']==home and
          (cfg.get('layout')==mode if mode!='old' else cfg['branch']=='detour'),'strategy')
    check(cfg['closures']['N417']['status']=='REVIEW','no route')
    m=cfg['maps'][site]
    check(dict(ref['maps'][site],start=home)==m and m['id']==site,'map')
    p=cfg['closures'][site]
    check(p['status']=='SIMULATE' and p['cells']==ref['closures'][site]['cells']
          and len(p['cells'])==21 and len(p['legs'])==4,'plan')
    c=cfg['conditions'][name][site]
    check(c==ref['conditions'][name][site] and c['condition']==name.split('_')[1]
          and c['target'] and c['kind']=='sudden' and c['shade']==c['lift']==-1,'event')
    pts=[home]+[w for leg in p['legs'] for w in leg]
    check(np.allclose([leg[-1] for leg in p['legs']],m['points']+[home],atol=1e-8,rtol=0),'destinations')
    return c,pts


def collect(root):
    paths=[root.parent/'盲口绕行01/复验']+[root/'路线'/k for k in MODES[1:]]
    plans=[json.loads((d/'设计.json').read_text()) for d in paths]
    ref=plans[0]
    pairs=[]
    for site in SITES:
        m=ref['maps'][site]
        cells=ref['closures'][site]['cells']
        for kind in KINDS:
            name='avoid_'+kind
            arms=[]
            extents=[np.array(cells)[:,:2],np.array(cells)[:,2:4]]
            for mode,plan,d in zip(MODES,plans,paths,strict=True):
                c,route=match(plan,ref,mode,site,name)
                with np.load(d/name/'lookout'/(site+'-body.npz'),allow_pickle=False) as fp:q=fp['q']
                arm,xy,active=body(q,c)
                if mode=='old':
                    tick=2*(c['at']+c['start'])
                    check(active==[[tick,tick+2880],[tick+5080,tick+7960]],'clock')
                    positions,times=xy,active
                    extents.append(xy.T)
                else:check(active==times and np.array_equal(positions,xy),'changed crossing')
                w,x,y,z=q[:,3:7].T
                extents.extend(bounds(q,np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))))
                distance=1000*np.linalg.norm(np.vstack([q[a:b,:2] for a,b in active])-xy.T,axis=1)
                arm.update(mode=mode,route=route,minCenter=float(distance.min()))
                arms.append(arm)
            limits=np.vstack(extents)
            pairs.append(dict(site=site,label=m['label'],kind=kind,size=m['size'],boxes=m['boxes'],
               points=m['points'],bounds=[limits.min(0).tolist(),limits.max(0).tolist()],
               cells=cells,arms=arms,active=times,disk=[encode(z,1e5) for z in positions]))
    return pairs


def render(root:Path)->str:
    payload=json.dumps(collect(root),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    return HTML.replace('DATA_HERE',payload.replace('<',r'\u003c'))


HTML=r"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>P30W · 入口路线与观察站</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1250px;padding:20px;background:#eff3f6;color:#143044;font:14px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,nav,.line,.tools,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:10px;justify-content:space-between}
header{padding:0 1px 14px}header small{color:#166860;font-weight:bold;letter-spacing:1.6px}
h1,h2,p{margin:0}h1{font-size:26px}h2{font-size:18px}p,small{color:#51687a}small{font-size:12px}
nav,article,section{background:#fff;border:1px solid #d8e3eb;border-radius:14px;overflow:hidden}nav,section{padding:12px 16px}
button,select{cursor:pointer;border:1px solid #cbd7df;border-radius:7px;background:#fff;color:#133d55;font:inherit;padding:5px 10px;min-height:34px}
button:hover,select:hover{border-color:#115986;background:#edf5fb}button:disabled{opacity:.42;cursor:default}
.primary,.primary:hover{background:#16394e;color:white;border-color:transparent}.tools,.legend{justify-content:flex-start;gap:6px}
#counter{font-size:13px;text-align:right}#counter b{font-size:21px}#counter em{font-style:normal;color:#12766d}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}article{--ink:#265bb2;border-top:4px solid var(--ink)}article+article{--ink:#12766d}
.head{padding:10px 16px}.head h2{color:var(--ink)}.head .state{padding:3px 10px;border-radius:5px;background:#e8f3ee;color:#0f675b;font-weight:bold}
.head .state.warn{color:#9f301c;background:#fbe4dd}
.stats{display:grid;grid-template-columns:1.22fr 1fr 1fr;gap:8px;font-size:12px;color:#51687a}.stats b{display:block;color:#143044;font-size:18px}
svg{display:block;width:100%;background:#f5f8fb}.legend{gap:6px 16px;padding:1px 3px 10px;font-size:13px;color:#4b6376}
.live{padding:7px 16px;font-size:13px}.warn{color:#b83319!important}.time{font-size:20px}
input{width:100%;accent-color:#213e50;cursor:pointer}
#bands{display:grid;grid-template-columns:82px 1fr;gap:4px 7px;align-items:center;font-size:12px;margin-top:8px}
.axis{display:flex;justify-content:space-between}.bar{height:14px;position:relative;cursor:pointer;background:repeating-linear-gradient(90deg,#eef3f6,#eef3f6 calc(10% - 1px),#d8e2e8 calc(10% - 1px),#d8e2e8 10%);overflow:hidden;border-radius:3px}
.bar b,.bar i{display:block;position:absolute;top:0;bottom:0}.bar i{width:2px;background:#142839;border-left:1px solid white;box-sizing:content-box}
#jumps{margin-top:10px;font-size:13px}footer{margin-top:10px;color:#506779;font-size:13px}
@media(max-width:740px){body{padding:9px}.grid{grid-template-columns:1fr}h1{font-size:21px}.head,.live,section,nav{padding:9px}
.stats b{font-size:16px}button,select{padding:5px 7px;font-size:12px}#counter{text-align:left}.time{font-size:17px}}
.modes{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin:10px 0 0}
.modes input{width:auto;margin:0;vertical-align:middle}.modes label{white-space:nowrap;font-size:13px}
.modes .tools{gap:15px}.head h2{font-size:17px}.head .state{font-size:12px}
.modes select{border-width:0 0 2px 0;background:#fff}#left{border-color:#265bb2}#right{border-color:#12766d}
.live{font-size:12px}.live b{color:var(--ink)}.state.near{background:#fff2cc;color:#8d560a}
.grid{margin-top:8px}.legend{font-size:12px}.legend span{white-space:nowrap}
#counter{font-size:12px}#counter b{font-size:19px}
@media(max-width:560px){.modes .tools{gap:8px}.modes label,.modes select{font-size:12px}.modes select{max-width:136px}h1{font-size:19px}#counter br{display:none}#counter b{margin-left:8px}.legend{gap:3px 10px}.head h2{font-size:15px}.stats b{font-size:15px}}
</style></head><body>
<header><div><small>P30W　/　离线仿真　·　7 张布局 × 3 个时刻</small><h1>观察站位置和起步方向怎样改变绕行间隙？</h1></div><div id="counter"></div></header>
<nav><div class="tools"><select id="site" aria-label="布局"></select><select id="kind" aria-label="出现时刻"><option value="matched">对齐出发</option><option value="later6">再延后 600 ms</option><option value="later12">再延后 1200 ms</option></select></div>
<div class="tools"><button id="worst">联合最窄</button><button id="edge">间隙增加最多</button><button id="safe">占道减少最多</button><button id="reset">初始示例</button></div></nav>
<div class="modes"><div class="tools"><label>左图 <select id="left"></select></label><label>右图 <select id="right"></select></label></div><div class="tools"><label><input type="checkbox" id="zone" checked> 占道区</label><label><input type="checkbox" id="full"> 完整地图</label></div></div>
<div class="grid" id="grid"></div>
<div class="legend"><span>◼ 机身与白色朝向箭头</span><b style="color:#a86117">● 横穿目标</b><b style="color:#b63520">● 相交</b><b style="color:#765691">▦ 绕行规划限制带</b><span>彩色实线为仿真轨迹，虚线为规划与横穿方向，网格 0.5 m</span></div>
<section>
<div class="line"><div class="tools"><button id="play" class="primary">播放</button><select id="speed" aria-label="播放速度"><option value=".1">0.1 ×</option><option value=".5">0.5 ×</option><option value="1" selected>1 ×</option><option value="2">2 ×</option></select>
<button id="prev">−0.5 ms</button><button id="next">+0.5 ms</button></div><b id="clock" class="time"></b><span id="which"></span></div>
<input id="slider" type="range" min="0" max="28000" step="1" aria-label="物理步">
<div id="bands"></div><div class="tools" id="jumps"></div>
</section>
<footer>图中为同一世界坐标、同一横穿时刻的仿真真值。站位改变表示从 x = 0.8 m 静止出发，原位为 1.0 m。切向表示沿禁行带的切线方向起步。图中紫色禁行带仅约束规划，灰色为地图实体。N417 无可用路线，未纳入。<br>只看突现目标的前 14 秒。淡色区域按机身前向 −0.40 至 1.90 m、左右 ±0.84 m 绘制，目标中心坐标取整到厘米后判定占道。间隙为 0.994 × 0.616 m 机身矩形到半径 0.14 m 目标圆盘的有符号距离，非正即相交。中心距不考虑机身朝向。没有接触反作用。<br>播放可能跳帧，可按 0.5 ms 逐步查看。坐标保留 0.01 mm，统计取自原始物理步。此页未评估沿新路线出现的横穿、运动许可、停稳及返航。</footer>
<script>
const pairs=DATA_HERE,$=s=>document.getElementById(s),colors=['#265bb2','#12766d'];
const names=['原位 · 常规','后移 · 常规','原位 · 切向','后移 · 切向'];
let pair,z,target,idx,timer,started,base,chosen=[0,3];
function decode([s,c],factor){
 const b=atob(s),a=new Float64Array(b.length);
 for(let i=0;i<b.length;i++)a[i]=(b.charCodeAt(i)<<24)>>24;
 for(const [j,v] of c)a[j]=v;
 let acc=0;for(let i=0;i<b.length;i++){acc+=a[i];a[i]=acc/factor}
 return a
}
function on(spans,j){return spans.some(([a,b])=>a<=j&&j<b)}
function patch(x,y,w,h,c){return '<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>'}
function map(i){
 const a=chosen[i],r=pair.arms[a],ink=colors[i],all=$('full').checked;
 const [[x0,y0],[x1,y1]]=all?[[0,0],pair.size]:pair.bounds;
 const s=Math.min(550/(x1-x0+.60),320/(y1-y0+.60)),dx=285-(x0+x1)*s/2,dy=169+(y0+y1)*s/2;
 let h='<g transform="translate('+dx+' '+dy+') scale('+s+' '+(-s)+')">'+patch(0,0,...pair.size,'#fafcff');
 const [width,height]=pair.size;
 for(let k=0;k<=Math.max(width,height);k+=.5){
  const path=(k<=width?'M'+k+' 0V'+height:'')+(k<=height?' M0 '+k+'H'+width:'');
  h+='<path d="'+path+'" stroke="#d7e3eb" stroke-width="'+.75/s+'"/>';
 }
 for(let [x,y,u,v] of pair.boxes)h+=patch(x,y,u-x,v-y,'#bdc9d3');
 for(let [x,y,u,v] of pair.cells)h+=patch(x,y,u-x,v-y,'#8852a4');
 let plan=r.route;
 if(!all){
   let end=1;
   while(end<plan.length-1&&plan[end][0]<x1+.2&&plan[end][1]>y0-.2&&plan[end][1]<y1+.2)end++;
   plan=plan.slice(0,end+1)
 }
 function line(points,style){return '<polyline points="'+points.map(p=>p.join(',')).join(' ')+'" fill="none" '+style+'/>'}
 h+=line(plan,'stroke="'+ink+'" stroke-width="'+1.8/s+'" stroke-dasharray="'+5/s+' '+5/s+'" opacity=".66"');
 for(const [x,y] of plan)h+='<circle cx="'+x+'" cy="'+y+'" r=".047" fill="#fff" stroke="'+ink+'" stroke-width=".015"/>';
 if(all)for(const [x,y] of pair.points)h+=patch(x-.09,y-.09,.18,.18,'#162e48');
 h+='<path d="M'+target[0][0]+' '+target[1][0]+' L'+target[0][2880]+' '+target[1][2880]+'" stroke="#bd751b" stroke-width="'+2/s+'" stroke-dasharray="'+4/s+' '+3/s+'"/>';
 const [xs,ys]=z[a].pose;
 let pts=[];for(let j=0;j<=28000;j+=40)pts.push([xs[j],ys[j]]);
 h+=line(pts,'stroke="'+ink+'" stroke-width="'+3/s+'" opacity=".94"');
 h+='<g id="robot'+i+'"><rect id="zone'+i+'" x="-.4" y="-.84" width="2.3" height="1.68" stroke-width="'+1.4/s+'" fill-opacity=".115" stroke-dasharray="'+5/s+' '+2/s+'"/>';
 h+='<rect x="-.497" y="-.308" width=".994" height=".616" rx=".05" fill="'+ink+'" stroke="#17334a" stroke-width=".015"/><path d="M-.26 0H.25 M.12 .13L.26 0 .12 -.13" stroke="white" stroke-width=".043" stroke-linecap="round" fill="none"/>';
 for(let u of [-.38,.23])for(let v of [-.30,.225])h+=patch(u,v,.15,.075,'#132938');
 h+='</g><circle id="circle'+i+'" r=".14" stroke="white" stroke-width=".019"/></g>';
 h+='<g transform="translate(16 309)"><rect x="-7" y="-7" width="'+(s/2+20)+'" height="32" fill="white" opacity=".92" rx="4"/><path d="M0 0V4H'+s/2+'V0" stroke="#37586e" stroke-width="1.5" fill="none"/><text x="0" y="19" fill="#395a6f" font-size="12">0.5 m</text></g>';
 $('map'+i).innerHTML=h
}
function go(j){
 idx=Math.max(0,Math.min(28000,j));$('slider').value=idx;$('clock').textContent=(idx/2).toFixed(1)+' ms';
 document.querySelectorAll('.bar i').forEach(e=>e.style.left=(100*idx/28001)+'%');
 const turn=pair.active.findIndex(([a,b])=>a<=idx&&idx<b),u=turn<0?-1:turn*2880+idx-pair.active[turn][0];
 $('which').textContent=turn<0?'目标未在场':turn?'返向横穿':'首次横穿';
 chosen.forEach((a,i)=>{
  const {pose,gap}=z[a],r=pair.arms[a],[x,y,h]=pose.map(v=>v[idx]),b=$('circle'+i),area=$('zone'+i);
  $('robot'+i).setAttribute('transform','translate('+x+' '+y+') rotate('+(h*180/Math.PI)+')');
  const hit=on(r.hit,idx),inside=on(r.inside,idx),ink=hit?'#b93422':inside?'#c27a09':colors[i];
  area.style.display=$('zone').checked?'':'none';area.setAttribute('stroke',ink);area.setAttribute('fill',ink);
  b.style.display=u<0?'none':'';
  if(u>=0){b.setAttribute('cx',target[0][u]);b.setAttribute('cy',target[1][u]);b.setAttribute('fill',hit?'#ce3019':'#df841c')}
  let state=$('state'+i);state.textContent=hit?'机身相交':inside?'当前占道':u<0?'目标未在场':'未占道';
  state.className='state '+(hit?'warn':inside?'near':'');
  let center=u<0?'—':(Math.hypot(target[0][u]-x,target[1][u]-y)*1000).toFixed(1)+' mm';
  $('live'+i).innerHTML='<span>中心距 '+center+'</span><b class="'+(hit?'warn':'')+'">当前间隙 '+(u<0?'—':gap[u].toFixed(2)+' mm')+'</b>'
 })
}
function halt(){if(timer)cancelAnimationFrame(timer);timer=null;$('play').textContent='播放'}
function step(j){halt();go(j)}
function lane(t,spans,color){
 const bar=document.createElement('div'),title=document.createElement('span');
 title.textContent=t;bar.className='bar';
 bar.innerHTML=spans.map(([a,b])=>'<b style="left:'+a/280.01+'%;width:'+(b-a)/280.01+'%;background:'+color+'"></b>').join('')+'<i></i>';
 bar.onclick=e=>step(Math.round(28000*(e.clientX-bar.getBoundingClientRect().left)/bar.clientWidth));
 $('bands').append(title,bar)
}
function display(at){
 halt();
 $('left').value=chosen[0];$('right').value=chosen[1];
 for(const [side,i] of [['left',0],['right',1]])for(const o of $(side).options)o.disabled=+o.value===chosen[1-i];
 $('grid').innerHTML=chosen.map((a,i)=>{
    const r=pair.arms[a];
    return '<article><div class="head"><div class="line"><h2>'+names[a]+'起步</h2><span id="state'+i+'"></span></div><div class="stats"><div>最小间隙 · mm<b class="'+(r.duration?'warn':'')+'">'+r.minimum.toFixed(2)+'</b></div><div>最小中心距 · mm<b>'+r.minCenter.toFixed(1)+'</b></div><div>占道 · ms<b>'+r.occupied+'</b></div></div></div><svg role="img" aria-label="'+names[a]+'路线" id="map'+i+'" viewBox="0 0 570 338"></svg><div class="live line" id="live'+i+'"></div></article>'
 }).join('');
 $('bands').innerHTML='<span>任务时间</span><div class="axis">'+Array.from({length:8},(_,k)=>'<span>'+k*2+'s</span>').join('')+'</div>';
 $('jumps').textContent='';
 function jump(t,k){let b=document.createElement('button');b.textContent=t;b.disabled=k==null;b.onclick=()=>step(k);$('jumps').appendChild(b)}
 lane('目标在场',pair.active,'#da952e');jump('起点',0);jump('首次出现',pair.active[0][0]);jump('返向出现',pair.active[1][0]);
 chosen.forEach((a,i)=>{
   map(i);const n=i?'右图':'左图',r=pair.arms[a];
   lane(n+' · 占道',r.inside,colors[i]);lane(n+' · 相交',r.hit,'#c1361d');
   jump(n+'最近',r.closest);jump(n+'入区',r.inside.length?r.inside[0][0]:null);
 });
 const n=a=>pairs.filter(p=>p.arms[a].inside.length).length;
 $('counter').innerHTML='左、右路线出现占道的次数<br><b>'+n(chosen[0])+' / 21　·　<em>'+n(chosen[1])+' / 21</em></b>';
 go(at)
}
function choose(p){
 pair=p;$('site').value=p.site;$('kind').value=p.kind;
 z=p.arms.map(r=>({pose:r.pose.map(x=>decode(x,1e5)),gap:decode(r.gap,100)}));
 target=p.disk.map(x=>decode(x,1e5));display(p.arms[chosen[0]].closest)
}
function animate(now){let k=base+Math.floor((now-started)*2*(+$('speed').value));go(k);if(idx===28000)halt();else timer=requestAnimationFrame(animate)}
$('play').onclick=()=>{if(timer){halt();return}base=idx===28000?0:idx;started=performance.now();timer=requestAnimationFrame(animate);$('play').textContent='暂停'};
$('speed').onchange=()=>{if(timer){base=idx;started=performance.now()}};
$('slider').oninput=e=>step(+e.target.value);$('next').onclick=()=>step(idx+1);$('prev').onclick=()=>step(idx-1);
for(let p of pairs.filter(p=>p.kind==='matched'))$('site').add(new Option(p.site+' · '+p.label,p.site));
$('site').onchange=$('kind').onchange=()=>choose(pairs.find(p=>p.site===$('site').value&&p.kind===$('kind').value));
const closest=f=>pairs.reduce((a,b)=>f(a)<f(b)?a:b);
for(const [side,i] of [['left',0],['right',1]]){
 names.forEach((n,k)=>$(side).add(new Option(n,k)));
 $(side).onchange=()=>{chosen[i]=+$(side).value;display(idx)};
}
$('zone').onchange=()=>go(idx);$('full').onchange=()=>display(idx);
function pick(f,side=0){chosen=[0,3];let p=closest(f);choose(p);go(p.arms[chosen[side]].closest)}
$('worst').onclick=()=>pick(p=>p.arms[3].minimum,1);
$('edge').onclick=()=>pick(p=>p.arms[0].minimum-p.arms[3].minimum);
$('safe').onclick=()=>pick(p=>p.arms[3].occupied-p.arms[0].occupied);
$('reset').onclick=()=>{chosen=[0,3];$('zone').checked=true;$('full').checked=false;choose(pairs[0])};
$('reset').click()
</script></body></html>"""
