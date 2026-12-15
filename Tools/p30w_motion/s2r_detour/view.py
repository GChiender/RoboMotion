"""Frozen plan comparison. Only the two designs and 21 pairs of physics traces are loaded."""
from pathlib import Path
import base64,json
import numpy as np

SITES=('N411','N412','N413','N414','N415','N416','N418')
KINDS=('matched','later6','later12')
L=28001


def check(test,why):
    if not test:raise ValueError(why)


def spans(mask):
    changes=np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)
    return changes.tolist()


def encode(vals,scale):
    """Signed first difference plus exact residuals outside a signed byte."""
    check(np.isfinite(vals).all(),'nonfinite series')
    d=np.diff(np.rint(vals*scale).astype(np.int64),prepend=0)
    i=np.flatnonzero((d>127)|(d< -128))
    return [base64.b64encode(d.astype(np.int8).tobytes()).decode(),np.column_stack((i,d[i])).tolist()]


def body(q,c):
    check(q.shape==(L,7) and np.isfinite(q).all() and
          np.allclose(np.linalg.norm(q[:,3:7],axis=1),1,atol=1e-6),'truncated or invalid body')
    from s2r_blind.audit import geometry
    present,inside,_,_,_,gap,_,_,x,y,heading=geometry(c,q)
    check(present.any() and np.isfinite(gap[present]).all(),'missing crossing')
    hit=gap<=0
    obj=dict(pose=[encode(v,1e5) for v in [q[:,0],q[:,1],heading]],
             gap=encode(gap[present],100),minimum=float(gap.min()),closest=int(np.argmin(gap)),
             hit=spans(hit),inside=spans(inside),duration=float(hit.sum()*.5),occupied=float(inside.sum()*.5))
    return obj,np.stack([x[present],y[present]]),spans(present)


def collect(root):
    a=root.parent/'候位调度01/match'
    b=root/'复验'
    old,new=[json.loads((f/'设计.json').read_text()) for f in (a,b)]
    check(old['branch']=='match' and new['branch']=='detour' and
          old['horizon']==new['horizon']==14000 and old['home']==new['home']==[1.,4.],'design')
    check(new['closures']['N417']['status']=='REVIEW','scope')
    pairs=[]
    for site in SITES:
        m=new['maps'][site]
        cells=new['closures'][site]
        check(m==old['maps'][site] and cells['status']=='SIMULATE' and len(cells['cells'])==21,'layout')
        for k in KINDS:
            case='avoid_'+k
            c=old['conditions'][k][site]
            check(c==new['conditions'][case][site] and c['condition']==k and c['kind']=='sudden' and
                  c['target'] and c['shade']==c['lift']==-1,'scenario')
            pose=[];parts=[]
            for f,name in [(a,k),(b,case)]:
                with np.load(f/name/'lookout'/(site+'-body.npz'),allow_pickle=False) as z:q=z['q']
                result,xy,active=body(q,c)
                pose.append(q[:,:2]);parts.append(result)
                if f==a:disk=xy;times=active
                else:check(np.array_equal(xy,disk) and times==active,'changed world')
            tick=2*(c['at']+c['start'])
            check(times==[[tick,tick+2880],[tick+5080,tick+7960]] and
                  np.array_equal(pose[0][0],pose[1][0]),'timing')
            xy=np.vstack([*pose,disk.T,np.array(cells['cells'])[:,:2]])
            area=[xy.min(0).tolist(),xy.max(0).tolist()]
            pairs.append(dict(site=site,label=m['label'],kind=k,boxes=m['boxes'],size=m['size'],
                   cells=cells['cells'],bounds=area,arms=parts,active=times,disk=[encode(z,1e5)for z in disk]))
    return pairs


def render(root:Path)->str:
    content=json.dumps(collect(root),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    return HTML.replace('DATA_HERE',content.replace('<',r'\u003c'))


HTML=r"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>P30W · 横穿时的路线对照</title>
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
</style></head><body>
<header><div><small>P30W　/　离线仿真　·　7 张布局 × 3 个时刻</small><h1>同一条横穿路径，绕行留下多少间隙？</h1></div><div id="counter"></div></header>
<nav><div class="tools"><select id="site" aria-label="布局"></select><select id="kind" aria-label="出现时刻"><option value="matched">对齐出发</option><option value="later6">再延后 600 ms</option><option value="later12">再延后 1200 ms</option></select></div>
<div class="tools"><button id="worst">绕行最窄</button><button id="edge">原路线擦边</button><button id="safe">两侧均分离</button><button id="reset">初始示例</button></div></nav>
<div class="grid" id="grid"></div>
<div class="legend"><span>◼ 机身与白色朝向箭头</span><b style="color:#a86117">● 横穿目标</b><b style="color:#b63520">● 相交</b><b style="color:#765691">▦ 绕行规划限制带</b><span>虚线为目标路径，网格 0.5 m</span></div>
<section>
<div class="line"><div class="tools"><button id="play" class="primary">播放</button><select id="speed" aria-label="播放速度"><option value=".1">0.1 ×</option><option value=".5">0.5 ×</option><option value="1" selected>1 ×</option><option value="2">2 ×</option></select>
<button id="prev">−0.5 ms</button><button id="next">+0.5 ms</button></div><b id="clock" class="time"></b><span id="which"></span></div>
<input id="slider" type="range" min="0" max="28000" step="1" aria-label="物理步">
<div id="bands"></div><div class="tools" id="jumps"></div>
</section>
<footer>同一世界坐标、起点与突现时间表，两个画面同步显示入口前 14 秒。限制带仅对绕行规划生效，原路线叠画供定位。地图仅截取入口局部。图中是仿真真值，未接入真实设备。N417 加入限制带后无可行路线，未进入比较。<br>
相交按 0.994 × 0.616 m 机身矩形到半径 0.14 m 目标圆盘的有符号间隙 ≤ 0 判断。占道指目标中心进入机身坐标前后 −0.40 至 1.90 m、左右 ±0.84 m 的判定区。两项均按原始 0.5 ms 物理步计算。绘图坐标以 0.01 mm 存储，间隙读数四舍五入，播放可能跳帧，可逐步复核。没有接触反作用，未评估整程许可、停稳和返航。</footer>
<script>
const pairs=DATA_HERE,$=s=>document.getElementById(s),colors=['#265bb2','#12766d'];
let pair,z,target,idx,timer,started,base;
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
 const [[x0,y0],[x1,y1]]=pair.bounds,s=Math.min(570/(x1-x0+1.35),338/(y1-y0+1.35)),dx=285-(x0+x1)*s/2,dy=169+(y0+y1)*s/2;
 const [xs,ys]=z[i].pose,ink=colors[i];
 let h='<g transform="translate('+dx+' '+dy+') scale('+s+' '+(-s)+')">'+patch(0,0,...pair.size,'#f8fbfd');
 for(let j=0;j<30;j++){
  h+='<path d="M'+j/2+' 0V14 M0 '+j/2+'H14" stroke="#dce6ed" stroke-width="'+1/s+'"/>'
 }
 for(let [u,v,w,r] of pair.boxes)h+=patch(u,v,w-u,r-v,'#c9d3db');
 for(let [u,v,w,r] of pair.cells)h+=patch(u,v,w-u,r-v,i?'#a589b8':'#d0c0da');
 h+='<path d="M'+target[0][0]+' '+target[1][0]+' L'+target[0][2880]+' '+target[1][2880]+'" stroke="#b0681c" stroke-width=".018" stroke-dasharray=".05 .04"/>';
 let pts=[];for(let j=0;j<=28000;j+=40)pts.push(xs[j]+','+ys[j]);
 h+='<polyline points="'+pts.join(' ')+'" stroke="'+ink+'" stroke-width=".025" fill="none" opacity=".55"/>';
 h+='<g id="robot'+i+'"><rect x="-.497" y="-.308" width=".994" height=".616" fill="'+ink+'" fill-opacity=".89" stroke="#17334a" stroke-width=".016"/><path d="M-.26 0H.25 M.12 .13L.26 0 .12 -.13" stroke="white" stroke-width=".042" stroke-linecap="round" fill="none"/>';
 for(let u of [-.38,.23])for(let v of [-.30,.225])h+=patch(u,v,.15,.075,'#132938');
 h+='</g><circle id="circle'+i+'" r=".14" fill-opacity=".93" stroke="white" stroke-width=".016"/><path id="nose'+i+'" d="M.41 -.065L.482 0 .41 .065" fill="none" stroke="white" stroke-width=".022" stroke-linecap="round"/></g>';
 h+='<g transform="translate(16 309)"><rect x="-7" y="-7" width="'+(s/2+20)+'" height="32" fill="white" opacity=".92" rx="4"/><path d="M0 0V4H'+s/2+'V0" stroke="#37586e" stroke-width="1.5" fill="none"/><text x="0" y="19" fill="#395a6f" font-size="12">0.5 m</text></g>';
 $('map'+i).innerHTML=h
}
function go(j){
 idx=Math.max(0,Math.min(28000,j));$('slider').value=idx;$('clock').textContent=(idx/2).toFixed(1)+' ms';
 document.querySelectorAll('.bar i').forEach(e=>e.style.left=(100*idx/28001)+'%');
 const turn=pair.active.findIndex(([a,b])=>a<=idx&&idx<b),u=turn<0?-1:turn*2880+idx-pair.active[turn][0];
 $('which').textContent=turn<0?'目标未在场':turn?'返向横穿':'首次横穿';
 z.forEach(({pose,gap},i)=>{
  const [x,y,h]=pose.map(a=>a[idx]),deg=h*180/Math.PI,b=$('circle'+i),r=pair.arms[i];
  $('robot'+i).setAttribute('transform','translate('+x+' '+y+') rotate('+deg+')');
  $('nose'+i).setAttribute('transform',$('robot'+i).getAttribute('transform'));
  b.style.display=u<0?'none':'';
  let alarm=on(r.hit,idx);
  if(u>=0){b.setAttribute('cx',target[0][u]);b.setAttribute('cy',target[1][u]);b.setAttribute('fill',alarm?'#ce3019':'#df841c')}
  $('live'+i).innerHTML='<span>位置 ('+x.toFixed(3)+', '+y.toFixed(3)+') m　朝向 '+deg.toFixed(1)+'°</span><b class="'+(alarm?'warn':'')+'">'+(u<0?'间隙 —':(alarm?'相交 ':on(r.inside,idx)?'占道 ':'间隙 ')+gap[u].toFixed(2)+' mm')+'</b>'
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
function choose(p){
 halt();pair=p;$('site').value=p.site;$('kind').value=p.kind;
 z=p.arms.map(r=>({pose:r.pose.map(x=>decode(x,1e5)),gap:decode(r.gap,100)}));
 target=p.disk.map(x=>decode(x,1e5));
 $('grid').innerHTML=p.arms.map((r,i)=>'<article><div class="head"><div class="line"><h2>'+(i?'绕行路线':'原路线')+'</h2><span class="state '+(r.duration?'warn':'')+'">'+(r.duration?'有相交':'未相交')+'</span></div><div class="stats"><div>最小间隙 · mm<b>'+r.minimum.toFixed(2)+'</b></div><div>相交 · ms<b>'+r.duration+'</b></div><div>占道 · ms<b>'+r.occupied+'</b></div></div></div><svg id="map'+i+'" viewBox="0 0 570 338"></svg><div class="live line" id="live'+i+'"></div></article>').join('');
 $('bands').innerHTML='<span>任务时间</span><div class="axis">'+Array.from({length:8},(_,k)=>'<span>'+k*2+'s</span>').join('')+'</div>';
 $('jumps').textContent='';
 function jump(t,k){let b=document.createElement('button');b.textContent=t;b.disabled=k==null;b.onclick=()=>step(k);$('jumps').appendChild(b)}
 lane('目标在场',p.active,'#da952e');jump('起点',0);jump('首次出现',p.active[0][0]);jump('返向出现',p.active[1][0]);
 p.arms.forEach((r,i)=>{map(i);let n=i?'绕行':'原线';lane(n+' · 占道',r.inside,colors[i]);lane(n+' · 相交',r.hit,'#c1361d');jump(n+'最近',r.closest);if(r.hit.length)jump(n+'首交',r.hit[0][0])});
 go(p.arms[0].closest)
}
function animate(now){let k=base+Math.floor((now-started)*2*(+$('speed').value));go(k);if(idx===28000)halt();else timer=requestAnimationFrame(animate)}
$('play').onclick=()=>{if(timer){halt();return}base=idx===28000?0:idx;started=performance.now();timer=requestAnimationFrame(animate);$('play').textContent='暂停'};
$('speed').onchange=()=>{if(timer){base=idx;started=performance.now()}};
$('slider').oninput=e=>step(+e.target.value);$('next').onclick=()=>step(idx+1);$('prev').onclick=()=>step(idx-1);
for(let p of pairs.filter(p=>p.kind==='matched'))$('site').add(new Option(p.site+' · '+p.label,p.site));
$('site').onchange=$('kind').onchange=()=>choose(pairs.find(p=>p.site===$('site').value&&p.kind===$('kind').value));
const closest=f=>pairs.reduce((a,b)=>f(a)<f(b)?a:b);
$('worst').onclick=()=>choose(closest(p=>p.arms[1].minimum));
$('edge').onclick=()=>choose(closest(p=>Math.abs(p.arms[0].minimum)));
$('safe').onclick=()=>choose(pairs.find(p=>p.arms.every(r=>!r.duration)));
$('reset').onclick=()=>choose(pairs[0]);
$('counter').innerHTML='发生轮廓相交的配对数<br><b>'+pairs.filter(p=>p.arms[0].duration).length+' / 21　→　<em>'+pairs.filter(p=>p.arms[1].duration).length+' / 21</em></b>';
$('reset').click()
</script></body></html>"""
