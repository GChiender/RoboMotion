"""Reconstruct actual closest approach from each of the 160 archived plant windows."""
import csv,json,sys
from pathlib import Path
import numpy as np
from . import spacing
from s2r_rgb.inputs import require,sha
from s2r_mission.branch import read

def closest(fw,lat):
    if not np.isfinite([fw,lat]).all():raise ValueError('coordinates')
    if abs(fw)<.497 and abs(lat)<.308:
        if .497-abs(fw)<.308-abs(lat):return (np.copysign(.497,fw),lat)
        return (fw,np.copysign(.308,lat))
    return (np.clip(fw,-.497,.497),np.clip(lat,-.308,.308))

def matrix(src):
    config=json.loads((src/'近距/设计.json').read_text())
    rows=read(src/'预警/分支.csv')
    result=[]
    for row in rows:
        s=row['site']
        c=config['scenario'][s]|config['entries'][s]|dict(distance=config['distances'][s])
        f=src/'预警'/row['file']
        require(sha(f)==row['sha'],'trace')
        with np.load(f) as data:q=data['pose']
        visible,_,_,gaps,x,y=spacing.inspect(c,q)
        i=int(gaps.argmin())
        g=float(gaps[i]*1000)
        u,v=closest(x[i],y[i])
        require(abs(g-float(row['gap_mm']))<1e-8 and visible[i] and
            abs(np.hypot(x[i]-u,y[i]-v)-.14-g*.001)<1e-10,'closest gap')
        result.append([s,row['arm'],int(row['lead_ms']),round(g,3),i*.5-c['start'],
                     *[round(float(a)*1000,3) for a in [x[i],y[i],u,v]]])
    require([a[:2] for a in result]==[[f'N{s}',arm] for s in range(411,419) for arm in ('prior','sector') for _ in range(10)]
         and all((r[2]<0 if i%10==0 else r[2]==(i%10-1)*80) for i,r in enumerate(result)),'grid')
    return result

def render(src):
    return HTML.replace('__RUNS__',json.dumps(matrix(src),separators=(',',':')))

HTML="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>近距横穿 · 提前量与几何间隙</title>
<style>
*{box-sizing:border-box} body{background:#f3f6f6;color:#132c38;font:15px/1.55 system-ui,sans-serif;margin:0}main{max-width:1270px;margin:auto;padding:34px 24px}
h1{font-size:27px;margin:7px 0}h2{font-size:18px;margin:0 0 9px}.kicker{color:#0e6963;font:bold 13px monospace;letter-spacing:.08em}
p{margin:5px 0 13px;color:#47606c}section,aside{min-width:0;background:white;padding:18px;border:1px solid #d6e2e4;border-radius:12px}
article{display:grid;grid-template-columns:minmax(0,1fr) 321px;gap:14px;align-items:start}
.in{overflow-x:auto;padding:2px}table{border-spacing:4px 3px;width:100%;white-space:nowrap;font-size:13px;text-align:center}
th{font-weight:550;color:#44606d}td{padding:0;min-width:51px}td button{height:31px;width:100%;border:none;border-radius:4px;color:#124945;cursor:pointer;font:13px ui-monospace,monospace;font-variant-numeric:tabular-nums;padding:1px}
b{font-weight:650}button[aria-pressed=true],button:focus-visible{outline:2px solid #102739;outline-offset:1px}tbody tr:nth-child(even) td,tbody tr:nth-child(even) th{padding-bottom:4px}
.bad{background:#ffe1d4;color:#912b0b}.good{background:#d4eee6}.pale{background:#eaf5f2}.warn{color:#a13b18}
strong{font-size:28px;line-height:1.2;display:block;margin:7px 0 13px}svg{width:100%;background:#f5f8f8;border-radius:10px}
dl{display:grid;grid-template-columns:auto auto;gap:6px;margin:12px 0 18px}dt{color:#526b77}dd{text-align:right;font-variant-numeric:tabular-nums;margin:0}
.note{font-size:13px;line-height:1.7;margin-bottom:0}aside{position:sticky;top:8px}footer{margin-top:16px;color:#486270;font-size:14px}
@media(max-width:1000px){article{grid-template-columns:100%}aside{position:static;display:grid;grid-template-columns:1fr 1fr;gap:14px}main{padding:18px 12px}section,aside{padding:12px}}
@media(max-width:570px){aside{display:block}h1{font-size:22px}table{font-size:12px}th:nth-child(1){position:sticky;left:0;background:white}}
</style><main><div class=kicker>P30W-C0-HW0D3　/　MUJOCO　/　近距横穿</div>
<h1>提前多久制动，轮廓才能错开？</h1>
<p>8 条路线 · 2 个入口方案 · 160 次短窗。目标沿同一条世界路径两次横穿，比较整段最小间隙。</p>
<article><section>
<h2>选择格子查看最近位置</h2>
<p class=note>表头是相对目标出现的提前量，单位 ms。原时序沿用实际仿真许可，0 表示目标刚出现就撤销。格内单位 mm，橙色负值表示轮廓相交。</p>
<div class=in><table><thead><tr><th>布局</th><th>入口</th><th>原时序</th><th>0</th><th>80</th><th>160</th><th>240</th><th>320</th><th>400</th><th>480</th><th>560</th><th>640</th></tr></thead><tbody id=grid></tbody></table></div>
<p class=note>限速组把入口平移请求限制为 0.10 m/s，并在前方扩展模拟测距。这里只调整撤销时刻，沿用原指令回零斜率。位置、朝向和轨迹由仿真积分得到。</p>
</section>
<aside aria-live=polite><div><h2 id=title></h2><strong id=value></strong>
<svg viewBox="-720 -640 1910 1280" role=img aria-label="俯视机身与虚拟圆盘最近位置">
<rect x="-497" y="-308" width="994" height="616" fill="#dce6eb" stroke="#365870" stroke-width="9"/>
<path d="M-90 0H210L130 -70M210 0L130 70" stroke="#365870" stroke-width="20" fill="none"/>
<text x="-380" y="-132" font-size="90" fill="#365870">机身</text>
<circle id=disc r="140" stroke-width="8" fill-opacity=".45"/><line id=line stroke="#122935" stroke-width="9" stroke-dasharray="24 16"/>
<circle id=point r="21" fill="#122935"/><path d="M-490 480H-290 M-490 450V510 M-290 450V510" stroke="#56717b" stroke-width="8"/>
<text x="-245" y="508" font-size="82" fill="#56717b">200 mm</text></svg></div><div><dl id=detail></dl>
<p class=note>俯视图中箭头指向机头。黑点为离圆心最近的机身边界点。矩形 994 × 616 mm，圆盘半径 140 mm。按 0.5 ms 找最小值，图上只显示该时刻。</p></div></aside>
</article><footer>这里只检验几何条件，碰撞不会产生反作用力。提前制动使用已知未来时间，真实系统不能凭这些数值提前知道障碍出现。正数表示模型中尚有空隙，不能作为实机安全距离。</footer>
</main>
<script>
const rows=__RUNS__,id=x=>document.getElementById(x),buttons=[];
let active=-1;
function choose(index){
 if(active>=0)buttons[active].setAttribute('aria-pressed','false');
 active=index;buttons[index].setAttribute('aria-pressed','true');
 const [site,arm,lead,g,t,x,y,u,v]=rows[index],bad=g<=0;
 id('title').textContent=site+'  ·  '+(arm==='prior'?'原版':'限速');
 id('value').className=bad?'warn':'';
 id('value').textContent=(bad?'相交 ':'间隙 ')+Math.abs(g).toFixed(2)+' mm';
 const color=bad?'#cf501f':'#138b75';
 function set(k,r){Object.entries(r).forEach(([a,b])=>id(k).setAttribute(a,b))}
 set('disc',{cx:x,cy:-y,fill:color,stroke:color});set('line',{x1:x,y1:-y,x2:u,y2:-v});set('point',{cx:u,cy:-v});
 const entries=[['撤销许可',lead<0?'出现后 '+(-lead)+' ms':lead?'提前 '+lead+' ms':'出现当拍'],['最近时刻','出现后 '+t+' ms'],['圆心前向',x.toFixed(1)+' mm'],['圆心左向',y.toFixed(1)+' mm']];
 id('detail').innerHTML=entries.map(([a,b])=>'<dt>'+a+'</dt><dd>'+b+'</dd>').join('')
}
rows.forEach(([s,arm,lead,g],i)=>{
 if(i%10===0){const r=id('grid').insertRow();r.innerHTML='<th>'+s+'</th><th>'+(arm==='prior'?'原版':'限速')+'</th>'}
 const btn=document.createElement('button');btn.className=g<=0?'bad':g<30?'pale':'good';
 btn.textContent=g.toFixed(1);btn.setAttribute('aria-pressed','false');btn.onclick=()=>choose(i);
 id('grid').lastElementChild.insertCell().appendChild(btn);buttons.push(btn)
});
choose(110)
</script></html>"""
if __name__=='__main__':
    with Path(sys.argv[2]).open('x',encoding='utf-8') as fp:fp.write(render(Path(sys.argv[1])))
