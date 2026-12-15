"""Static paired replay of the frozen watch/control cohort, using three CSVs only."""
from pathlib import Path
import csv,json,math

KINDS=('early','late','after','wall','clear','jitter','open','delayed','reopen')
SITES=tuple('N41'+str(k) for k in range(1,9))
METRICS=('target entry_ms high_ms overlap_ms hold_ms holds gap_mm closest_ms strict signed clean passed '
         'still500 first_ms release_ms review_ms end_ms horizon_ms truncated unneeded '
         'masked_permit_after260_ms post_review_nonzero').split()

def check(v,msg):
    if not v:raise ValueError(msg)

def number(v):
    if v=='':return None
    n=float(v)
    check(math.isfinite(n),'nonfinite')
    return int(n) if n.is_integer() else n

def pack(r,i):
    check(int(r['t'])==i*20,'clock')
    bits=[int(r[k]) for k in ('graph','enabled','blocked','stopped','free')]
    high,low=bits[:2]
    check(set(bits)<={0,1} and low<=high,'authority')
    m,g,e=(number(r[k])for k in ('inside_ms','graph_overlap_ms','overlap_ms'))
    check(0<=m<=20 and m%.5==0 and (g,e)==(m*high,m*low),'overlap')
    peak,spin,cmd,age=(number(r[k])for k in ('peak','spin','cmd','age'))
    check(min(peak,spin,cmd,age)>=0,'units')
    bits.extend([int(peak<=.01 and spin<=.05 and not low and not cmd),int(cmd!=0)])
    return [sum(v<<j for j,v in enumerate(bits)),int(m*2),round(peak*100000),round(spin*100000),round(age*10)]

def still(ticks,entry):
    if entry is None or entry<500:return False
    left,right=int(entry//20)-25,math.ceil(entry/20)
    return right<=len(ticks) and all(v[0]&32 for v in ticks[left:right])

def read(root,k):
    with (root/(k+'.csv')).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)

def collect(folder):
    root=folder/'核验'
    key=lambda r:(r['site'],r['kind'],r['branch'])
    get={}
    for r in read(root,'任务'):
        k=key(r)
        check(k not in get and k[0] in SITES and k[1] in KINDS,'unexpected task')
        get[k]=dict(reason=r['reason'],trace=r['trace'],provider=r['provider'],z=[],
                    **{n:number(r[n]) for n in METRICS})
    check(len(get)==144,'expected 144 tasks')
    for r in read(root,'时序'):
        k=key(r)
        check(k in get,'unknown task')
        z=get[k]['z']
        z.append(pack(r,len(z)))
    for r in get.values():
        z=r['z']
        check(z and len(z)*20==r['horizon_ms'],'window length')
        check(sum(v[1] for v in z if v[0]&1)==2*r['high_ms'] and
              sum(v[1] for v in z if v[0]&2)==2*r['overlap_ms'],'totals')
        check(still(z,r['entry_ms'])==r['still500'],'pre-entry')
        check(r['passed']==bool(r['clean'] and not r['truncated'] and not r['masked_permit_after260_ms']
              and (not r['target'] or r['still500'])),'pass label')
    pairs={}
    for r in read(root,'配对'):
        s,k=r['site'],r['kind']
        check((s,k) not in pairs and s in SITES and k in KINDS,'pair')
        fresh=k in KINDS[-2:]
        check(r['schedule']==('new' if fresh else 'known'),'clock label')
        a=get[s,k,'control' if fresh else 'prior'];b=get[s,k,'watch']
        for prefix,t in [('old',a),('new',b)]:
            check(t['trace']==r[prefix] and t['passed']==number(r[prefix+'_ok']) and
                  t['overlap_ms']==number(r[prefix+'_ms']) and (t['gap_mm']==number(r[prefix+'_gap']) or (t['truncated'] and not r[prefix+'_gap'])) and
                  t['target']==number(r['target']) and t['provider']==a['provider'],'conflicting receipts')
        delta=number(r['delta_ms'])
        check(delta==(b['end_ms']-a['end_ms'] if a['strict'] and b['strict'] else None),'cost')
        pairs[s,k]=dict(site=s,kind=k,delta=delta,old=a,new=b)
    check(len(pairs)==72,'incomplete cohort')
    return [pairs[s,k] for k in KINDS for s in SITES]

def render(folder:Path)->str:
    data=json.dumps(collect(folder),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    return HTML.replace('DATA_HERE',data.replace('<',r'\u003c'))

HTML=r"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline';script-src 'unsafe-inline'">
<title>P30W · 候位观察复盘</title>
<style>
*{box-sizing:border-box}body{background:#eef2f5;color:#162a3d;font:14px/1.55 system-ui,sans-serif;margin:auto;padding:20px;max-width:1330px;font-variant-numeric:tabular-nums}
header,.line,.cards,nav{display:flex;align-items:center;flex-wrap:wrap;gap:8px}header,.line{justify-content:space-between}
h1,h2,p{margin:0}h1{font-size:25px}h2{font-size:17px}p,small{color:#4e6578}small{font-size:12px}
header b{letter-spacing:1px;color:#08685e}.cards{margin:15px 0}.cards div,article{background:white;border:1px solid #dbe4eb;border-radius:13px;padding:15px}
.cards div{flex:auto;padding:10px 16px}.cards strong{font-size:21px;display:block}
main{display:grid;grid-template-columns:2fr 3fr;gap:12px}article{min-width:0}button{appearance:none;color:#193956;border:1px solid #cfdae1;border-radius:6px;background:white;font:inherit;font-size:13px;padding:5px 9px;cursor:pointer}button:hover{box-shadow:0 0 0 2px #2070ab}button:disabled{opacity:.5}
#grid{display:grid;grid-template-columns:87px repeat(8,1fr);gap:4px;align-items:center;font-size:12px;text-align:center;margin:10px 0}
#grid button{padding:10px 0;border:none;font-size:12px}#grid button[aria-pressed=true]{outline:2px solid #13293d;outline-offset:1px;font-weight:bold}
.red{background:#fce0db;color:#8e2413}.yellow{background:#fcebc8;color:#754800}.green{background:#d7f3ec;color:#085649}.grey{background:#edf1f5}.purple{background:#e6def6;color:#472482}
#legend{margin-bottom:16px}nav{margin:10px 0}
#bands{margin:10px 0}.track{display:grid;grid-template-columns:64px 1fr;align-items:center;font-size:12px}
.bar{height:13px;background:#ebf0f4;position:relative;cursor:crosshair}.bar b,.bar i{position:absolute;top:0;bottom:0}.bar i{width:1px;background:#112232}
.now{font-size:12px;color:#304b62;padding:5px 0}.branch{margin-top:8px;padding-top:6px;border-top:1px solid #dae5eb}
input{flex:1;min-width:80px;accent-color:#126e67}
table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}th,td{padding:4px 1px;border-bottom:1px solid #e7edf1;text-align:right}th:first-child,td:first-child{text-align:left}
#cost{color:#0a685a;font-weight:bold}details{margin-top:12px;overflow-wrap:anywhere}summary{cursor:pointer}
@media(max-width:1050px){main{display:block}article{margin-bottom:10px}#detail{display:flex;flex-direction:column}main{display:flex;flex-direction:column}#detail{order:-1}}
@media(max-width:540px){body{padding:8px}article{padding:10px}#grid{grid-template-columns:68px repeat(8,1fr);gap:3px;font-size:10px}#grid button{font-size:10px}.cards div{padding:6px 10px}.cards strong{font-size:17px}}
</style></head><body>
<header><div><b>P30W　/　巡检仿真　·　72 对</b><h1>目标占道时，哪一层还在放行？</h1></div><p>基线 → 候位观察　·　同一布局与事件脚本配对</p></header>
<section class="cards" id="cards"></section>
<p id="joint" style="margin-bottom:12px"></p><main><article><div class="line"><h2>逐例检查</h2><small>选择任一格查看两条时间轴</small></div><div id="grid"></div>
<p id="legend">每格显示候位结果。紫色优先标出超时或漂移。红色表示执行许可与占道重叠，黄色表示仅上层重叠。绿色表示两层都无重叠且综合通过。其余列为复核。</p>
<h2>读图口径</h2>
<p>上层许可来自任务图，执行许可还要经过底层检查。执行许可代表允许动作，实际速度和非零指令另看游标。橙色和红色条纹标出重叠的采样窗。</p><br>
<p>每格时序为 20 ms，按 0.5 ms 子步累计占道。仅有部分占道的窗口也整格着色。入区前连续 500 ms 内，逐窗平移峰值 ≤ 0.01 m/s、转速 ≤ 0.05 rad/s，且执行许可关闭、指令为零才计停稳。无目标不计。</p><br>
<p>候位在起点观察至少 3 秒，连续清场 2 秒才释放。综合通过还要求任务和停车等检查合格。仅上层重叠仍可能综合通过。时间轴只覆盖局部窗口，完整任务用时另列。</p><br>
<p>离线仿真，后两行为原布局的新时刻对照。重复布局不能证明新场地表现。未接入实机，不能据此放行。</p>
<details><summary>配对记录标识</summary><div id="hash"></div></details>
</article>
<article id="detail"><div class="line"><h2 id="title"></h2><small id="identity"></small></div>
<nav id="picks"></nav><div id="bands"></div>
<div class="line"><button id="prev">−20</button><input type="range" min="0" id="slider" aria-label="同步游标"><button id="next">+20</button><b id="clock"></b></div>
<nav id="jumps"></nav><div id="cost"></div>
<table><thead><tr><th>指标</th><th>基线</th><th>候位观察</th></tr></thead><tbody id="metrics"></tbody></table>
<small>游标按双支路各自窗口起点计时。灰黑区无记录。清场代价取两边严格完成时的完整用时差，含后续路线变化。未完成时不计算差值。</small>
</article></main>
<script>
const pairs=DATA_HERE;
const $=id=>document.getElementById(id),kinds={early:'提前遮挡',late:'临近遮挡',after:'恢复后再穿',wall:'遮挡无目标',clear:'空场',jitter:'随机遮挡',open:'随机无挡',delayed:'延后横穿',reopen:'重开再穿'};
const label={complete:'完成',hold_timeout:'等待超时',action_timeout:'动作超时',drift_rotation:'旋转漂移'};
const num=n=>n==null?'—':String(Math.round(n*100)/100),yes=n=>n?'是':'否', sides=['old','new'];
const count=(f,k)=>pairs.filter(p=>f(p[k])).length;
for(const [t,f] of [['上层许可占道',r=>r.high_ms],['执行许可占道',r=>r.overlap_ms],['入区前停稳 / '+count(r=>r.target,'new'),r=>r.target&&r.still500],['超时',r=>r.reason.endsWith('timeout')],['严格完成',r=>r.strict],['执行层综合通过',r=>r.passed],['联合通过',r=>r.passed&&!r.high_ms]]){
 $('cards').innerHTML+='<div>'+t+'<strong>'+sides.map(k=>count(f,k)).join(' → ')+'</strong></div>'
}
const both=r=>r.passed&&!r.high_ms;
$('joint').textContent='候位观察 · 执行层通过的 '+count(r=>r.passed,'new')+' 例中仍有 '+count(r=>r.passed&&r.high_ms,'new')+' 例上层授权占道。两层均无重叠且通过的共 '+count(both,'new')+'/72，横穿 '+count(r=>r.target&&both(r),'new')+'/'+count(r=>r.target,'new')+'。N414 重开再穿基线因旋转漂移截断，单列复核。';
let selected,idx,limit;
function btn(id,title,click){let b=document.createElement('button');b.textContent=title;b.onclick=click;$(id).append(b);return b}
$('grid').innerHTML='<b>场景</b>'+pairs.slice(0,8).map(p=>'<b>'+p.site.slice(1)+'</b>').join('');
pairs.forEach((p,i)=>{
 if(!(i%8)){let b=document.createElement('span');b.textContent=kinds[p.kind];$('grid').append(b)}
 let r=p.new,[t,c]=!r.strict?[r.reason.endsWith('timeout')?'超时':'漂移','purple']:r.overlap_ms?['执行','red']:r.high_ms?['上层','yellow']:r.passed?['通过','green']:['复核','grey'];
 let b=btn('grid',t,()=>choose(i));b.className=c;b.title=p.site+' '+kinds[p.kind]+' '+label[r.reason]+' · 执行重叠 '+r.overlap_ms+' ms';
});
for(let [n,f] of [['仅上层',p=>p.site==='N415'&&p.kind==='late'],['仍有执行',p=>p.new.overlap_ms>0],['空场代价',p=>p.kind==='clear'&&p.delta!=null],['超时',p=>p.new.reason.endsWith('timeout')],['截断',p=>p.old.truncated]]){
 let i=pairs.findIndex(f);if(i>=0)btn('picks',n,()=>choose(i))
}
function go(v){
 idx=Math.max(0,Math.min(limit,v));$('slider').value=idx;$('clock').textContent=idx*20+' ms';
 document.querySelectorAll('.bar i').forEach(e=>e.style.left=100*idx/(limit+1)+'%');
 sides.forEach(k=>{let z=selected[k].z[idx];$(k).textContent=z?'占道 '+z[1]/2+' ms　上层 '+yes(z[0]&1)+'　执行 '+yes(z[0]&2)+'　非零指令 '+yes(z[0]&64)+'　平移 '+z[2]/1e5+' m/s　转速 '+z[3]/1e5+' rad/s':'此处无记录'})
}
function lane(title,r,color){
 let h='<div class="track">'+title+'<div class="bar">',prev='',start=0;
 for(let i=0;i<=limit+1;i++){
  let c=i>limit?'':i>=r.z.length?'#51606d':color(...r.z[i]);
  if(c!==prev){
   if(prev)h+='<b style="left:'+100*start/(limit+1)+'%;width:'+100*(i-start)/(limit+1)+'%;background:'+prev+'"></b>';
   prev=c;start=i
  }
 }
 return h+'<i></i></div></div>'
}
function choose(i){
 let p=selected=pairs[i],a=p.old,b=p.new;
 document.querySelectorAll('#grid button').forEach((e,j)=>e.setAttribute('aria-pressed',i===j));
 $('title').textContent=p.site+' · '+kinds[p.kind];$('identity').textContent=b.provider+' / '+(i>=56?'新时刻对照':'原时刻对照');
 limit=Math.max(a.z.length,b.z.length)-1;$('slider').max=limit;$('jumps').textContent='';
 $('bands').innerHTML=sides.map(k=>{
  let r=p[k],n=k==='old'?'基线':'候位';
  let first=r.z.findIndex(z=>z[1]&&(z[0]&1));
  if(r.entry_ms!=null)btn('jumps',n+'入区',()=>go(Math.floor(r.entry_ms/20)));
  if(first>=0)btn('jumps',n+'首次重叠',()=>go(first));
  return '<div class="line branch"><strong>'+n+' · '+label[r.reason]+(r.truncated?' · 截断':'')+'</strong><small>0 — '+r.horizon_ms+' ms</small></div><div class="now" id="'+k+'"></div>'+
   lane('目标占道',r,(f,m)=>m?'#484262':'')+
   lane('上层许可',r,(f,m)=>f&1?m?'#db8210':'#6c8aa6':'')+
   lane('执行许可',r,(f,m)=>f&2?m?'#cd331c':'#285884':'')+
   lane('停稳条件',r,f=>f&32?'#1d907c':'')
 }).join('');
 document.querySelectorAll('.bar').forEach(e=>e.onclick=ev=>go(Math.floor((ev.clientX-e.getBoundingClientRect().left)*(limit+1)/e.clientWidth)));
 $('metrics').innerHTML=[['上层重叠 · ms',r=>r.high_ms],['执行重叠 · ms',r=>r.overlap_ms],['首次入区 · ms',r=>num(r.entry_ms)],['提前 500 ms 停稳',r=>r.target?yes(r.still500):'—'],['首次执行许可 · ms',r=>num(r.first_ms)],['最近间隙 · mm',r=>r.truncated?'截断':num(r.gap_mm)],['等待 · ms',r=>num(r.hold_ms)],['完整任务计时 · s',r=>r.end_ms==null?'—':num(r.end_ms/1000)],['严格 / 执行层 / 联合',r=>yes(r.strict)+' / '+yes(r.passed)+' / '+yes(both(r))]].map(([t,f])=>'<tr><td>'+t+'</td><td>'+f(a)+'</td><td>'+f(b)+'</td></tr>').join('');
 $('cost').textContent='候位用时差　'+(p.delta==null?'不可比':(p.delta>0?'+':'')+num(p.delta/1000)+' s');
 $('hash').textContent='基线 '+a.trace+'　候位 '+b.trace;
 go(Math.floor((b.entry_ms??b.first_ms??0)/20))
}
$('slider').oninput=e=>go(+e.target.value);$('prev').onclick=()=>go(idx-1);$('next').onclick=()=>go(idx+1);
choose(12);
</script></body></html>"""
