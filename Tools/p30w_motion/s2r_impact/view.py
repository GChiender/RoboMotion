"""Portable offline comparison of measured simulation clearances and command traces."""
import csv
import json
import math
from pathlib import Path

FIELDS = ('t', 'occupied', 'permit', 'overlap_ms', 'gap_mm', 'request', 'cmd', 'speed')
METRICS = ('start_ms appearance_ms entry_ms range_ms rgb_ms deny_ms delay_ms zero_ms stable_ms '
           'after_deny_ms overlap_ms coarse_ms episodes missed restarts resume_ms empty_stop gap_mm '
           'closest_ms center_mm corner_mm post_corner_mm tilt_deg signed strict clean end_ms home_mm').split()


def ensure(value, msg):
    if not value:
        raise ValueError(msg)


def validate(row, ticks):
    ensure([x[0] for x in ticks] == list(range(int(row['start_ms']), int(row['start_ms']) + 5200, 20)),
           '20 ms event clock')
    for tick in ticks:
        ensure(all(v is not None and math.isfinite(v) for j, v in enumerate(tick) if j != 4)
               and (tick[4] is None or math.isfinite(tick[4])), 'invalid series')
        ensure(tick[1] in (0, 1) and tick[2] in (0, 1) and 0 <= tick[3] <= 20*tick[2]
               and tick[3] % .5 == 0, 'permit clock')
    ensure(sum(x[3] for x in ticks) == row['overlap_ms'] and
           20 * sum(x[1]*x[2] for x in ticks) == row['coarse_ms'], 'overlap')
    if row['entry_ms'] is not None and row['deny_ms'] is not None:
        ensure(row['deny_ms'] - row['entry_ms'] == row['delay_ms'], 'first entry')
    if row['clean']:
        ensure(not row['overlap_ms'] and (row['gap_mm'] is None or row['gap_mm'] > 0)
               and row['strict'] and not row['empty_stop'] and not row['missed'], 'verdict')
    return len(ticks)


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as fp:
        yield from csv.DictReader(fp)


def key(r):
    return tuple(r[k] for k in ('site', 'kind', 'version', 'arm'))


def expected(preview):
    for i in range(411,419):
        for kind in ('sudden', 'lead', 'fringe', 'empty'):
            site = 'N' + str(i)
            cross = kind in ('sudden', 'lead')
            for arm in ('prior', 'wide', 'slow') + (('mid', 'creep') if cross else ()):
                yield site, kind, 'sr9', arm
            if not preview:
                yield site, kind, 'extra', 'sector'
                if cross:
                    for model in ('a54', 'm57'):
                        for arm in ('wide', 'slow'):
                            yield site, kind, model, arm
        if not preview:
            for arm in ('prior', 'wide', 'slow', 'sector'):
                yield site, 'near', 'extra', arm


def dataset(path, preview=False):
    required = set(expected(preview))
    runs = {}
    for row in read(path/'任务.csv'):
        k = key(row)
        ensure(k in required, 'duplicate or unexpected job')
        required.remove(k)
        ensure(row['physics'] == ('sr9' if k[2] == 'extra' else k[2]), 'physics')
        item = {field: row[field] for field in ('site', 'kind', 'version', 'arm', 'physics', 'provider', 'cause')}
        item.update({field: float(row[field]) if row[field] else None for field in METRICS}, ticks=[])
        runs[k] = item
    ensure(not required, 'missing jobs')
    for row in read(path/'时序.csv'):
        k = key(row)
        ensure(k in runs, 'unmatched tick')
        tick = [None if not row[f] else float(row[f]) for f in FIELDS]
        ensure(tick[0] - runs[k]['start_ms'] == int(row['elapsed_ms']), 'clock origin')
        runs[k]['ticks'].append(tick)
    for item in runs.values():
        validate(item, item['ticks'])
        item['ticks'] = [[int(t), int(o), int(p), overlap, None if gap is None else round(gap, 4),
                          round(req, 5), round(cmd, 5), round(speed, 5)]
                         for t,o,p,overlap,gap,req,cmd,speed in item['ticks']]
    return list(runs.values())


def render(root):
    return page(dataset(Path(root)/'核验'))


def page(runs):
    raw = json.dumps(runs, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    return HTML.replace('__DATA__', raw)



HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>P30W · 横穿与制动复盘</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f4;color:#173232;font:15px/1.58 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1220px;margin:auto;padding:0 28px 40px}header{padding:24px 0 20px;border-bottom:1px solid #ccd7d2}
.flex,.pick,.nav,.tags{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.flex{justify-content:space-between}
small,.small{font-size:13px;color:#506465}h1,h2,p{margin:0}h1{font-size:29px;letter-spacing:-.6px;font-weight:680}
h2{font-size:18px}strong,b{font-weight:660}em{font-style:normal;color:#087863}i{display:inline-block;width:10px;height:10px;border-radius:3px;margin:0 5px 0 0}
code,.marker{font:600 12px/1.6 ui-monospace,monospace;letter-spacing:.6px;color:#087863}
section{margin:14px 0;padding:20px;background:white;border:1px solid #d6dfdb;border-radius:13px}
.bad{color:#a03520}.good{color:#00614d}.tag{background:#e5f3ee;padding:4px 10px;border-radius:6px;font-size:13px}.tag.bad{background:#ffede4}
button,select{font:inherit;font-size:14px;cursor:pointer;color:inherit;padding:7px 10px;background:white;border:1px solid #c1cdca;border-radius:7px}
button:hover,button:focus-visible,select:hover{border-color:#087863;background:#edf8f3}button:disabled{opacity:.5;cursor:default}
select{display:block;width:100%;margin-top:4px;font-size:15px;font-weight:560}label{font-size:13px;color:#506465;min-width:0}
.pick{display:grid;grid-template-columns:1fr 1.35fr 1.2fr 1.7fr;margin-top:17px;gap:14px}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);margin:20px 0 0;gap:10px}
.metric{border-left:3px solid #cfddd7;padding:0 13px}.metric.bad{border-color:#d26440}.metric b{display:block;font-size:27px;line-height:1.55}
.metric span{font-size:13px;font-weight:450;margin-left:3px}.sub{color:#506465;font-size:13px}
#badge{font-size:14px}.legend{font-size:13px;display:flex;gap:12px;flex-wrap:wrap}
svg{display:block;overflow:visible;width:100%;touch-action:pan-y;font:12px system-ui,sans-serif}
#probe{border-top:1px solid #e2e8e4;padding-top:10px;display:flex;align-items:center;gap:5px 18px;flex-wrap:wrap;font-size:14px}
input{min-width:50px;flex:1;accent-color:#087863;width:100%}.nav{margin-top:12px;gap:6px}
.nav button{padding:5px 9px;font-size:13px}#clock{min-width:80px;text-align:right;font-weight:650}
.wrap{overflow:auto;margin:12px -4px 6px}table{border-collapse:collapse;width:100%;font-size:14px;text-align:right;white-space:nowrap}
th,td{padding:8px;border-bottom:1px solid #e3e9e6}th{font-size:13px;font-weight:500;color:#506465;background:#f5f8f6}
th:first-child,td:first-child{text-align:left}tr.active{background:#e1f2ea}tr button{border:0;background:transparent;padding:4px;color:#005f55;font-weight:620}
#note{margin:14px 0 0;border-top:1px solid #e3e9e6;padding-top:12px}footer{padding:5px 2px}
@media(max-width:760px){#total{font-size:13px}#summary{font-size:12px}main{padding:0 12px 24px}header{padding:18px 0 14px}h1{font-size:24px}section{padding:13px}
.pick,.metrics{grid-template-columns:repeat(2,minmax(0,1fr));gap:12px 8px}.metric{padding:0 7px}.metric b{font-size:22px}.sub,small{font-size:12px}
#probe{font-size:13px}.legend{gap:7px}select{padding:6px;font-size:14px}#plot{margin:0 -5px;width:calc(100% + 10px)}}
</style></head><body><main>
<header class="flex"><div><div class="marker">P30W-C0-HW0D3 &nbsp; / &nbsp; MUJOCO</div><h1>横穿与制动复盘</h1></div>
<div><strong id="total"></strong><div class="small" id="summary"></div></div></header>
<div class="pick">
<label>站点布局<select id="site"></select></label><label>事件<select id="kind"></select></label>
<label>轮地参数<select id="physics"></select></label><label>入口分支<select id="arm"></select></label></div>
<div class="nav"><small>快速复核</small><button id="risk">下一个几何冲突</button><button id="falseStop">下一个误停</button><button id="fine">下一个整拍偏差</button></div>
<section><div class="flex"><div class="tags"><h2 id="title"></h2><span id="badge"></span></div><div id="state" class="tags"></div></div>
<div class="metrics" id="metrics"></div><div id="note" class="small"></div></section>
<section>
<div class="flex"><h2>制动时序</h2><div class="legend">
<span><i style="background:#7b8996"></i>请求</span><span><i style="background:#4065c6"></i>下发</span>
<span><i style="background:#087863"></i>机身速度</span><span><i style="background:#964da0"></i>间隙</span>
<span><i style="background:#c44821"></i>占道仍许可</span></div></div>
<svg id="plot" role="img" aria-label="上方为平移速度，中间为几何间隙，下方为占道和许可，横轴为仿真时间"></svg>
<div id="probe"></div>
<div class="nav"><button id="back" aria-label="上一拍">−20</button><input id="bar" type="range" min="0" max="259" value="0" aria-label="20 毫秒决策拍">
<button id="next" aria-label="下一拍">+20</button><span id="clock"></span></div>
<div class="nav" id="jumps"></div>
<p class="small" style="margin-top:12px">曲线取每 20 ms 决策拍，跳转定位到事件所在拍。入区、最近间隙和许可重叠按 0.5 ms 积分步统计。整拍估计只检查每拍起点，可能漏掉两次决策之间的占道。图中橙红色标出发生重叠的决策拍。负滞后表示提前撤销。空白段没有可见目标。</p>
</section>
<section><div class="flex"><h2 id="tableTitle"></h2><small>点选分支切换曲线，表格可横向滚动</small></div>
<div class="wrap"><table><thead><tr><th>分支</th><th>轮地</th><th>滞后 ms</th><th>重叠 ms</th><th>间隙 mm</th><th>停稳耗时 ms</th><th>边角偏移 mm</th><th>任务 s</th><th>综合</th></tr></thead><tbody id="compare"></tbody></table></div>
<p class="small">停稳耗时从撤销许可起算。边角偏移取入区后 2 秒内四角相对初始位置的最大位移。综合检查还涵盖漏检、停稳、恢复、误停和轮廓冲突。横线表示缺测或不适用。</p></section>
<footer class="small">8 张既有布局重复测试。SR9 为原参数，m57 与 a54 为历史记录筛选的轮地候选。侧向观察范围从 0.84 m 扩至 1.10 m，分区方案只在前向至少 0.64 m 时扩大。限速仅作用于距起点 0.40 m 内的平移目标。模拟机身按 0.994 m × 0.616 m 矩形、目标按半径 0.14 m 圆盘计算间隙。轮廓相交无接触反作用。离线脚本提案与合成感知，未验证实机安全。</footer>
</main><script>
'use strict';
const runs=__DATA__,id=s=>document.getElementById(s), names={
site:{},kind:{sudden:'突然横穿',lead:'提前可见',fringe:'边缘经过',empty:'无目标',near:'近距横穿'},
physics:{sr9:'SR9 原参数',m57:'m57 候选',a54:'a54 候选'},
arm:{prior:'原版',wide:'扩大观察',mid:'扩大 · 0.15 m/s',slow:'扩大 · 0.10 m/s',creep:'扩大 · 0.06 m/s',sector:'分区 · 0.10 m/s'}};
const dims=Object.keys(names), F=(x,n=1)=>x==null?'—':x.toFixed(n), bad=(r)=>r.gap_mm!=null&&r.gap_mm<=0;
const reasons=r=>[r.overlap_ms>0?'许可重叠':'',bad(r)?'几何冲突':'',r.empty_stop?'误停':'',r.missed?'漏检':'',!r.strict?'任务未完成':'',r.episodes&&r.stable_ms==null?'未停稳':''].filter(Boolean);
const count=f=>runs.filter(f).length, label=(d,v)=>names[d][v]||v;
let selected=runs.find(bad)||runs[0], current=0, xPos, left=44, right=0;
id('total').textContent='离线仿真  ·  '+runs.length+' 次运行  ·  '+count(r=>r.strict)+' 次完成  ·  '+count(r=>r.clean)+' 次综合通过';
id('summary').textContent='许可重叠 '+count(r=>r.overlap_ms>0)+' 次　几何冲突 '+count(bad)+' 次　误停 '+count(r=>r.empty_stop)+' 次';
function choose(row){
 selected=row;
 let pool=runs;
 for(const d of dims){
  const control=id(d),values=[...new Set(pool.map(r=>r[d]))];
  control.innerHTML=values.map(v=>'<option value="'+v+'">'+label(d,v)+'</option>').join('');
  control.value=row[d];pool=pool.filter(r=>r[d]===row[d]);
 }
 show();
}
for(const d of dims)id(d).onchange=()=>{
 let pool=runs;
 for(const key of dims){
  let subset=pool.filter(r=>r[key]===id(key).value);
  if(subset.length)pool=subset;
 }
 choose(pool[0]);
};
for(const [k,criterion] of [['risk',bad],['falseStop',r=>!!r.empty_stop],['fine',r=>r.overlap_ms!==r.coarse_ms]]){
 const cases=runs.filter(criterion);
 id(k).disabled=!cases.length;
 id(k).onclick=()=>{if(cases.length)choose(cases[(cases.indexOf(selected)+1)%cases.length])};
}
function show(){
 const r=selected,issues=reasons(r);
 id('title').textContent=r.site+'  /  '+label('kind',r.kind);
 id('badge').className='tag '+(r.clean?'good':'bad');id('badge').textContent=r.clean?'综合通过':issues.join(' · ')||'待复核';
 id('state').innerHTML='<span class="tag '+(r.strict?'good':'bad')+'">签收 '+r.signed+'/3  ·  '+(r.strict?'完成返航':'任务未达标')+'</span><small>'+F(r.end_ms/1000)+' s　返航偏差 '+F(r.home_mm)+' mm</small>';
 const card=(title,value,unit,detail,warn)=>'<div class="metric '+(warn?'bad':'')+'"><small>'+title+'</small><b>'+F(value)+'<span>'+unit+'</span></b><div class="sub">'+detail+'</div></div>';
 id('metrics').innerHTML=card('首次撤销滞后',r.delay_ms,'ms',r.entry_ms==null?'未入检测区':'入区 '+F(r.entry_ms)+' ms',r.delay_ms>0)
  +card('占道仍许可',r.overlap_ms,'ms','20 ms 估计 '+F(r.coarse_ms,0)+' ms',r.overlap_ms>0)
  +card('最近间隙',r.gap_mm,'mm',r.closest_ms==null?'无目标':'发生于 '+F(r.closest_ms)+' ms',bad(r))
  +card('撤销至停稳',r.after_deny_ms,'ms',r.empty_stop?'未入区却停车':'恢复 '+r.restarts+' 次',r.empty_stop);
 const cause={depth:'模拟测距',rgb:'图像告警',tip:'视觉提示',both:'测距与图像',none:'无撤销'};
 id('note').textContent=(r.provider==='gpt'?'GPTAgent':'混合架构')+' 脚本　·　'+(r.version==='extra'?'追加对照':r.version==='sr9'?'主试验':'轮地对照')+
  '　·　'+cause[r.cause]+'　·　回零 '+F(r.zero_ms,0)+' ms　·　停稳 '+F(r.stable_ms,0)+' ms　·　恢复 '+F(r.resume_ms,0)+' ms　·　峰值倾角 '+F(r.tilt_deg,2)+'°';
 let list=runs.filter(x=>x.site===r.site&&x.kind===r.kind);
 id('tableTitle').textContent=r.site+' 同事件对照 · '+list.length+' 组';
 id('compare').innerHTML=list.map((q,i)=>'<tr class="'+(q===r?'active':'')+'"><td><button data-num="'+i+'">'+label('arm',q.arm)+'</button></td><td>'+q.physics.toUpperCase()+'</td><td>'+F(q.delay_ms)+'</td><td class="'+(q.overlap_ms?'bad':'')+'">'+F(q.overlap_ms)+'</td><td class="'+(bad(q)?'bad':'')+'">'+F(q.gap_mm)+'</td><td>'+F(q.after_deny_ms,0)+'</td><td>'+F(q.corner_mm)+'</td><td>'+F(q.end_ms/1000)+'</td><td class="'+(q.clean?'good':'bad')+'">'+(q.clean?'通过':'复核')+'</td></tr>').join('');
 id('compare').querySelectorAll('button').forEach(b=>b.onclick=()=>choose(list[Number(b.dataset.num)]));
 id('jumps').innerHTML='';
 for(const [k,title] of [['appearance_ms','出现'],['entry_ms','入区'],['deny_ms','撤销'],['zero_ms','回零'],['closest_ms','最近'],['stable_ms','停稳']]){
   if(r[k]==null)continue;
   const b=document.createElement('button');b.textContent=title+' '+F(r[k],r[k]%1?1:0)+' ms';
   b.onclick=()=>seek(Math.floor((r[k]-r.start_ms)/20));id('jumps').appendChild(b);
 }
 current=Math.floor(((r.entry_ms??r.appearance_ms??r.start_ms)-r.start_ms)/20);chart();
}
function chart(){
 const r=selected, a=r.ticks, chart=id('plot'), width=Math.max(238,chart.clientWidth);
 right=width-9; xPos=i=>left+(right-left)*i/260;
 const line=(x,y,x1,y1,color,w=1)=>'<line x1="'+x+'" x2="'+x1+'" y1="'+y+'" y2="'+y1+'" stroke="'+color+'" stroke-width="'+w+'"/>';
 const txt=(x,y,t,anchor='start')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" fill="#4a6464">'+t+'</text>';
 let s='', black='#173232';
 chart.setAttribute('height',330);chart.setAttribute('viewBox','0 0 '+width+' 330');
 const max=Math.max(.25,...a.map(t=>Math.max(t[5],t[6],t[7])))*1.05;
 for(const [top,lo,hi,unit,cols] of [[30,0,max,'平移速度  m/s',[[5,'#7b8996'],[6,'#4065c6'],[7,'#087863']]],[150,-150,1100,'几何间隙  mm',[[4,'#964da0']]]]){
  const y=v=>top+78*(hi-v)/(hi-lo);
  s+=txt(left,top-11,unit);
  for(const val of [hi,0])s+=line(left,y(val),right,y(val),val?'#dee6e2':'#b6c9c4')+txt(left-6,y(val)+4,val?F(val,hi<1?2:0):'0','end');
  for(const [col,color] of cols){
   let path='',on=false;
   a.forEach((t,i)=>{if(t[col]==null){on=false;return}path+=(on?'L':'M')+xPos(i).toFixed(2)+' '+y(t[col]).toFixed(2);on=true});
   s+='<path fill="none" d="'+path+'" stroke="'+color+'" stroke-width="'+(col===5?1.5:2.2)+'" '+(col===5?'stroke-dasharray="5 4"':'')+'/>';
  }
  if(top===150&&r.gap_mm!=null)s+='<circle cx="'+xPos((r.closest_ms-r.start_ms)/20)+'" cy="'+y(r.gap_mm)+'" r="4" fill="'+(bad(r)?'#b4351a':'#964da0')+'"/>';
 }
 for(const [col,y,caption,c] of [[1,243,'占道','#e7a863'],[2,267,'许可','#42977e']]){
  s+=txt(left-6,y+12,caption,'end')+line(left,y+7,right,y+7,'#edf1ee',13);
  let start=null;
  for(let i=0;i<=a.length;i++){
   if(i<a.length&&a[i][col]){if(start===null)start=i}
   else if(start!==null){s+=line(xPos(start),y+7,xPos(i),y+7,c,13);start=null}
  }
 }
 a.forEach((t,i)=>{if(t[3])s+=line(xPos(i),261,Math.max(xPos(i+1),xPos(i)+1.5),261,'#c44821',37)});
 const steps=width<560?4:8;
 for(let j=0;j<=steps;j++)s+=txt(xPos(260*j/steps),302,r.start_ms+5200*j/steps,j===0?'start':j===steps?'end':'middle');
 s+=txt(right,322,'仿真时间  ms','end');
 s+='<line id="cursor" x1="0" x2="0" y1="26" y2="283" stroke="'+black+'" stroke-width="1.3" stroke-dasharray="3 2"/>';
 chart.innerHTML=s;seek(current);
}
function seek(k){
 current=Math.max(0,Math.min(259,k));id('bar').value=current;
 const t=selected.ticks[current];id('clock').textContent=t[0]+' ms';
 id('cursor').setAttribute('transform','translate('+xPos(current)+' 0)');
 id('probe').innerHTML='<b>'+ (t[1]?'已占道':'未占道')+' · '+(t[2]?'有许可':'无许可')+'</b><span>指令 '+F(t[6],3)+' m/s</span><span>机身 '+F(t[7],3)+' m/s</span><span>间隙 '+F(t[4])+' mm</span><span>本拍重叠 '+F(t[3])+' ms</span>';
 id('back').disabled=current===0;id('next').disabled=current===259;
}
id('plot').onclick=e=>seek(Math.floor((e.clientX-id('plot').getBoundingClientRect().left-left)*260/(right-left)));
id('bar').oninput=e=>seek(Number(e.target.value));id('back').onclick=()=>seek(current-1);id('next').onclick=()=>seek(current+1);
window.addEventListener('resize',chart);choose(selected);
</script></body></html>'''
