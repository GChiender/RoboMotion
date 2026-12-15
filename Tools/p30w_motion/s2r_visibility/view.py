"""Build a deterministic, standalone two-arm report from sealed CSV and physics trajectories."""
import ast
import csv
import hashlib
import json
import statistics
import struct
import sys
import zipfile
from collections import defaultdict
from pathlib import Path


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def series(archive, name, ncol):
    # Read only the first two coordinates of each little-endian C-order float64 record.
    raw = archive.read(name + '.npy')
    check(raw[:8] == b'\x93NUMPY\x01\x00', 'unexpected numpy format')
    start = 10 + int.from_bytes(raw[8:10], 'little')
    spec = ast.literal_eval(raw[10:start].decode('ascii'))
    n, width = spec['shape']
    check(spec['descr'] == '<f8' and not spec['fortran_order'] and width == ncol
          and len(raw) == start+n*width*8, name)
    def point(j):
        return [round(t*1000) for t in struct.unpack_from('<dd',raw,start+j*width*8)]
    if name=='warm':
        return [point(n-1)]
    check(n%10==0 and n>600, 'time alignment')
    return [point(i-1) for i in range(1,601)] + [point(i-1) for i in range(610,n+1,10)]


def load(main):
    root=main/'双组'
    def read(label):
        with (main/'核验'/(label+'.csv')).open(encoding='utf-8-sig',newline='') as src:
            return list(csv.DictReader(src))
    maps=json.loads((main/'地图/地图.json').read_text())
    setup=json.loads((root/'冻结.json').read_text())
    check(setup['maps']==maps and setup['settings']==[36,80] and len(maps)==32, 'wrong batch')
    events=defaultdict(list)
    photos=defaultdict(list)
    group=defaultdict(list)
    for r in read('过程'):
        key=r['site'],r['arm']
        events[key].append([int(r[k]) for k in ('t','occupied','permit','block')]+
                           [round(float(r[k])*1000) for k in ('command','speed')])
    for r in read('点检'):
        if int(r['signed']):
            photos[r['site'],r['arm']].append([int(r['station']),int(r['t'])])
    output={}
    for site,geo in sorted(maps.items()):
        check(geo['size']==[9,8] and len(geo['points'])==3,'geometry')
        output[site]={k:geo[k] for k in ('boxes','start','points','label')}
    for r in read('任务'):
        site,arm=r['site'],r['arm']
        key=site,arm
        rec=output[site]
        check(arm in ('base','mask') and arm not in rec and setup['scenario'][site]['kind']==r['kind'],'mode')
        path=root/r['source']
        check(path.resolve().is_relative_to((root/arm).resolve()) and
              hashlib.sha256(path.read_bytes()).hexdigest()==r['trace'],'wrong trace')
        with zipfile.ZipFile(path) as z:
            xy=series(z,'warm',13)+series(z,'plant',45)
        data={k:(int(r[k]) if r[k] else None) for k in (
            'start_ms','entry_ms','deny_ms','zero_ms','delay_ms','overlap_ms','stable_ms','end_ms','resume_ms',
            'target','clean','strict','stopped','empty_stop','steps','tasks','signed')}
        data.update(peak_mm=float(r['peak_mm']) if r['peak_mm'] else None,reason=r['reason'])
        ticks=events[key]
        check([v[0] for v in ticks]==list(range(data['start_ms'],data['start_ms']+10001,20)),'ticks')
        check(sum(v[1]*v[2] for v in ticks)*20==data['overlap_ms'] and
              len(photos[key])==data['signed'] and data['end_ms']==12000+(len(xy)-601)*200,'audit')
        check(bool(data['strict'])==(r['reason']=='complete') and
            bool(data['clean'])==bool(data['strict'] and not data['overlap_ms'] and not data['empty_stop']), 'status')
        rec.update(kind=r['kind'],provider=r['provider'])
        rec[arm]=dict(**data,xy=xy,ticks=[v[1:] for v in ticks],photos=photos[key])
        group[arm].append(r)
    stats={}
    for arm in ['base','mask']:
        rows=group[arm]
        check(len(rows)==32,'coverage')
        def med(k,dark=False):
            x=[float(r[k]) for r in rows if r[k] and r['target']=='1' and (not dark or r['kind']=='dark')]
            check(len(x)==(16 if dark else 24),'denominator')
            return round(statistics.median(x),2)
        stats[arm]=dict(completed=sum(int(r['strict']) for r in rows),clean=sum(int(r['clean']) for r in rows),
           overlap=sum(int(r['overlap_ms'])>0 for r in rows),empty=sum(int(r['empty_stop']) for r in rows),
           stops=sum(int(r['stopped']) for r in rows),delay=med('delay_ms'),stable=med('stable_ms'),
           peak=med('peak_mm'),dark=med('peak_mm',True),lead=med('delay_ms',True))
    return dict(stats=stats,sites=output)


def main(source,out):
    data=load(source)
    encoded=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    page=PAGE.replace('@@DATA@@',encoded).encode('utf-8')
    check(len(page)<10_000_000,'size')
    if out.exists():
        check(not out.is_symlink() and out.read_bytes()==page,'different output exists')
    else:
        with out.open('xb') as f:f.write(page)
    print(data['stats'],len(page),hashlib.sha256(page).hexdigest())


PAGE=r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>P30W · 32 图巡检交付对照</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#18303e;background:#f1f4f6;font:15px/1.52 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1190px;margin:auto;padding:22px 3vw 30px}h1,h2,p{margin:0}h1{font-size:clamp(22px,3vw,30px);letter-spacing:-.03em}
header,.row,.bar,.stats{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header{padding-bottom:14px}header small{color:#296375;letter-spacing:.12em;font-size:12px;font-weight:700}
h2{font-size:18px}section,article,details{background:white;border:1px solid #d7e0e5;border-radius:14px}
section,details{padding:13px 18px;margin:0 0 13px}p,small{color:#546777;font-size:13px}small{line-height:1.3}
.stats{justify-content:stretch;gap:8px}.stats div{flex:1;min-width:124px}.stats b{font-size:20px;display:block}i{font-style:normal}
.note{border-top:1px solid #e3e9ec;margin-top:8px;padding-top:8px}a{color:#245cb2}
button,select,input{font:inherit}select,button{background:#fff;color:#173244;border:1px solid #c7d5dc;border-radius:8px;padding:6px 10px;cursor:pointer;max-width:100%}
button:hover,button:focus,select:focus{background:#e3f0f5}button[aria-pressed=true],#play{background:#173a4a;color:white}
.bar{justify-content:flex-start;gap:7px;margin:9px 0}.bar button{font-size:13px}
.duo{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:10px 0}
article{padding:12px 16px;border-top:4px solid var(--ink)}.lane{font-size:13px;font-weight:600;color:var(--ink)}
.tag{border-radius:6px;background:#e6f4ee;color:#09604a;padding:3px 9px;font-size:13px;font-weight:650}
.review{color:#873416;background:#fff0e5}canvas{width:100%;max-height:344px;display:block;margin:auto}
.status{min-height:23px;font-weight:600;font-size:14px}.muted{color:#647681}
.measure{display:grid;grid-template-columns:repeat(4,1fr);gap:4px;border-bottom:1px solid #e0e6eb;margin-top:8px;padding-bottom:9px}
.measure b{display:block;font-size:17px}.measure small{font-size:12px}
input[type=range]{width:100%;accent-color:#156e85;cursor:pointer}output{font-weight:700}summary{cursor:pointer;font-weight:bold}
.strip{display:block;height:40px;width:100%;margin:6px 0}.scroll{overflow:auto;margin-top:9px}
table{width:100%;white-space:nowrap;border-collapse:collapse;text-align:right;font-size:13px}td,th{padding:7px;border-bottom:1px solid #dfe8ed}
td:first-child,th:first-child{text-align:left}tbody tr:hover,.chosen{background:#eaf5fa}
#site{font-weight:600}#picks{font-size:13px}#range{flex:1;min-width:150px}
@media(max-width:760px){.duo{grid-template-columns:1fr}.measure b{font-size:15px}main{padding:13px}article,section{padding:12px}.stats div{min-width:105px}.bar{gap:5px}}
</style></head>
<body><main>
<header><div><small>P30W · C0-HW0D3　 /　离线巡检</small><h1>遮挡出现后，能否及时停下？</h1></div><p>32 张新布局　·　64 次仿真　·　SR9 / DW</p></header>
<section><div id="stats" class="stats"></div><p class="note" id="takeaway"></p></section>
<div class="row"><div class="bar"><button id="prev" aria-label="上一张">‹</button><select aria-label="地图" id="site"></select><button id="next" aria-label="下一张">›</button><span id="kind"></span></div>
<div class="bar" id="picks"><button data-site="M313">M313 恢复完成</button><button data-site="M317">灰遮挡</button><button data-site="M321">突现</button><button data-site="M325">无目标停车</button><button data-site="M329">两组未完成</button></div></div>
<section><div class="row"><button id="play">播放</button><button id="zoom">查看全程</button><button id="entry">进入检测区</button>
<input aria-label="联动时间" id="range" type="range" min="0" step="20"><output id="time"></output></div>
<p id="explain"></p></section>
<div class="duo"><article id="base" style="--ink:#2865b3"></article><article id="mask" style="--ink:#00836f"></article></div>
<section><p>平面图为 9 m × 8 m。灰块为设备，圆点为机身中心，方框为起点，数字为点位，填色表示已签收。虚线为未回放轨迹。橙色叉号为本次撤销许可时的位置。</p>
<p>时间带上行为虚拟目标进入检测区，下行为通行许可。蓝绿表示许可有效，橙色表示已撤销，红色表示占道时仍有许可。每拍 20 ms。重叠不等于碰撞。无目标组不计进入后的延时与位移。</p></section>
<details open><summary>逐图对照　·　选择编号可切换地图</summary><div class="scroll"><table><thead><tr><th>地图</th><th>场景</th><th>原判定</th><th>可见性检查</th><th>重叠 ms</th><th>进入后最大偏移 mm</th><th>无目标停车</th></tr></thead><tbody id="rows"></tbody></table></div></details>
<section><h2>判读范围</h2><p>所有成对数字按原判定 → 增加可见性检查排列。完成须满足原来的三站签收、停稳和返航检查。综合通过还要求占道期间没有通行许可，且没有无目标停车。几何未完成指到位位置或方向超出允许范围。</p>
<p>两组均假设 36 ms 后开始排队处理，服务耗时按原测时的 80% 计算，控制周期 20 ms，物理积分步长 0.5 ms。虚拟目标、遮挡及脚本提案用于离线对照。没有验证实机相机、在线 Agent 或人员安全。</p>
<p>撤销、回零、连续停稳 500 ms 的确认时间均相对首次进入。负值为提前。最大偏移按原验收的峰值字段显示。地图位置前 12 秒每 20 ms 一点，之后每 200 ms 一点。完整任务条与观察窗口可切换。</p></section>
</main>
<script id="dataset" type="application/json">@@DATA@@</script>
<script>
'use strict';
const $=s=>document.getElementById(s),{stats,sites}=JSON.parse($('dataset').textContent);
const names={dark:'暗遮挡横穿',gray:'灰遮挡横穿',sudden:'无先兆突现',empty_mask:'暗遮挡无目标',empty:'正常无目标'};
const ids=Object.keys(sites), arms=['base','mask'], fmt=(v,n=0)=>v==null?'—':v.toFixed(n), pair=(f,n=0)=>arms.map(a=>fmt(f(a),n)).join(' → ');
const grades=r=>!r.strict?'几何未完成':r.empty_stop?'完成 · 无目标停车':r.overlap_ms?'完成 · 许可重叠':'综合通过';
let active='',full=false,anim=0,started=0,at=0;
const metrics=[['任务完成','completed',32],['综合通过','clean',32],['占道时仍有许可','overlap',24],['触发停车','stops',32],['无目标停车','empty',8]];
$('stats').innerHTML=metrics.map(([text,key,n])=>'<div><small>'+text+' / '+n+'</small><b>'+pair(a=>stats[a][key])+'</b></div>').join('');
$('takeaway').textContent='原判定 → 可见性检查。24 张有目标图上，撤销许可的中位时间为 '+pair(a=>stats[a].delay)+' ms，停稳时间中位数为 '+pair(a=>stats[a].stable)+' ms，最大偏移中位数为 '+pair(a=>stats[a].peak,2)+' mm。16 张暗遮挡图最大偏移中位数 '+pair(a=>stats[a].dark,2)+' mm。灰遮挡和突现合计 8 张仍有重叠。M325–M328 无目标也触发停车。原判定 M313、M329 和新判定 M325、M329 均因到位偏差未完成。';
for(const id of ids){
 const m=sites[id],row=document.createElement('tr');row.id='r'+id;
 $('site').add(new Option(id+'　'+m.label,id));
 row.innerHTML='<td><button data-site="'+id+'">'+id+'</button> <span></span></td><td>'+names[m.kind]+'</td><td>'+grades(m.base)+'</td><td>'+grades(m.mask)+'</td><td>'+pair(a=>m[a].overlap_ms)+'</td><td>'+pair(a=>m[a].peak_mm,2)+'</td><td>'+pair(a=>m[a].empty_stop)+'</td>';
 row.querySelector('span').textContent=m.label;$('rows').append(row);
}
const xy=(r,t)=>r.xy[Math.min(r.xy.length-1,t<=12000?Math.floor(t/20):600+Math.floor((t-12000)/200))];
function draw(a,t){
 const m=sites[active],r=m[a],c=$(a+'map').getContext('2d'),ink=a=='base'?'#2865b3':'#00836f';
 c.setTransform(2,0,0,2,0,0);c.clearRect(0,0,480,320);
 const p=([x,y])=>[69+x*.038,312-y*.038];
 const metre=([x,y])=>p([x*1000,y*1000]);
 function rect(x,y,w,h,color){c.fillStyle=color;c.fillRect(x,y,w,h)}
 function line(u,v,col,w=1){c.strokeStyle=col;c.lineWidth=w;c.beginPath();c.moveTo(...u);c.lineTo(...v);c.stroke()}
 function dot(x,y,rad,color){c.fillStyle=color;c.beginPath();c.arc(x,y,rad,0,Math.PI*2);c.fill()}
 rect(69,8,342,304,'#f5f8fa');
 for(let j=0;j<10;j++)line([69+j*38,8],[69+j*38,312],'#dbe5e9');
 for(let j=0;j<9;j++)line([69,8+j*38],[411,8+j*38],'#dbe5e9');
 for(const [l,b,h,d] of m.boxes)rect(...metre([l,d]),38*(h-l),38*(d-b),'#8799a7');
 const route=(limit,color,w)=>{c.strokeStyle=color;c.lineWidth=w;c.beginPath();for(let i=0;i<=limit;i++)c.lineTo(...p(r.xy[i]));c.stroke()};
 c.setLineDash([4,3]);route(r.xy.length-1,'#90a6b5',2);c.setLineDash([]);
 route(Math.min(t<=12000?Math.floor(t/20):600+Math.floor((t-12000)/200),r.xy.length-1),ink,2.6);
 const [sx,sy]=metre(m.start);rect(sx-6,sy-6,12,12,'#163649');
 m.points.forEach((q,j)=>{const [x,y]=metre(q),done=r.photos.some(([n,k])=>n==j+1&&k<=t);
 dot(x,y,12,ink);if(!done)dot(x,y,10,'white');c.fillStyle=done?'white':ink;c.font='bold 13px sans-serif';c.textAlign='center';c.fillText(j+1,x,y+4)});
 const [x,y]=p(xy(r,t));dot(x,y,11,ink+'33');dot(x,y,6,'white');dot(x,y,4.5,ink);
 if(r.deny_ms!=null&&t>=r.deny_ms){const [u,v]=p(xy(r,r.deny_ms));for(const s of [-1,1])line([u-5,v-5*s],[u+5,v+5*s],'#d95914',2)}
 const bar=$(a+'band').getContext('2d');bar.clearRect(0,0,1002,80);
 const k=(t-r.start_ms)/20;
 r.ticks.forEach(([o,yes],i)=>{bar.fillStyle=o?'#294d62':'#eaf0f4';bar.fillRect(i*2,4,2,30);bar.fillStyle=yes?(o?'#ce3441':ink):'#ecc394';bar.fillRect(i*2,42,2,30)});
 if(k>=0&&k<501){bar.fillStyle='#131c27';bar.fillRect(k*2,0,3,80)}
 const v=r.ticks[k];$(a+'status').style.color=v&&v[0]&&v[1]?'#aa3318':'';$(a+'status').textContent=t>=r.end_ms?'本组结束 · '+grades(r):v?[(v[0]?'区内有目标':'区内无目标'),(v[1]?'许可有效':'已撤销许可'),'机身 '+(v[4]/1000).toFixed(3)+' m/s'].join('　'):'事件窗外 · 已签收 '+r.photos.filter(z=>z[1]<=t).length+' / 3';
}
function refresh(){const t=+$('range').value;$('time').textContent=(t/1000).toFixed(2)+' / '+(Number($('range').max)/1000).toFixed(2)+' s';arms.forEach(a=>draw(a,t))}
function stop(){cancelAnimationFrame(anim);anim=0;$('play').textContent='播放'}
function show(id,all=false){
 stop();if(active)$('r'+active).className='';active=id;full=all;$('site').value=id;$('r'+id).className='chosen';
 const m=sites[id];$('kind').textContent=names[m.kind]+' · '+(m.provider=='gpt'?'GPTAgent':'混合架构');
 $('zoom').textContent=all?'查看事件窗':'查看全程';
 const anchor=m.base.entry_ms??m.mask.deny_ms??m.base.start_ms;
 $('entry').textContent=m.base.target?'进入检测区':m.mask.empty_stop?'候选停车':'观察开始';
 $('entry').onclick=()=>{stop();$('range').value=anchor;refresh()};
 $('range').min=all?0:m.base.start_ms;$('range').max=all?Math.max(...arms.map(a=>m[a].end_ms)):m.base.start_ms+10000;
 $('range').value=all?0:anchor;
 $('explain').textContent='时间带固定显示 '+(m.base.start_ms/1000).toFixed(2)+'–'+(m.base.start_ms/1000+10).toFixed(2)+' 秒。'+(m.base.target?'目标首次进入 '+(anchor/1000).toFixed(2)+' 秒。':'本图无横穿目标。')+(all?'全程按 20 倍速播放。':'事件窗按原速播放。');
 for(const a of arms){
 const r=m[a],detail=[['撤销 ms',fmt(r.delay_ms)],['回零 ms',fmt(r.zero_ms)],['停稳 ms',fmt(r.stable_ms)],['偏移 mm',fmt(r.peak_mm,2)]];
 $(a).innerHTML='<div class="row"><h2 class="lane">'+(a=='base'?'A　原判定':'B　增加可见性检查')+'</h2><span class="tag '+(r.clean?'':'review')+'">'+grades(r)+'</span></div><div class="measure">'+detail.map(([k,v])=>'<div><small>'+k+'</small><b>'+v+'</b></div>').join('')+'</div><canvas id="'+a+'map" width="960" height="640" style="object-fit:contain"></canvas><div class="status" id="'+a+'status"></div><canvas class="strip" id="'+a+'band" width="1002" height="80"></canvas><p>重叠 '+r.overlap_ms+' ms　'+(r.empty_stop?'无目标停车':r.stopped?'已触发停车':'未触发停车')+'　签收 '+r.signed+'/3　结束 '+(r.end_ms/1000).toFixed(1)+' s</p>';
 }
 refresh()
}
$('play').onclick=()=>{if(anim)return stop();const s=$('range');if(+s.value>=+s.max)s.value=s.min;
 at=+s.value;started=performance.now();$('play').textContent='暂停';
 function loop(now){s.value=at+Math.floor((now-started)*(full?20:1)/20)*20;refresh();if(+s.value>=+s.max)stop();else anim=requestAnimationFrame(loop)}
 anim=requestAnimationFrame(loop)};
$('range').oninput=()=>{stop();refresh()};$('zoom').onclick=()=>show(active,!full);
$('site').onchange=e=>show(e.target.value);
$('prev').onclick=()=>show(ids[(ids.indexOf(active)+31)%32]);$('next').onclick=()=>show(ids[(ids.indexOf(active)+1)%32]);
document.querySelectorAll('[data-site]').forEach(el=>el.onclick=()=>{show(el.dataset.site);$('site').scrollIntoView({block:'center'})});
show(ids[0]);
</script></body></html>"""
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
