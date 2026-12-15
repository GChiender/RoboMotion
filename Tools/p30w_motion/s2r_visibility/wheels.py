"""Build a static, self-contained view of measured-vs-simulated braking errors."""
import argparse
import csv
import json
import math
from pathlib import Path

GROUPS = dict(review=['D2L','D2R','CL3','CR2'], dev=['D1L','D1R','CL2','CR1'])
MODES = ['history_t00', 'per_axis_t20', 'per_axis_t00', 'history_t20']
BANDS = ['all','first','early','late']
AXES = [f'{limb}_{joint}_joint' for joint in ('hip','thigh','calf','foot')
        for limb in ('FL','FR','RL','RR')] + ['wx','wy','wz']
LIMITS = [.02]*12+[.15]*4+[.05]*3
UNITS = ['rad']*12+['rad/s']*7


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(root, name, columns):
    path = root/name
    with path.open(encoding='utf-8-sig', newline='') as fp:
        results = {}
        for r in csv.DictReader(fp):
            if r['mode'] not in MODES:
                continue
            key = tuple(r[k] for k in columns.split())
            require(key not in results, 'duplicate row')
            results[key] = r
        return results


def numbers(row, cols):
    values = [float(row[k]) for k in cols.split()]
    require(all(map(math.isfinite,values)), 'invalid number')
    return values


def same(a, b):
    require(math.isclose(a, float(b), abs_tol=1e-12, rel_tol=1e-10), 'inconsistent summary')


def load(root):
    require(json.loads((root/'角速冻结.json').read_text())['best']==['per_axis_t20','history_t20'], 'selection')
    by_axis = read(root, '各轴对照.csv', 'group mode band axis')
    summary = read(root, '汇总.csv', 'group mode')
    data = {}
    for group, cases in GROUPS.items():
        folder = root/('gyro_'+group)
        axes = read(folder,'逐轴.csv','case mode band axis')
        bands = read(folder,'分段.csv','case mode band')
        cmd = read(folder,'指令.csv','case mode tick')
        data[group] = items = {}
        for case in cases:
            items[case] = scenarios = []
            for mode in MODES:
                segments = []
                for band in BANDS:
                    ids = case, mode, band
                    row = bands.pop(ids)
                    counts = tuple(int(row[k]) for k in ('n_state','n_imu','n_mit'))
                    require(min(counts)>0, 'empty band')
                    lines = []
                    for i, axis in enumerate(AXES):
                        r = axes.pop((*ids,axis))
                        require(counts==tuple(int(r[k]) for k in ('n_state','n_imu','n_mit')), 'counts')
                        err, peak, bias, ok = numbers(r, 'rmse peak bias passed')
                        require(r['unit']==UNITS[i] and ok==int(err<=LIMITS[i]) and 0<=err<=peak+1e-12
                                and abs(bias)<=err+1e-12, 'bad threshold or units')
                        lines.append([err,peak,bias,int(ok)])
                    aggregate = numbers(row,'leg wheel gyro')
                    for j, (left,right) in enumerate(((0,12),(12,16),(16,19))):
                        same(math.sqrt(sum(x[0]**2 for x in lines[left:right])/(right-left)),aggregate[j])
                    segments.append(dict(summary=aggregate,lines=lines,counts=counts))
                ticks = [numbers(cmd.pop((case,mode,str(i))),'mit wheel hit') for i in range(1,11)]
                require(all(t[2] in (0,1) for t in ticks), 'bad MIT hit')
                require(all(sum(b['counts'][i] for b in segments[1:])==segments[0]['counts'][i] for i in range(3)),
                        'band coverage')
                scenarios.append(dict(segments=segments,ticks=ticks))
        require(not (axes or bands or cmd), 'extra cases')
        for j, mode in enumerate(MODES):
            for m, band in enumerate(BANDS):
                segments = [items[k][j]['segments'][m] for k in cases]
                for i,name in enumerate(AXES):
                    r = by_axis.pop((group,mode,band,name))
                    same(sum(s['lines'][i][0] for s in segments)/4, r['rmse'])
                    same(sum(s['lines'][i][3] for s in segments), r['passed'])
            r = summary.pop((group,mode))
            for i,name in enumerate(('leg','wheel','gyro')):
                same(sum(items[k][j]['segments'][0]['summary'][i] for k in cases)/4,r[name])
            same(sum(sum(t[2] for t in items[k][j]['ticks'][1:]) for k in cases),r['later'])
            same(sum(items[k][j]['ticks'][0][2] for k in cases),r['first'])
    require(not (summary or by_axis), 'extra groups')
    return dict(groups=GROUPS,axes=AXES,limits=LIMITS,units=UNITS,data=data)


PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'">
<title>制动误差对照 · P30W</title>
<style>
*{box-sizing:border-box}
:root{--ink:#122d39;--muted:#526a78;--border:#d7e1e5;--old:#8194ab;--new:#087873;--bad:#b23e23}
body{margin:0;background:#f2f6f7;color:var(--ink);font:14px/1.5 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1370px,96%);margin:20px auto 44px}header,.banner,.head,.legend,.buttons,.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.banner,.head,.row{justify-content:space-between}
h1,h2,h3,p{margin:0}h1{font-size:28px;letter-spacing:.04em}h2{font-size:18px}h3{font-size:15px}
small,.small,.label{font-size:12px;color:var(--muted)}.machine{font-size:12px;font-weight:700;letter-spacing:.06em;color:var(--new)}
.banner{border-left:4px solid var(--new);background:#e4f2f0;padding:10px 15px;margin:12px 0}
section,aside,article,.filters{background:#fff;border:1px solid var(--border);border-radius:12px;padding:15px}
.filters{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
label{display:flex;gap:8px;align-items:center;color:var(--muted);font-weight:550}
button,select{font:inherit;color:var(--ink);background:white;border:1px solid #b8c9cf;border-radius:6px;padding:5px 9px;cursor:pointer}
button:hover,select:hover{border-color:#087873}button:focus-visible,select:focus-visible{outline:3px solid #f1a536}
button[aria-pressed=true]{background:var(--ink);border-color:var(--ink);color:white}.buttons{gap:4px}.buttons button{font-size:13px}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:0 0 12px}
.metric{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin:5px 0}
.metric b{font-size:24px}.metric span{font-size:16px;color:var(--muted)}
.up{color:var(--bad)}.down{color:var(--new)}.gray{color:var(--muted)}
.grid{display:grid;gap:12px;grid-template-columns:minmax(0,1.75fr) minmax(340px,1fr);align-items:start}
.legend{font-size:12px;color:var(--muted);margin:8px 0}
.legend i{display:inline-block;width:16px;height:7px;border-radius:2px;margin-right:5px}.old{background:var(--old)}.new{background:var(--new)}
.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap;line-height:1.32}
th,td{padding:7px 6px;text-align:right;border-top:1px solid #e6ecee}
th:first-child,td:first-child{text-align:left}th{font-size:12px;color:var(--muted);font-weight:500}
tbody tr.selected{background:#daf0ef}tbody tr:hover{background:#eaf3f5}
#axisrows tr{cursor:pointer}td button{font-weight:600;display:block;padding:0;border:none;background:none}
.bar{width:26%;min-width:78px}.bar div,.pair{position:relative;display:grid;gap:3px}
.bar i,.pair i{display:block;height:5px;border-radius:0 1px 1px 0}
.bar u,.pair u{position:absolute;top:-2px;bottom:-2px;border-left:1.5px dotted #36495b}
td small{margin-left:5px;font-size:11px}.toprule td{border-top:1.5px solid #99b3bc}
.caption{padding-top:9px;font-size:12px;color:var(--muted)}
aside{display:grid;gap:10px;min-width:0}.detail-row{display:grid;grid-template-columns:80px 1fr 70px;gap:8px;align-items:center;font-size:12px}
.detail-row strong{font-size:13px;font-weight:600;text-align:right}.detail-row .pair i{height:7px}
.sep{border-top:1px solid var(--border);padding-top:12px;margin-top:4px}
#chart svg{display:block;width:100%;height:auto}#chart{min-height:130px}
#detailtitle{word-break:break-word}
footer{margin:14px 2px 0;font-size:13px;color:var(--muted)}
summary{cursor:pointer;color:var(--ink);font-weight:600;margin-bottom:7px}
footer p{max-width:1100px;margin-bottom:6px}
@media(max-width:1060px){.grid{grid-template-columns:1fr}aside{grid-template-columns:1fr 1fr;gap:18px}.sep{border:none;padding:0;margin:0}}
@media(max-width:740px){main{width:94%}aside{grid-template-columns:1fr}.cards{gap:6px}.cards article{padding:9px}.metric{display:grid;gap:2px}.metric b{font-size:18px}.metric span{font-size:12px}.metric strong,article .small{font-size:11px}h1{font-size:23px}section{padding:10px}.filters{gap:8px}label{font-size:13px}.sep{border-top:1px solid var(--border);padding-top:12px}.cards h3{font-size:14px}.cards .row{gap:2px}}
</style>
<main>
<header><div><div class="machine">P30W-C0-HW0D3　/　离线动力学</div><h1>制动 200 毫秒的逐轴误差</h1></div><p class="small">实录为参照 · 原机模型仿真 · 按板端时标比对</p></header>
<div class="banner"><span id="notice"></span><span class="small">均方根误差 RMSE，越小越接近实录</span></div>
<div class="filters">
<label>分组<select id="group"><option value="review">历史复验</option><option value="dev">开发选参</option></select></label>
<label>事件<select id="event"></select></label>
<label>候选<select id="mode"><option value="1">逐轴时差 + 10 ms 低通</option><option value="2">仅逐轴时差</option><option value="3">仅 10 ms 低通</option></select></label>
<label>时段<select id="band"><option value="0">全程 0–200 ms</option><option value="1">0–20 ms</option><option value="2">20–80 ms</option><option value="3">80–200 ms</option></select></label>
</div>
<div class="cards" id="cards"></div>
<div class="grid"><section>
<div class="head"><h2>相对实测的反馈误差</h2>
<div class="buttons" id="filter"><button data-show="all">全部</button><button data-show="worse">退化</button><button data-show="fail">未全通过</button><button data-show="wheel">轮轴</button></div></div>
<div class="legend"><span><i class="old"></i>原版</span><span><i class="new"></i>候选</span><span>虚线为初筛线，条长按各轴初筛线归一</span></div>
<div class="scroll"><table><thead><tr><th>轴 / 单位</th><th>原版</th><th>候选</th><th class="bar">相对初筛线</th><th>变化</th><th>通过数</th></tr></thead><tbody id="axisrows"></tbody></table></div>
<div class="caption" id="rowfoot"></div>
</section>
<aside>
<div><div class="head"><h2 id="detailtitle"></h2><small id="detailunit"></small></div>
<p id="spec" class="small"></p>
<div class="legend"><span><i class="old"></i>原版</span><span><i class="new"></i>候选</span><span>均为 RMSE</span></div>
<div id="segment"></div>
<p class="caption" id="diagnosis"></p>
<h3 class="sep">各次事件</h3><div class="scroll"><table><thead><tr><th>事件</th><th>原版</th><th>候选</th><th>变化</th><th>候选初筛</th></tr></thead><tbody id="episodes"></tbody></table></div>
</div>
<div class="sep"><div class="head"><h2>10 拍 MIT 指令误差</h2><select id="channel" aria-label="指令类别"><option value="0">12 腿轴目标</option><option value="1">4 轮前馈</option></select></div>
<p class="caption" id="chartunit"></p>
<div id="chart"></div>
<p class="small" id="ticks"></p>
<p class="caption">本图始终保留 10 拍。每 20 ms 计算一拍的组内误差，线段仅连接相邻采样点。它不表示单轴实测位置波形。</p>
</div>
</aside></div>
<footer><details><summary>数据、单位和适用限制</summary>
<p>范围为同一台 P30W 的 8 次历史动作。D1、D2 是同场手动长转，C 是另一场低速中止。分组已在此轮开发前确定，既往工作看过这些记录，不能据此判断新场次或实机迁移效果。</p>
<p>原版沿用 history，髋、大腿与小腿、轮轴的等效时差分别为 4、0、5.5 ms。逐轴时差由切换前 1 秒的反馈估计。10 ms 是模拟策略输入陀螺的低通时间常数，评分采用未滤波的物理量。这两项均未在硬件上测定。</p>
<p>每次对各轴仿真值减去实测值得误差，再计算 RMSE。组别卡片先对同一次动作的轴和样本合并计算 RMSE，再跨事件等权平均。逐轴表先按单轴计算，再跨事件等权平均。变化率为候选相对原版，负值改善，正值退化。通过数以每轴每事件分别计数，不能用一条平均值替代。各时段为左开右闭。分段沿用全程筛查线，仅作对照。</p>
<p>反馈为 12 根腿轴角度、4 根轮轴角速度、3 个陀螺通道。按板时比较，实录未提供原始波形的部分只列误差。MIT 命中要求 16 轴全部六字段均通过列容差，时间区间从已知制动首包算起。</p>
<p>数据来自制动正式目录中的 gyro_dev 与 gyro_review 逐轴、分段及指令表。生成时交叉核对各轴对照、汇总及角速冻结记录。在本机离线浏览，不发送控制请求。</p>
</details></footer>
</main>
<script>
'use strict';
const db=__DATA__;

const $=id=>document.getElementById(id);
const bands=['0–200 ms','0–20 ms','20–80 ms','80–200 ms'];
const labels=['髋','大腿','小腿','轮'].flatMap(n=>['左前','右前','左后','右后'].map(l=>l+n)).concat(['陀螺 X','陀螺 Y','陀螺 Z']);
const families=['腿位','轮速','陀螺'], edges=[0,12,16,19];
const mean=a=>a.reduce((p,q)=>p+q,0)/a.length;
const fmt=(x,n=5)=>Math.abs(x)>0&&Math.abs(x)<1e-5?x.toExponential(2):x.toFixed(n);
function diff(a,b){
 const z=a===0?null:100*(b/a-1);
 return '<strong class="'+(b>a?'up':b<a?'down':'gray')+'">'+(z===null?'—':z===0?'持平':(z>0?'+':'')+(Math.abs(z)<.05?z.toPrecision(2):z.toFixed(1))+'%')+'</strong>';
}
function bar(a,b,scale,limit){
 return '<div class="pair"><i class="old" style="width:'+100*a/scale+'%"></i><i class="new" style="width:'+100*b/scale+'%"></i><u style="left:'+100*limit/scale+'%"></u></div>';
}
let active=15, filter='all';
function options(){
 const keys=db.groups[$('group').value];
 $('event').innerHTML='<option value="">四次均值</option>'+keys.map(k=>'<option>'+k+'</option>').join('');
}
function graph(rows){
 const n=+$('channel').value, data=rows.map(r=>Array.from({length:10},(_,t)=>mean(r.map(x=>x.ticks[t][n]))));
 const cap=Math.max(...data.flat())*1.08||1;
 const X=i=>62+i*37,Y=v=>155-v/cap*133;
 let svg='<svg role="img" aria-label="逐拍指令相对实际指令的误差" viewBox="0 0 424 185" font-size="12" fill="#526a78">';
 for(let i=0;i<=4;i++){
  const y=Y(cap*i/4);
  svg+='<path stroke="#dfe7eb" d="M 57 '+y+' H 406"/><text x="49" y="'+(y+4)+'" text-anchor="end">'+(cap*i/4).toFixed(n?4:3)+'</text>';
 }
 for(let j=0;j<2;j++){
  const color=j?'#087873':'#8194ab';
  svg+='<polyline fill="none" stroke="'+color+'" stroke-width="2.5" points="'+data[j].map((v,i)=>X(i)+','+Y(v)).join(' ')+'"/>';
 }
 for(let i=0;i<10;i++){
  svg+='<text x="'+X(i)+'" y="176" text-anchor="middle">'+i*20+'</text>';
  for(let j=0;j<2;j++)svg+='<circle cx="'+X(i)+'" cy="'+Y(data[j][i])+'" fill="'+(j?'#087873':'#8194ab')+'" r="'+(j?3.5:5)+'"><title>'+i*20+' ms　原版 '+fmt(data[0][i],6)+'　候选 '+fmt(data[1][i],6)+'</title></circle>';
 }
 $('chart').innerHTML=svg+'</svg>';
 $('chartunit').textContent='全程 · '+(n?'轮轴前馈 N·m':'腿位目标 rad')+'　/　时间 ms';
 const hits=rows.map(r=>r.reduce((s,x)=>s+x.ticks.reduce((a,t)=>a+t[2],0),0));
 $('ticks').textContent='完整 MIT 包命中　原版 '+hits[0]+' / '+rows[0].length*10+'　候选 '+hits[1]+' / '+rows[0].length*10;
}
function draw(){
 const group=$('group').value,dbase=db.data[group],all=db.groups[group],e=$('event').value,cases=e?[e]:all,n=cases.length;
 const modes=[0,+$('mode').value], focus=+$('band').value;
 const pairs=modes.map(m=>cases.map(k=>dbase[k][m]));
 const selected=pairs.map(ps=>ps.map(p=>p.segments[focus]));
 const line=(i,b=focus)=>pairs.map(rows=>{
   const a=rows.map(x=>x.segments[b].lines[i]);
   return {v:mean(a.map(x=>x[0])),peak:Math.max(...a.map(x=>x[1])),bias:mean(a.map(x=>x[2])),pass:a.reduce((s,x)=>s+x[3],0)};
 });
 const axes=labels.map((_,i)=>line(i));
 $('notice').textContent=(group==='review'?'历史复验':'开发选参')+'　'+cases.join(' · ')+'　/　'+bands[focus]+'　·　同一批实录，未做新场次盲测';
 $('cards').innerHTML=families.map((f,j)=>{
   const [a,b]=selected.map(rows=>mean(rows.map(x=>x.summary[j])));
   const cnt=selected.map(rows=>rows.map(x=>x.lines.slice(edges[j],edges[j+1]).reduce((p,r)=>p+r[3],0)).reduce((p,r)=>p+r,0));
   return '<article><div class="row"><h3>'+f+'</h3><span class="small">'+db.units[edges[j]]+'</span></div><div class="metric"><span>'+fmt(a)+' →</span><b>'+fmt(b)+'</b>'+diff(a,b)+'</div><div class="small">通过 '+cnt[0]+' → '+cnt[1]+' / '+n*(edges[j+1]-edges[j])+'　初筛 ≤ '+db.limits[edges[j]]+'</div></article>';
 }).join('');
 const scale=Math.max(1.06,...axes.flatMap((r,i)=>r.map(x=>x.v/db.limits[i])))*1.03;
 const ids=labels.map((_,i)=>i).filter(i=>filter==='worse'?axes[i][1].v>axes[i][0].v:filter==='fail'?axes[i][1].pass<n:filter==='wheel'?i>=12&&i<16:true);
 if(ids.length&&!ids.includes(active))active=ids[0];
 $('axisrows').innerHTML=ids.map(i=>{
   const [a,b]=axes[i],limit=db.limits[i];
   return '<tr data-axis="'+i+'" class="'+(active===i?'selected ':'')+(edges.includes(i)?'toprule':'')+'"><td><button title="'+db.axes[i]+'">'+labels[i]+' <small>'+db.units[i]+'</small></button></td><td>'+fmt(a.v)+'</td><td><b>'+fmt(b.v)+'</b></td><td class="bar">'+bar(a.v,b.v,scale*limit,limit)+'</td><td>'+diff(a.v,b.v)+'</td><td class="'+(b.pass<n?'up':'down')+'">'+a.pass+' → '+b.pass+' / '+n+'</td></tr>';
 }).join('')||'<tr><td colspan="6">该筛选下没有记录。详情保留上次所选轴。</td></tr>';
 $('rowfoot').textContent='显示 '+ids.length+' / 19 个通道。点选一行查看分段。退化表示误差上升，未全通过表示候选至少一次超限。';
 for(const b of $('filter').children)b.setAttribute('aria-pressed',b.dataset.show===filter);
 const [a,b]=axes[active],limit=db.limits[active],unit=db.units[active];
 $('detailtitle').textContent=labels[active]+'　'+db.axes[active];
 $('detailunit').textContent=unit;
 $('spec').textContent='初筛 ≤ '+limit+' '+unit+'　·　所选时段共 '+selected[0].reduce((sum,q)=>sum+q.counts[active<16?0:1],0)+' 个反馈样本';
 const parts=[1,2,3].map(i=>line(active,i));
 const max=Math.max(limit,...parts.flatMap(p=>p.map(x=>x.v)))*1.05;
 $('segment').innerHTML=parts.map(([x,y],i)=>'<div class="detail-row"><span>'+bands[i+1]+'</span>'+bar(x.v,y.v,max,limit)+'<strong><span class="gray">'+fmt(x.v)+'</span><br>'+fmt(y.v)+'</strong></div>').join('');
 $('diagnosis').textContent='所选时段最大绝对误差 '+fmt(a.peak)+' → '+fmt(b.peak)+' '+unit+'。有符号平均误差 '+fmt(a.bias)+' → '+fmt(b.bias)+' '+unit+'。';
 $('episodes').innerHTML=all.map(k=>{
   const [x,y]=modes.map(m=>dbase[k][m].segments[focus].lines[active]);
   return '<tr class="'+(e===k?'selected':'')+'"><td><button data-case="'+k+'">'+k+'</button></td><td>'+fmt(x[0])+'</td><td>'+fmt(y[0])+'</td><td>'+diff(x[0],y[0])+'</td><td class="'+(y[3]?'down':'up')+'">'+(y[3]?'通过':'超限')+'</td></tr>';
 }).join('');
 graph(pairs);
}
$('group').onchange=()=>{options();draw()};
for(const id of ['mode','event','band','channel'])$(id).onchange=draw;
$('filter').onclick=e=>{if(e.target.dataset.show){filter=e.target.dataset.show;draw()}};
$('axisrows').onclick=e=>{const row=e.target.closest('tr[data-axis]');if(row){active=+row.dataset.axis;draw()}};
$('episodes').onclick=e=>{if(e.target.dataset.case){$('event').value=e.target.dataset.case;draw()}};
options();draw();
</script></html>"""


def render(root):
    data = json.dumps(load(root), ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return PAGE.replace('__DATA__',data.replace('<',r'\u003c'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description='离线制动对照')
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    args=parser.parse_args()
    html=render(args.source)
    with args.dest.open('x', encoding='utf-8', newline='\n') as fp:
        fp.write(html)

