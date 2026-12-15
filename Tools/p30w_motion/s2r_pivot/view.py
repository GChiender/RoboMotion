"""Render the offline steering residual explorer. Only the two grouped CSVs are needed."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path

EVENTS = ('D1L','D1R','D2L','D2R','CL2','CL3','CR1','CR2')
GROUPS = ('FR_RL_hip','FL_RR_hip','thigh','calf','wheel')
STAGES = ('first','last','total')
# unit_tests/task_p30w_s2r_prefix/main/分解/航向.csv, sr9 / stop / 400ms, meas
PIN = '406cef729c08b3875d3157db21ee9e0523bd3b3398b701fc573ca3432ba7a9af'
IMU = {'D1L':3.727950660871639,'D1R':-1.7055005998179098,
       'D2L':3.522034045099387,'D2R':-2.0046572549619164}


def read(raw, index, columns):
    data = {}
    for row in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
        key = tuple(row[k] for k in index)
        if key in data:
            raise ValueError(f'重复记录 {key}')
        values = tuple(float(row[col]) for col in columns)
        if not all(map(math.isfinite,values)):
            raise ValueError(f'非有限值 {key}')
        data[key] = values
    return data


def checked_matrix(combos, contributions):
    y = read(combos, ('event','lead','mask'), STAGES)
    z = read(contributions, ('event','lead','stage','axes'),
             ('base','all_real','contribution','alone','last','lowest','highest'))
    if len(y)!=512 or len(z)!=240:
        raise ValueError('组合或贡献条数错误')
    matrix = {}
    for event in EVENTS:
        for lead in ('0','100'):
            group = matrix[f'{event}/{lead}'] = {}
            cases = [y[event,lead,str(m)] for m in range(32)]
            if any(abs(a+b-total)>1e-10 for a,b,total in cases):
                raise ValueError('分段角度之和与总量不符')
            for stage, values in zip(STAGES, zip(*cases)):
                effects = []
                for i, name in enumerate(GROUPS):
                    bit = 1 << i
                    margins = {m:values[m|bit]-values[m] for m in range(32) if not m&bit}
                    phi = sum(v/(5*math.comb(4,m.bit_count())) for m,v in margins.items())
                    ref = values[0],values[31],phi,margins[0],margins[31-bit],min(margins.values()),max(margins.values())
                    got = z[event,lead,stage,name]
                    if any(abs(a-b)>1e-10 for a,b in zip(ref,got)):
                        raise ValueError(f'贡献不匹配 {event} {lead} {stage} {name}')
                    effects.append([got[2],got[5],got[6]])
                group[stage] = dict(v=values, effects=effects)
    return matrix


def render(path):
    raw = [(Path(path)/name).read_bytes() for name in ('组合.csv','贡献.csv')]
    try:
        matrix = checked_matrix(*raw)
    except (KeyError,TypeError) as exc:
        raise ValueError('缺少列或分组') from exc
    data = dict(matrix=matrix, imu=IMU, pin=PIN,
                hashes=[hashlib.sha256(x).hexdigest() for x in raw])
    return _TEMPLATE.replace('__DATA__',json.dumps(data,allow_nan=False,separators=(',',':')))


_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN" data-type="software">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<meta name="page-type" content="software"><meta name="site-kind" content="software">
<meta name="description" content="P30W 切回站立后 400 毫秒的航向变化，比较五个关节组的仿真贡献。">
<title>余转对照 · P30W</title>
<style>
*{box-sizing:border-box}
:root{--ink:#152f30;--paper:#f3f5f0;--line:#d8dfda;--green:#067765;--muted:#50655e;--mono:ui-monospace,"Liberation Mono",Consolas,monospace}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 system-ui,"Noto Sans CJK SC",sans-serif}
main{width:min(1220px,94%);margin:auto;padding:24px 0 36px}
header,.bar,.config,.labels,.row,.legend{display:flex;align-items:center;justify-content:space-between;gap:14px}
h1,h2,p{margin:0}h1{font-size:clamp(27px,3.6vw,40px);letter-spacing:.04em;line-height:1.3}
h2{font-size:21px;line-height:1.35}
header{margin-bottom:18px}
.kicker,.stamp{font:600 13px var(--mono);letter-spacing:.09em;color:var(--green)}
.kicker{margin-bottom:6px}
.stamp{text-align:right;font:14px/1.8 system-ui;color:var(--muted);letter-spacing:.01em}
.stamp strong{color:var(--ink)}
button,summary{cursor:pointer;color:inherit;font:inherit}
button{border:1px solid transparent;background:transparent;min-height:44px;border-radius:6px;padding:6px 13px;font-size:14px;transition:background-color .15s,transform .15s}
button:hover{background:#e1eee7;transform:translateY(-1px)}
button:active{transform:translateY(1px)}
:focus-visible{outline:3px solid #c57817;outline-offset:3px}
#events{display:grid;grid-template-columns:repeat(8,1fr);gap:6px}
#events button{background:#fff;border-color:var(--line);font-size:13px;color:var(--muted);padding:9px 6px}
#events b{font:700 17px var(--mono);margin-right:9px}
#events button:hover{border-color:var(--green)}
#events button[aria-pressed=true]{background:var(--ink);color:white;border-color:var(--ink)}
.config{margin:14px 0 18px}
.choices{display:flex;align-items:center;gap:10px;font-size:14px;color:var(--muted)}
.options{display:flex;gap:2px;align-items:center;background:#e5ebe5;border-radius:8px;padding:3px}
.options button[aria-pressed=true]{color:var(--ink);font-weight:700;background:white;box-shadow:0 1px 3px #14342324}
.dashboard{display:grid;grid-template-columns:minmax(300px, .95fr) minmax(580px,1.95fr);border-radius:14px;background:white;overflow:hidden;box-shadow:0 2px 5px #173c3010}
aside,article{padding:clamp(20px,2.1vw,32px)}
aside{background:#123b39;color:#fff;display:flex;flex-direction:column;justify-content:space-between;gap:18px}
aside .labels{color:#c0dbd5;font-size:14px}
#value{display:block;font:500 clamp(42px,4.9vw,67px)/1.25 var(--mono);color:#bcf5cb;letter-spacing:-.07em;margin:9px 0}
#diff{color:#e1eee7;font-size:14px}
#diff b{font-family:var(--mono);font-size:16px;color:white}
.graph{display:grid;gap:11px}#axis{display:grid;grid-template-columns:1fr auto 1fr}#axis span:last-child{text-align:right}
.graph b{font:500 16px var(--mono);color:white}
.track,.spread{position:relative;height:12px;background:repeating-linear-gradient(to right,#ffffff2d 0 1px,transparent 1px 10%);margin-top:5px}
.track::before,.spread::before{content:"";position:absolute;inset:50% 0 auto;height:1px;background:#ffffff30}
.track::after,.spread::after{content:"";position:absolute;top:-3px;bottom:-3px;left:50%;width:1px;background:#c2d4cf}
.track i,.spread i{position:absolute;top:3px;height:6px;border-radius:5px;display:block;background:#9ebbb6}
.track.active i{background:#aff2c2}.track.imu i{background:#ffbf79}
#axis,.legend{font:13px var(--mono);color:#c0dbd5}
aside footer{border-top:1px solid #ffffff30;padding-top:15px;font-size:14px;line-height:1.75;color:#ddebe8}
article .bar{margin-bottom:8px}
.presets{display:flex;gap:2px}
.presets button{font-weight:600;color:var(--green);padding:6px 10px}
.presets button[aria-pressed=true]{background:#e4f3ec}
.help,details,.note{font-size:14px;color:var(--muted)}
.grid{display:grid;grid-template-columns:1.55fr 1fr 1fr minmax(148px,1.7fr);align-items:center;gap:10px;text-align:right}
.titles{font-size:13px;color:var(--muted);padding:15px 0 10px}
.grid>*:first-child{text-align:left}
.group{border-top:1px solid var(--line);min-height:61px;font:15px var(--mono)}
.group button{display:flex;align-items:center;gap:9px;font:600 15px system-ui;padding:4px 0}
.group button::before{content:"";width:16px;height:16px;border-radius:4px;border:1px solid #829d93;flex:none}
.group button[aria-pressed=true]::before{content:"✓";color:white;background:var(--green);border-color:var(--green);text-align:center;font:700 14px/16px system-ui}
.group button:hover{background:transparent;color:var(--green)}
.phi{font-weight:bold;color:var(--green)}
.limits{display:flex;justify-content:space-between;color:var(--muted);font-size:12px}
.spread{margin:5px 1px 0;background:transparent}
.spread::before{background:var(--line)}
.spread::after{background:#6c8179;top:0;bottom:0}
.spread i{background:#8bcdb7;min-width:2px}
.spread strong{position:absolute;border-radius:50%;width:9px;height:9px;transform:translateX(-50%);background:var(--green);top:1.5px;z-index:1}
.note{border-top:1px solid var(--line);padding-top:13px;line-height:1.7}
.note b{color:var(--ink)}
details{margin-top:16px;border-block:1px solid #ccd5ce}
summary{padding:13px 0;color:var(--ink);font-weight:600}
details p{margin:0 0 12px;max-width:88ch}
code{font:13px/1.6 var(--mono);overflow-wrap:anywhere}
.skip{position:absolute;left:15px;top:-90px;color:var(--green);background:#fff;padding:10px}
.skip:focus{top:0}
@media(max-width:1120px){
 main{width:96%}.dashboard{grid-template-columns:minmax(286px, .92fr) minmax(564px,1.9fr)}
 aside,article{padding:19px}.grid{gap:7px}.group button{font-size:14px}.group{font-size:14px}
 #events b{display:block;margin:0}.options button{padding-inline:9px}
}
@media(max-width:945px){
 main{width:94%}.dashboard{display:flex;flex-direction:column}
 aside{display:grid;grid-template-columns:1fr 1.2fr;align-items:center}aside footer{grid-column:1/-1}
 .config{gap:8px}.choices{gap:6px}.options button{font-size:13px;padding-inline:7px}
 #events{grid-template-columns:repeat(4,1fr)}#events b{display:inline;margin-right:8px}
}
@media(max-width:735px){
 main{padding:15px 0 25px}.stamp{font-size:12px}.kicker{font-size:11px}
 .config{align-items:stretch;flex-direction:column;margin:10px 0}
 .choices{font-size:13px}.options{flex:1}.options button{flex:1;padding:5px 2px}
 #events button{font-size:12px;padding:6px 1px}#events b{display:block;margin:0;font-size:15px}
 .grid{grid-template-columns:1.7fr 1fr 1fr}
 .titles span:last-child{display:none}.group>div{grid-column:1/-1;display:grid;grid-template-columns:1fr 1fr;align-items:center;gap:10px}
 .group{gap:2px;padding:4px 0 12px}.spread{margin:0}.group button{font-size:14px;gap:6px}
 .bar{align-items:start;flex-direction:column;gap:4px}.presets{width:100%;justify-content:space-between}
 .help,.note,aside footer{font-size:13px}.titles{padding:10px 0 6px}
 article,aside{padding:16px}aside{display:flex;align-items:stretch;gap:11px}
 #value{margin:3px 0}.graph{gap:6px}aside footer{padding-top:9px}
}
@media(max-width:375px){
 .choices>span{position:absolute;clip-path:inset(50%)}.group button,.grid{font-size:12px}
 .group>div{grid-template-columns:1.2fr 1fr}.limits{font-size:11px}.stamp{max-width:118px}
 .presets button{font-size:13px;padding-inline:5px}
}
@media(prefers-reduced-motion:reduce){button{transition:none}}
</style>
</head>
<body>
<a class="skip" href="#groups">跳到关节组</a>
<main>
<header>
<div><div class="kicker">P30W · C0-HW0D3</div><h1>余转对照</h1></div>
<div class="stamp"><strong>切回站立后 400 ms</strong><br>D 连续换向 · C 慢转<br>512 次离线仿真</div>
</header>
<nav id="events" aria-label="选择事件"></nav>
<div class="config">
<div class="choices"><span>开始替换</span><div class="options" id="leads" role="group" aria-label="开始替换"></div></div>
<div class="choices"><span>观察时段</span><div class="options" id="stages" role="group" aria-label="观察时段"></div></div>
</div>
<div class="dashboard">
<aside aria-label="航向角度对照" aria-live="polite">
<div>
<div class="labels"><strong id="caption"></strong><span id="count"></span></div>
<strong id="value"></strong>
<p id="diff">相对基线 <b id="delta"></b></p>
</div>
<div class="graph">
<div><div class="labels">仿真基线<b id="base"></b></div><div class="track"><i id="baseBar"></i></div></div>
<div><div class="labels">当前组合<b id="chosen"></b></div><div class="track active"><i id="chosenBar"></i></div></div>
<div><div class="labels">全部替换<b id="all"></b></div><div class="track"><i id="allBar"></i></div></div>
<div><div class="labels">实机 IMU<b id="imu"></b></div><div class="track imu"><i id="imuBar"></i></div></div>
<div class="labels" id="axis"></div>
</div>
<footer id="takeaway"></footer>
</aside>
<article id="groups" tabindex="-1">
<div class="bar"><h2>用实录替换 MIT 指令</h2><div class="presets" id="presets" role="group" aria-label="快速选择"></div></div>
<p class="help">勾选关节组，查看该组合的仿真结果。正值向左，负值向右。</p>
<div class="grid titles"><span>关节组</span><span>本组增量</span><span>平均贡献</span><span>增量范围 · 度</span></div>
<div id="rows"></div>
<p class="note"><b>本组增量</b> 是其余选项不变时，勾选该组比取消该组多转的角度。<b>圆点</b> 是所有替换顺序的平均贡献，线段给出最小到最大增量。各组相互影响，直接相加可能偏离所选组合的实际仿真结果。</p>
</article>
</div>
<details>
<summary>如何读图与复核来源</summary>
<p>C 是慢转，D 是连续换向。每个事件从同一仿真起点分出 32 个组合，在切回站立时或提前 100 ms 开始用实录替换所选组的 MIT 指令。提前量只改变替换时刻，观察时段固定从切回站立算起。基线为 full 原模拟指令。全部替换后仍由仿真产生姿态。</p>
<p>五组覆盖 16 轴。两个对角髋组各 2 轴，大腿、小腿、轮各 4 轴。平均贡献按全部 120 种顺序的 Shapley 值计算，五组之和为全部替换减基线。增量范围取另外四组的 16 种组合，点和线共用以零为中心的刻度。它只描述仿真对指令的敏感性，不代表单轴故障、独立因果或置信区间。</p>
<p>图中 D 组 IMU 只对照切回站立后 0 至 400 ms 的世界航向变化，取自 <code>unit_tests/task_p30w_s2r_prefix/main/分解/航向.csv</code>  中 branch 为 sr9、phase 为 stop 的 meas 列。C 和分段视图未引入 IMU。D 的四次事件取自同一场，不能作为独立验证。画面按曝光时刻估计的转角与此口径不同。</p>
<p>数据摘要 SHA-256<br><code id="source"></code></p>
</details>
<noscript>请在浏览器中允许本地脚本以查看这组离线数据。</noscript>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
'use strict'
const el = id => document.getElementById(id)
const data = JSON.parse(el('data').textContent)
const names = ['右前＋左后髋','左前＋右后髋','四个大腿','四个小腿','四个轮轴']
const state = {event:'D1L',lead:'0',stage:'total',mask:31}
const times = {total:'0–400 ms',first:'0–100 ms',last:'100–400 ms'}
const controls = []
function add(parent,key,val,title,sub=''){
  const b=document.createElement('button')
  b.type='button'
  b.dataset[key]=val
  if (sub) {
    const badge=document.createElement('b')
    badge.textContent=val
    b.append(badge)
  }
  b.append(title)
  b.onclick=()=>{
    if (key==='bit') state.mask^=1<<val
    else state[key]=val
    draw()
  }
  parent.append(b)
  controls.push([b,key,val])
}
for(const id of new Set(Object.keys(data.matrix).map(s=>s.split('/')[0])))
  add(el('events'),'event',id,id.includes('L')?'左转':'右转',true)
add(el('leads'),'lead','0','切换时')
add(el('leads'),'lead','100','提前 100 ms')
for(const [k,v] of Object.entries(times)) add(el('stages'),'stage',k,v)
for(const [k,v] of [[0,'全不选'],[15,'仅腿'],[16,'仅轮'],[31,'全选']]) add(el('presets'),'mask',k,v)
names.forEach((name,i)=>{
  const row=document.createElement('div')
  row.className='grid group'
  add(row,'bit',i,name)
  row.insertAdjacentHTML('beforeend','<span id="margin'+i+'"></span><span class="phi" id="phi'+i+'"></span><div><div class="limits"><span id="lo'+i+'"></span><span id="hi'+i+'"></span></div><div class="spread"><i id="span'+i+'"></i><strong id="dot'+i+'"></strong></div></div>')
  el('rows').append(row)
})
function fmt(v){
  return (Math.abs(v)<.0005?'':v>0?'+':'−')+Math.abs(v).toFixed(3)+'°'
}
function set(id,text){el(id).textContent=text}
function span(id,a,b,scale){
  el(id).style.left=(50+a/scale*50)+'%'
  el(id).style.width=(b-a)/scale*50+'%'
}
function draw(){
  const {event,lead,stage,mask}=state
  const {v,effects}=data.matrix[event+'/'+lead][stage]
  const imu=stage==='total'?data.imu[event]:undefined
  const angle=v[mask]
  const range=Math.max(.1,Math.ceil(Math.max(...v.map(Math.abs),Math.abs(imu||0))*10)/10)
  for(const [button,key,val] of controls)
    button.setAttribute('aria-pressed',key==='bit'?!!(mask&(1<<val)):state[key]===val)
  set('caption',event+' · '+times[stage])
  set('count',mask.toString(2).split('1').length-1+' / 5 组')
  set('value',fmt(angle))
  set('delta',fmt(angle-v[0]))
  for(const [id,x] of Object.entries({base:v[0],chosen:angle,all:v[31],imu})){
    set(id,x==null?'未引入':fmt(x))
    span(id+'Bar',Math.min(x||0,0),Math.max(x||0,0),range)
  }
  el('axis').innerHTML='<span>−'+range+'°</span><span>0°</span><span>+'+range+'°</span>'
  set('takeaway',imu==null?'只对照仿真。实机 IMU 参考仅列在 D 组 0–400 ms 窗口。':
    '当前组合减实机为 '+fmt(angle-imu)+'。基线减实机为 '+fmt(v[0]-imu)+'。')
  const scale=Math.max(1e-10,...effects.flat().map(Math.abs))
  effects.forEach(([c,low,high],i)=>{
    const bit=1<<i
    set('margin'+i,fmt(v[mask|bit]-v[mask&~bit]))
    set('phi'+i,fmt(c))
    set('lo'+i,fmt(low))
    set('hi'+i,fmt(high))
    span('span'+i,low,high,scale)
    el('dot'+i).style.left=(50+c/scale*50)+'%'
  })
}
el('source').style.whiteSpace='pre-wrap'
set('source','组合.csv  '+data.hashes[0]+'\n贡献.csv  '+data.hashes[1]+'\n航向.csv  '+data.pin)
draw()
</script>
</body>
</html>
"""


if __name__ == '__main__':
    import sys
    with Path(sys.argv[2]).open('x',encoding='utf-8') as output:
        output.write(render(sys.argv[1]))
