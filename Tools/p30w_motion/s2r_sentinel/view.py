"""Offline timing explorer. Read only the three audited, unaggregated CSVs."""
import csv
import json
import math
from pathlib import Path

SITES = {f"N41{k}" for k in range(1, 9)} - {"N417"}
LAGS = (0, 600, 1000, 1400, 1500, 1600, 1700, 1800, 2000)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def number(x):
    if x == "":
        return None
    value = float(x)
    require(math.isfinite(value), "not finite")
    return int(value) if value.is_integer() else value


def rows(path, name):
    with (path / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def key(row):
    require(row["site"] in SITES and row["layout"] in ("base","new"), "scope")
    return row["site"], row["layout"], row["kind"]


def merge(seq, t):
    if seq and seq[-1][1] == t:
        seq[-1][1] += 20
    else:
        seq.append([t, t+20])


def collect(directory):
    records = {}
    numeric = ("lead_ms early_ms reserve_ms received_ms visual_ms entry_ms deny_ms zero_ms "
               "change_mit stable_ms overlap_ms high_ms two_pass accepted hold_ms episodes "
               "appearance_ms expected_ms all_still holds resume_ms").split()
    for row in rows(directory, "任务"):
        k = key(row)
        require(k not in records, "duplicate task")
        require(row["side"] in ("plus", "minus", "clear") and
                row["sensor"] in ("wide", "native", "screen"), "selector")
        r = {n: number(row[n]) for n in numeric}
        require(r["accepted"] in (0,1) and r["two_pass"] in (0,1), "bad outcome")
        r.update({k: row[k] for k in ("site","layout","sensor","side","reason")})
        r.update(events=[], trace=[], radar=[], visual=[], overlap=[])
        records[k] = r
    require(len(records)==152 and {k[0] for k in records}==SITES, "missing tasks")
    for row in rows(directory, "入区"):
        events = records[key(row)]["events"]
        require(int(row["event"]) == len(events)+1, "entry order")
        events.append([number(row[n]) for n in ("start","end","overlap","still")])
    for row in rows(directory, "时序"):
        r = records[key(row)]
        t = int(row["t"])
        require(t == len(r["trace"])*20, "20 ms timeline")
        r["trace"].append(round(number(row["speed"])*1000, 2))
        if int(row["range_received"]):
            merge(r["radar"], t)
        if int(row["rgb"]) or int(row["early_alarm"]):
            merge(r["visual"], t)
        if number(row["overlap_ms"]) > 0:
            merge(r["overlap"], t)
    for r in records.values():
        require(r["trace"] and len(r["events"])==r["episodes"] and
                sum(e[2] for e in r["events"]) == r["overlap_ms"], "entries")
        for col, n in (("radar","received_ms"), ("visual","visual_ms"), ("events","entry_ms")):
            require((r[col][0][0] if r[col] else None)==r[n], "first "+col)
    # Verify a necessary condition fails on every routed map. Never infer that a
    # successful trial, or a selection in the viewer, gives dispatch permission.
    required = {(side,t) for side in ("plus","minus") for t in LAGS} | {("clear",0)}
    for site in SITES:
        tests = [r for r in records.values() if r["site"]==site and
                 r["sensor"]=="wide" and r["layout"]=="new"]
        successful = {(r["side"],r["lead_ms"]) for r in tests if r["accepted"]}
        require(not required.issubset(successful), "review preflight claim")
    return list(records.values())


def html(data):
    payload=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    return PAGE.replace("DATA_HERE",payload.replace("<",r"\u003c"))


def render(root: Path) -> str:
    return html(collect(root/"核验"))


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; connect-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>P30W · 路口横穿时序复盘</title>
<style>
:root{--ink:#153237;--muted:#53676a;--rule:#cfdbd8;--paper:#f5f7f4;--ok:#007365;--red:#af3b29;--amber:#925008;--blue:#245e99}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
header{background:#102f35;color:white}
header>div,main{margin:auto;width:min(1360px,94%)}
header>div,nav,.flex{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header>div{padding:22px 0}
h1,h2,p{margin:0}
h1{font-size:clamp(21px,3vw,32px);font-weight:650;letter-spacing:.04em}
h2{font-size:17px}
strong{font-size:20px}
small,.muted,.legend{color:var(--muted);font-size:13px}
header small{letter-spacing:.12em;color:#abe8d7}
#decision{border-left:3px solid #ffad7c;padding-left:15px}
#decision p{color:#dbe7e3;font-size:14px}
nav{padding:16px 0}
button,select{font:inherit;color:inherit;min-height:44px;cursor:pointer}
select{background:white;padding:4px 9px;border:1px solid #95a9a7;border-radius:5px;margin-left:7px}
button{border:0;background:none}
button:hover{background:#ecf4f2}
button:active{transform:translateY(1px)}
:focus-visible{outline:3px solid #2085e7;outline-offset:-3px}
#choices{display:flex;flex-wrap:wrap;gap:12px}
#grid{display:grid;grid-template-columns:minmax(440px,47fr) minmax(470px,53fr);border:1px solid var(--rule);border-radius:8px;background:white;overflow:hidden}
section{padding:18px;min-width:0}
#results{border-right:1px solid var(--rule)}
#table{margin-top:12px}
.trial,.head{display:grid;width:100%;grid-template-columns:1fr .76fr .83fr 1.36fr 1.12fr;align-items:center;text-align:right;gap:6px;font-size:14px;padding:0 7px}
.trial{position:relative;border-top:1px solid #e0e8e5}
.trial[aria-pressed=true]{background:#e0efe9;box-shadow:inset 4px 0 var(--ok)}
.head{color:var(--muted);font-size:12px;min-height:34px;background:#f2f5f4}
.head span:first-child,.trial span:first-child{text-align:left}
.delta{display:flex;position:relative;align-items:center;justify-content:center;isolation:isolate;height:30px}
.delta:before{content:"";position:absolute;height:80%;left:50%;width:1px;background:#8ba6a6;z-index:-1}
.delta i{position:absolute;height:68%;z-index:-1}
.ok{color:var(--ok)}
.late{color:var(--red)}
.wait{color:var(--amber)}
.legend{margin:8px 0 0}
#status{font-size:16px;font-weight:bold}
#timing{margin:16px 0 9px;display:grid;grid-template-columns:auto 1fr;gap:6px 14px;font-size:13px}
.line{position:relative;min-height:20px;background:repeating-linear-gradient(90deg,#f2f6f4 0,#f2f6f4 calc(20% - 1px),#cfdbd8 calc(20% - 1px),#cfdbd8 20%)}
.band{height:60%;position:absolute;top:20%;min-width:2px;border-radius:2px}
.zero,.cursor{position:absolute;top:0;bottom:0;border-left:1px dashed #8f3b2e;pointer-events:none}
.cursor{border-left:1px solid #102f35}
#duration{grid-column:2;display:flex;justify-content:space-between;font-size:12px;color:var(--muted)}
canvas{width:100%;height:55px;display:block}
input[type=range]{margin:0;min-height:30px;min-width:0;width:100%;accent-color:var(--ok)}
#readout{font-size:13px;text-align:right;margin-bottom:12px}
#jump{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}
#jump button{border:1px solid var(--rule);border-radius:5px;font-size:13px;padding:5px 2px}
#jump b{display:block;font-size:14px}
button:disabled{cursor:default;color:var(--muted)}
#events{margin:12px 0;font-size:13px}
#events div{padding:4px 0;border-bottom:1px solid #d8e2df}
#why{border-left:3px solid #607b7d;background:#f2f5f3;padding:10px;font-size:14px}
footer{padding:15px 0 28px;font-size:13px;color:var(--muted)}
#blocked{padding:35px;background:white;border-left:4px solid var(--red)}
[hidden]{display:none!important}
@media(max-width:1040px){#grid{grid-template-columns:1fr}#results{border:0;border-bottom:1px solid var(--rule)}}
@media(max-width:560px){section{padding:11px}#choices{gap:8px;font-size:13px}select{margin-left:4px;padding:5px}#decision p{font-size:12px}.trial,.head{font-size:12px;gap:2px;padding:0 3px;grid-template-columns:1fr .68fr .85fr 1fr 1.08fr}.head{font-size:11px}#jump{grid-template-columns:repeat(2,1fr)}#duration{font-size:11px}#timing{gap:6px 8px}#readout{text-align:left}}
</style>
</head><body>
<header><div><div><small>P30W / 离线巡检仿真</small><h1>路口横穿与停车时序</h1></div>
<div id="decision"><strong>严格调度 · 8 张地图均拒绝</strong><p>7 张未通过全部必测工况，N417 无可用路线。</p></div></div></header>
<main><nav><div id="choices"><label>地图<select id="site"></select></label><label>横穿方向<select id="side"><option value="minus">负向 −</option><option value="plus">正向 ＋</option><option value="clear">空场对照</option></select></label></div>
<p id="summary" aria-live="polite"></p></nav>
<div id="blocked" hidden><h2>N417 无可用路线</h2><p>规划阶段已退回。此图没有压力试验或停车记录。</p></div>
<div id="grid"><section id="results"><div class="flex"><h2>提前出现与停稳余量</h2><small>单位为毫秒</small></div>
<div id="table"></div><p class="legend">点选一行查看时序。提前量指目标在既定横穿前出现的时间。余量为首次入区减停稳时刻，负值表示停稳过晚。条形以零为中心，左右各 1500 ms。</p>
<p class="legend">“许可重叠”指占道时底层仍许可运动的累计时长。状态列优先显示超时或许可重叠，详情保留其他失败原因。</p></section>
<section id="detail"><div class="flex"><h2 id="title"></h2><span id="status"></span></div>
<p id="context" class="legend"></p><div id="timing"></div><div id="readout" aria-live="polite"></div>
<div class="legend">事件时刻（毫秒） · 点选可跳至最近采样</div><div id="jump"></div><div id="events"></div><div id="why"></div></section></div>
<footer>仅供仿真复盘。时间轴展示事件附近的 20 ms 采样，入区与重叠时长按 0.5 ms 复核。MIT 变化取相对同图空场的首次差异。横穿目标为无反力圆盘。扩展测距是假设的 3.4 m 全向通道，受墙体遮挡。限幅配置只在路径横向 ±1.32 m 内追加测距。原通道始终保留。停稳要求连续 500 ms，净空要求连续 2 s，停等上限为 8 s。单条试验通过不能解除地图调度限制。</footer></main>
<script>
'use strict'
const rows=DATA_HERE
"""
PAGE += r"""
const $=k=>document.getElementById(k)
const fmt=x=>x==null?'—':String(x)
const signed=x=>x==null?'—':(x>0?'+':'')+x
const names={native:'原测距',wide:'扩展',screen:'限幅'}
const label=r=>r.layout==='base'?'旧基线':names[r.sensor]
const state=r=>r.accepted?['通过','ok']:r.reason==='hold_timeout'?['停等超时','wait']:
    (r.overlap_ms||r.high_ms)?['许可重叠','late']:r.reserve_ms<0?['停稳晚','late']:
    r.reason==='geometry_outside_arrival'?['到点偏差','late']:['未通过','late']
let cases=[],active
for(let n=411;n<=418;n++)$('site').add(new Option('N'+n,'N'+n))
function refresh(){
    const id=$('site').value,side=$('side').value
    cases=rows.filter(r=>r.site===id&&r.side===side)
    const none=cases.length===0
    $('grid').hidden=none
    $('blocked').hidden=!none
    $('side').disabled=none
    if(none){$('summary').textContent='调度退回 · 无路线';return}
    cases.sort((a,b)=>(a.layout==='base'?-1:a.sensor==='wide'?0:1)-
                     (b.layout==='base'?-1:b.sensor==='wide'?0:1)||a.lead_ms-b.lead_ms)
    $('summary').textContent='本组通过 '+cases.filter(r=>r.accepted).length+' / '+cases.length+
       '　·　停等超时 '+cases.filter(r=>r.reason==='hold_timeout').length+' 条'
    $('table').innerHTML='<div class="head"><span>配置</span><span>提前量</span><span>许可重叠</span><span style="text-align:center">停稳余量</span><span>结果</span></div>'
    for(const r of cases){
        const el=document.createElement('button'),[result,color]=state(r),s=r.reserve_ms
        const bar=s==null?'':'<i style="'+(s<0?'right:50%;background:#fac5bc':'left:50%;background:#90ddca')+
                ';width:'+Math.min(Math.abs(s)/30,50)+'%"></i>'
        el.className='trial'
        el.innerHTML='<span>'+label(r)+'</span><span>'+fmt(r.side==='clear'?null:r.lead_ms)+'</span><span>'+fmt(r.overlap_ms)+
            '</span><span class="delta">'+bar+signed(s)+'</span><b class="'+color+'">'+result+'</b>'
        el.onclick=()=>{choose(r);if(innerWidth<1041)$('detail').scrollIntoView({block:'start'})}
        $('table').append(el)
    }
    const pick=cases.find(r=>r.sensor==='wide'&&r.accepted)||cases.find(r=>r.sensor==='wide'&&r.lead_ms>0)||cases[0]
    choose(pick)
}
function choose(r){
    active=r
    document.querySelectorAll('.trial').forEach((el,i)=>el.setAttribute('aria-pressed',String(cases[i]===r)))
    const [outcome,color]=state(r),empty=r.side==='clear'
    $('title').textContent=label(r)+(r.sensor==='native'||r.layout==='base'?'':'测距')+' · '+(empty?'空场':'提前 '+r.lead_ms+' ms')
    $('status').textContent=outcome
    $('status').className=color
    const end=r.trace.length*20, start=empty?0:Math.max(0,Math.floor((r.appearance_ms-750)/1000)*1000)
    $('context').textContent=empty?'未设置横穿目标。下方为完整观测窗口。':
        '虚线标注首次入区。否决'+(r.early_ms<0?'滞后 ':'提前 ')+Math.abs(r.early_ms)+' ms，停稳余量 '+signed(r.reserve_ms)+' ms。'
    const pct=t=>Math.max(0,Math.min(100,100*(t-start)/(end-start)))
    const window=$('timing')
    window.replaceChildren()
    function track(name,bands,paint){
        const title=document.createElement('div'),line=document.createElement('div')
        title.textContent=name
        line.className='line'
        for(const [a,b] of bands){
            if(b<=start||a>=end)continue
            const tick=document.createElement('i')
            tick.className='band'
            tick.style.cssText='left:'+pct(a)+'%;width:'+(pct(b)-pct(a))+'%;background:'+paint
            tick.title=name+' '+a+'–'+b+' ms'
            line.append(tick)
        }
        if(r.entry_ms!=null){
            const z=document.createElement('i')
            z.className='zero'
            z.style.left=pct(r.entry_ms)+'%'
            line.append(z)
        }
        const c=document.createElement('i')
        c.className='cursor'
        line.append(c)
        window.append(title,line)
        return line
    }
    const ruler=document.createElement('div')
    ruler.id='duration'
    for(let k=0;k<=5;k++){
        const el=document.createElement('span')
        el.textContent=Number(((start+(end-start)*k/5)/1000).toFixed(2))+'s'
        ruler.append(el)
    }
    window.append(ruler)
    track('测距否决',r.radar,'#346ba1')
    track('视觉预警',r.visual,'#708baf')
    track('实际占道',r.events,'#b16110')
    track('许可重叠',r.overlap,'#c24128')
    const line=track('机身速度',[],'')
    const curve=document.createElement('canvas')
    curve.width=1200
    curve.height=140
    curve.setAttribute('aria-label','机身平面速度，纵轴 0 到 200 毫米每秒')
    line.append(curve)
    const ctx=curve.getContext('2d')
    ctx.beginPath()
    ctx.moveTo(0,140)
    for(let k=start/20;k<r.trace.length;k++)ctx.lineTo(pct(k*20)*12,140-r.trace[k]*.69)
    ctx.lineTo(1200,140)
    ctx.fillStyle='rgba(0,115,101,.18)'
    ctx.fill()
    ctx.strokeStyle='#007365'
    ctx.lineWidth=3
    ctx.stroke()
    const input=document.createElement('input'),l=document.createElement('label')
    l.htmlFor='seek'
    l.textContent='移动游标'
    input.id='seek'
    input.type='range'
    input.min=start
    input.max=end-20
    input.step=20
    window.append(l,input)
    function move(t){
        input.value=Math.round(t/20)*20
        const at=Number(input.value)
        window.querySelectorAll('.cursor').forEach(line=>line.style.left=pct(at)+'%')
        $('readout').textContent='采样 '+at+' ms　·　速度 '+r.trace[at/20].toFixed(1)+' mm/s　·　'+
            (r.events.some(([a,b])=>a<=at&&at<b)?'占道中':'未占道')
    }
    input.oninput=()=>move(input.value)
    $('jump').replaceChildren()
    for(const [text,ms] of [['目标出现',r.appearance_ms],['测距否决',r.received_ms],['视觉预警',r.visual_ms],
           ['首次否决',r.deny_ms],['MIT 变化',r.change_mit],['指令归零',r.zero_ms],['首次停稳',r.stable_ms],['首次入区',r.entry_ms]]){
        const b=document.createElement('button')
        b.innerHTML=text+'<b>'+fmt(ms)+'</b>'
        b.title=text+'时间（毫秒），跳至最接近的 20 ms 采样'
        b.disabled=ms==null||ms<start||ms>=end
        b.onclick=()=>move(ms)
        $('jump').append(b)
    }
    move(r.entry_ms??3000)
    $('events').replaceChildren()
    for(const [i,[a,b,over,still]] of r.events.entries()){
        const el=document.createElement('div')
        el.textContent='入区 '+(i+1)+'　'+a+' – '+b+' ms　·　'+(still?'已停稳':'未停稳')+'　·　许可重叠 '+over+' ms'
        $('events').append(el)
    }
    const notes=[]
    if(r.reason==='hold_timeout')notes.push('触发 8 s 停等超时，累计停等 '+r.hold_ms+' ms')
    if(r.reason==='geometry_outside_arrival')notes.push('到点几何检查失败')
    if(r.overlap_ms>0||r.high_ms>0)notes.push('占道时底层、上层仍许可运动的时长分别为 '+r.overlap_ms+'、'+r.high_ms+' ms')
    if(r.reserve_ms<0)notes.push('首次入区后 '+(-r.reserve_ms)+' ms 才停稳')
    if(!r.all_still)notes.push('有入区事件未满足连续停稳条件')
    if(!empty&&!r.two_pass)notes.push('未核实两轮入区')
    if(empty&&r.holds)notes.push('空场触发停等')
    if(!notes.length)notes.push(r.accepted?'本次通过所有单条核验条件':'未满足全部核验条件')
    $('why').textContent=notes.join('。')+'。'
}
$('site').onchange=$('side').onchange=refresh
refresh()
</script></body></html>"""
