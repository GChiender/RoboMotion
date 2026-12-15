"""Build the offline geometric route atlas from the archived per-map evidence."""
import csv
import json
import math
from itertools import groupby
from pathlib import Path

MODES = ('normal', 'detour', 'blocked', 'isolated', 'reject')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def xy(r, first='x', second='y'):
    return [float(r[first]), float(r[second])]


def ids(text):
    return [int(v) for v in text.split('-')] if text else []


def _maps(folder):
    def load(stem):
        return json.loads((folder / (stem + '.json')).read_bytes())

    shape = load('几何')
    plans = load('预案')
    facts = load('判定')
    require(facts['geometric_only'] and not facts['physics'] and not facts['hardware'], 'wrong study')
    layouts = {}
    for r in rows(folder / '场景.csv'):
        key = r['site']
        g = shape[key]
        require(key not in layouts and len(g['points']) == 3 and len(g['boxes']) == int(r['obstacles'])
                and g['size'] == xy(r, 'width', 'height') and set(plans[key]) == set(MODES), key)
        layouts[key] = dict(site=key, label=r['label'], family=r['family'], size=g['size'],
                            boxes=[b[:4] for b in g['boxes']], nodes=[g['start'], *g['points']], runs={})
    require(set(layouts) == set(shape) == set(plans) and len(layouts) == facts['sites'] == 532
            and len({s['family'] for s in layouts.values()}) == facts['families'] == 123, 'map coverage')

    def grouped(name):
        buckets = {}
        for r in rows(folder / (name + '.csv')):
            k = r['site'], r['mode']
            buckets.setdefault(k, []).append(r)
        return buckets

    paths, visits = grouped('路径'), grouped('站点')
    for r in rows(folder / '任务.csv'):
        site, mode = key = r['site'], r['mode']
        item = layouts[site]
        scene = item['runs']
        require(mode in MODES and mode not in scene, key)
        added = plans[site][mode]['extra']
        ordered = ids(r['order'])
        pending = ids(r['pending'])
        require(sorted(ordered + pending) == [1, 2, 3] and len(ordered) == int(r['visits']), key)
        archived = visits.pop(key, [])
        require([int(t['station']) for t in archived] == ordered and
                all(xy(t) == item['nodes'][i] for i, t in zip(ordered, archived)), key)
        pieces = paths.pop(key, [])
        position = item['nodes'][0]
        legs = []
        margins = []
        distance = 0.
        for _, group in groupby(pieces, key=lambda x: x['action_id']):
            part = list(group)
            phase = int(part[0]['phase'])
            station = int(part[0]['station'])
            line = [position]
            for j, segment in enumerate(part):
                end = xy(segment, 'u', 'v')
                length = math.dist(position, end)
                require(xy(segment) == position and int(segment['part']) == j
                        and int(segment['phase']) == phase and int(segment['station']) == station
                        and math.isclose(length, float(segment['length']), abs_tol=1.e-9), key)
                margins.append(float(segment['margin']))
                distance += length
                line.append(end)
                position = end
            require(position == item['nodes'][station] and phase in (0, 1), key)
            legs.append([phase, station, line])
        home = position == item['nodes'][0]
        outcome = 'refused' if mode == 'reject' else 'stopped' if not home else 'returned' if pending else 'complete'
        require(len(legs) == int(r['legs']) and len(pieces) == int(r['segments'])
                and [l[1] for l in legs] == ordered + ([0] if home and ordered else [])
                and home == bool(int(r['home'])) and r['outcome'] == outcome
                and math.isclose(distance, float(r['distance']), abs_tol=1.e-8), key)
        margin = min(margins, default=None)
        require(margin == (float(r['margin']) if r['margin'] else None), key)
        scene[mode] = dict(outcome=outcome, order=ordered, pending=pending, legs=legs,
                           extra=[e[:4] for e in added], distance=distance, margin=margin,
                           events=int(r['events']), grants=int(r['grants']), stops=int(r['stops']))
    require(not paths and not visits and all(set(v['runs']) == set(MODES) for v in layouts.values()), 'missing tasks')
    require(len(layouts) * len(MODES) == facts['tasks'], 'case total')
    require({r['mode'] for r in facts['profiles']} == set(MODES), 'mode totals')
    for profile in facts['profiles']:
        jobs = [s['runs'][profile['mode']] for s in layouts.values()]
        for outcome in ('complete', 'returned', 'stopped', 'refused'):
            require(sum(job['outcome'] == outcome for job in jobs) == profile[outcome], 'outcome count')
    return list(layouts.values())


def render(root: Path) -> str:
    records = _maps(Path(root) / 'atlas/正式')
    payload = json.dumps(records, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    return PAGE.replace('@DATA@', payload)


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>巡检环境地图册 · P30W</title>
<style>
:root{--ink:#152f3a;--muted:#526b72;--line:#d5e0df;--paper:#fff;--sea:#007867;--blue:#2e5cc3;--warm:#b33914;--ice:#e9f5f1}
*{box-sizing:border-box}body{margin:0;background:#f0f4f3;color:var(--ink);font:14px/1.55 "Segoe UI","PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1300px;margin:auto;padding:24px clamp(16px,3vw,42px) 32px}
header,.row,.modes,.sheet,.stats,.legend,.labels,.choices,.paging,.steps,.route,.thumbs,.head,.rank{display:flex;align-items:center;gap:12px}
header,.row,.paging,.head,.rank{justify-content:space-between}header{margin-bottom:22px}
h1,h2,h3,p,dl,dd,figure{margin:0}h1{font-size:29px;font-weight:760;letter-spacing:.02em}h2{font-size:19px;line-height:1.35}h3{font-size:16px}small,.minor,.caption,footer{color:var(--muted);font-size:13px}.caption{font-size:12px}
.brand{display:flex;align-items:center;gap:13px}.logo{width:48px;height:48px;flex:none}.stats{gap:25px}.stats strong{font:680 24px/1.2 "Segoe UI",sans-serif}.stats>div{padding-left:22px;border-left:1px solid #c4d3d1}.stats small{display:block;margin-top:2px}
button,input,select{font:inherit;color:inherit;min-width:0;border:1px solid #c4d3d4;border-radius:7px;background:white;padding:8px 11px}
button,select,input[type=checkbox]{cursor:pointer}button{white-space:nowrap;font-weight:550}button:hover:not(:disabled){border-color:var(--sea);background:var(--ice);color:#075448}
button[aria-pressed=true],button[aria-pressed=true]:hover{background:var(--ink);color:white;border-color:var(--ink)}
button:disabled{color:#879799;background:#f1f4f4;cursor:default}button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #009688;outline-offset:2px}
label>span{display:block;font-size:12px;color:var(--muted);font-weight:600;margin-bottom:4px}
.filters{display:grid;grid-template-columns:1fr 1.1fr 1.6fr auto;gap:12px;align-items:end}
.filters label{min-width:0}.filters input,.filters select,.filters button{width:100%;height:41px}
#reset{padding:0 16px}.modes{gap:5px;padding:16px 0 13px;flex-wrap:wrap}.modes button{background:transparent;border-color:transparent;padding:7px 16px}.modes button[aria-pressed=true]{background:var(--ink)}
.sheet{align-items:stretch;display:grid;grid-template-columns:minmax(0,1fr) 306px;gap:14px}
article,aside,.strip{background:var(--paper);border:1px solid var(--line);border-radius:14px;min-width:0}
article{padding:17px 20px 13px}aside{padding:18px 19px}.row{gap:8px}.pager{display:flex;gap:6px}.pager button{font-size:17px;padding:3px 11px}
.code{color:var(--sea);font:700 15px monospace;padding-right:6px}.head{align-items:flex-start}.head .minor{margin-top:4px}
#map{display:block;width:100%;height:clamp(330px,34vw,502px);background:#f5f9f8;border-radius:8px;margin:13px 0 10px}
.legend{gap:8px 14px;flex-wrap:wrap;font-size:12px;color:#405f65}.legend i{display:inline-block;width:16px;height:4px;vertical-align:middle;border-radius:1px;margin-right:5px}
.legend .base{background:#91a5ad;height:10px}.legend .obstruct{height:10px;background:repeating-linear-gradient(130deg,#ffc5a0,#ffc5a0 3px,#dc501d 3px,#dc501d 5px)}
label.check{margin-left:auto;cursor:pointer;display:flex;gap:6px;align-items:center}.check input{margin:0;accent-color:var(--sea)}
aside h2{margin:5px 0 6px;font-size:22px}#outcome[data-key=complete]{color:var(--sea)}#outcome[data-key=stopped],#outcome[data-key=refused]{color:var(--warm)}
.result-text{font-size:13px;color:#435a61;min-height:44px}dl{display:grid;grid-template-columns:1fr 1fr;gap:12px 8px;margin:15px 0 13px;padding:14px 0;border-block:1px solid var(--line)}
dt{color:var(--muted);font-size:12px}dd{font-size:19px;line-height:1.4;font-weight:680}dd small{font-size:12px;font-weight:500}
.steps{flex-wrap:wrap;gap:5px;margin-top:7px}.steps button{padding:4px 9px;font-size:13px}.steps button[aria-pressed=true]{background:var(--sea);border-color:var(--sea)}
.route{font-size:14px;font-weight:650;margin:8px 0 2px;letter-spacing:.02em}
#pending{color:#795137;font-size:13px}#pending[data-clear=true]{color:var(--sea)}#legInfo{font-size:12px;color:var(--muted);min-height:23px;margin-top:5px}
.note{background:#edf5f3;color:#39585a;padding:10px 12px;border-radius:8px;font-size:12px;margin-top:10px}
.strip{padding:16px 19px 18px;margin-top:14px}.rank{flex-wrap:wrap;gap:8px}.choices{gap:5px;flex-wrap:wrap}.choices button{padding:5px 10px;font-size:13px}
.thumbs{margin:14px 0 0;align-items:stretch;display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:9px}
.thumb{white-space:normal;display:block;min-width:0;text-align:left;font-size:12px;padding:7px;border-color:var(--line);background:#fcfdfd}
.thumb[aria-pressed=true],.thumb[aria-pressed=true]:hover{background:var(--ice);color:#105045;border-color:var(--sea);box-shadow:inset 0 0 0 1px var(--sea)}
.thumb svg{display:block;height:74px;width:100%;margin-bottom:5px}.thumb span{display:block;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}.thumb b{margin-right:5px;font-family:monospace}
footer{margin-top:17px;font-size:12px}.empty{padding:38px 15px;text-align:center}#empty[hidden],[hidden]{display:none!important}
@media(max-width:960px){.sheet{grid-template-columns:minmax(0,1fr) 275px}.filters{grid-template-columns:1fr 1fr}.stats{gap:12px}.stats>div{padding-left:12px}.thumbs{grid-template-columns:repeat(3,minmax(0,1fr))}#map{height:380px}.modes button{padding:7px 11px}}
@media(max-width:790px){.sheet{grid-template-columns:1fr}#map{height:auto;aspect-ratio:1.45}.stats strong{font-size:20px}header{align-items:flex-start;flex-wrap:wrap}aside dl{grid-template-columns:repeat(4,minmax(0,1fr))}.result-text{min-height:0}h1{font-size:25px}.logo{width:42px;height:42px}.filters label:nth-child(3){grid-column:1 / 3}.filters #reset{grid-column:3;grid-row:2}.filters{grid-template-columns:1fr 1fr 74px}.filters label:nth-child(2){grid-column:2 / 4}}
@media(max-width:560px){main{padding:14px 10px 22px}.stats{justify-content:space-between;width:100%;gap:10px}.stats>div{flex:1}.stats>div:first-child{border-left:0;padding-left:0}
header{margin-bottom:12px}h1{font-size:23px}.minor{font-size:12px}.stats strong{font-size:19px}.stats small{font-size:11px}
.filters{gap:8px;grid-template-columns:1fr 1fr 65px}.filters input,.filters select,.filters #reset{font-size:13px;padding:6px 7px}
.modes{padding:11px 0;gap:4px;display:grid;grid-template-columns:repeat(6,minmax(0,1fr))}
.modes button{font-size:13px;padding:6px 2px;grid-column:span 2;background:#fff;border-color:var(--line)}
.modes button:nth-last-child(-n+2){grid-column:span 3}.modes button[aria-pressed=true]{background:var(--ink);border-color:var(--ink)}.head{align-items:center}.head h2{font-size:16px}
article,aside,.strip{padding:12px}.thumbs{grid-template-columns:repeat(2,minmax(0,1fr))}
#map{margin:11px 0 9px}label.check{margin:0}.legend{gap:7px 11px}aside dl{grid-template-columns:1fr 1fr;margin:11px 0;padding:10px 0;gap:9px}dd{font-size:17px}.choices button{font-size:12px;padding:4px 7px}}
</style></head>
<body><main>
<header>
 <div class="brand"><svg class="logo" viewBox="0 0 48 48" aria-hidden="true">
  <rect width="48" height="48" rx="12" fill="#0d373e"/><path d="M13 33V15h20v18H23" fill="none" stroke="#83ead2" stroke-width="2.7" stroke-linejoin="round"/>
  <g fill="#fff"><circle cx="13" cy="33" r="3.5"/><circle cx="33" cy="15" r="3.5"/><circle cx="23" cy="33" r="3.5"/></g>
 </svg><div><h1>巡检环境地图册</h1><p class="minor">P30W · 离线几何仿真 · 无动力学及实机验证</p></div></div>
 <div class="stats" id="stats"></div>
</header>
<div class="filters">
 <label><span>环境类别</span><select id="family"></select></label>
 <label><span>搜索场地</span><input type="search" id="search" placeholder="编号或名称" autocomplete="off"></label>
 <label><span id="siteCount">场地</span><select id="site"></select></label>
 <button id="reset">重置</button>
</div>
<nav id="modes" class="modes" aria-label="工况"></nav>
<div class="sheet" id="detail">
 <article>
  <div class="head"><div><h2><span id="code" class="code"></span><span id="title"></span></h2><p class="minor" id="dimensions"></p></div>
    <div class="pager"><button id="prev" aria-label="上一场地">←</button><button id="next" aria-label="下一场地">→</button></div></div>
  <figure>
   <svg id="map" role="img" xmlns="http://www.w3.org/2000/svg"></svg>
   <figcaption class="legend"><span><i class="base"></i>固定障碍</span><span><i class="obstruct"></i>新增阻断</span>
    <span><i style="background:var(--sea)"></i><span id="firstLeg">原工单</span></span><span><i style="background:var(--blue)"></i>重派工单</span>
    <label class="check"><input type="checkbox" id="overlay">正常路线（虚线）</label></figcaption>
  </figure>
 </article>
 <aside aria-live="polite">
  <div class="row"><b class="minor">调度结果</b><span class="caption" id="modeName"></span></div>
  <h2 id="outcome"></h2><p class="result-text" id="reason"></p>
  <dl id="metrics"></dl>
  <b class="minor">签收顺序</b><div id="order" class="route"></div><div id="pending"></div>
  <nav class="steps" id="steps" aria-label="查看分段"></nav><div id="legInfo"></div>
  <p class="note" id="policy"></p>
 </aside>
</div>
<div class="empty" id="empty" hidden>当前筛选没有符合条件的场地，请更改搜索词或重置。</div>
<section class="strip">
 <div class="rank"><h3>同工况浏览</h3><div id="choices" class="choices" aria-label="按调度结果筛选"></div></div>
 <div id="thumbs" class="thumbs"></div>
</section>
<footer>地图采用米制平面坐标。站点数字沿用原始编号，H 是起点和返航点。中心线按 0.8 m 最小净空规划，未计制动、姿态和坡度。按顺序模拟端点签收，不代表真实识别或驻停。五种工况共用同一批布局。途中堵路、下一站封闭和回程隔断均在首站签收后生效，已走路线可能穿过后加的障碍。</footer>
</main>
<script id="payload" type="application/json">@DATA@</script>
<script>
'use strict'
const el=id=>document.getElementById(id)
const maps=JSON.parse(el('payload').textContent)
const labels={normal:'正常巡检',detour:'途中堵路',blocked:'下一站封闭',isolated:'回程隔断',reject:'出发前拒绝'}
const explanations={
 normal:'按三个站点的可行顺序规划折线，比较路长后派单。',
 detour:'首站签收后，在原路线增加边长 0.1 m 的阻断，撤单后重新规划。',
 blocked:'首站签收后，封闭原定下一站，检查能否单独返航。',
 isolated:'首站签收后，封闭原定下一站，并在当前位置和起点之间添加隔断。',
 reject:'出发前已知存在隔断。未下发移动指令，仍处于起点。'}
const outcomes={complete:'全部签收并返航',returned:'未完成，已返航',stopped:'原地停止',refused:'拒绝出发'}
const brief={complete:'完成',returned:'提前返航',stopped:'停止',refused:'拒绝'}
const city=el('site'), family=el('family'), query=el('search'), overlay=el('overlay')
const categories=[...new Set(maps.map(s=>s.family))]
family.add(new Option('全部类别',''))
for(const f of categories)family.add(new Option(f,f))
const start='V708'
let site=start,mode='detour',outcome='',choice=-1,active=[],item
const text=(id,value)=>{el(id).textContent=value}
const met=x=>x.toFixed(2)
function button(label,selected,fn){
 const b=document.createElement('button')
 b.type='button';b.textContent=label;b.setAttribute('aria-pressed',selected?'true':'false');b.onclick=fn
 return b
}
function stat(n,label){return '<div><strong>'+n+'</strong><small>'+label+'</small></div>'}
el('stats').innerHTML=stat(maps.length,'场地布局')+stat(categories.length,'环境类别')+stat(Object.keys(labels).length,'工况')+stat(maps.reduce((n,x)=>n+Object.keys(x.runs).length,0),'调度试验')
for(const [k,label] of Object.entries(labels)){
 const b=button(label,false,()=>{mode=k;outcome='';refresh()})
 b.dataset.mode=k
 el('modes').append(b)
}
const teal='#007867',blue='#2c59c4',orange='#d74911'
const fmt=x=>Math.round(x*100)/100
function graphic(s,small=false){
 const r=s.runs[mode], [w,h]=s.size
 const mobile=innerWidth<=560
 const W=small?160:mobile?450:800,H=small?85:mobile?310:462
 const pad=small?4:mobile?22:30
 const scale=Math.min((W-2*pad)/w,(H-2*pad)/h)
 const left=(W-w*scale)/2, top=(H-h*scale)/2, end=H-top
 const X=x=>fmt(left+x*scale),Y=y=>fmt(end-y*scale)
 const pt=([x,y])=>X(x)+','+Y(y)
 const point=(p,radius,attrs)=>'<circle cx="'+X(p[0])+'" cy="'+Y(p[1])+'" r="'+radius+'" '+attrs+'/>'
 const lines=(line,color,size,props='')=>'<polyline points="'+line.map(pt).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="'+size+'" stroke-linejoin="round" stroke-linecap="round" '+props+'/>'
 const rectangle=([x,y,u,v],props)=>'<rect x="'+X(x)+'" y="'+Y(v)+'" width="'+fmt((u-x)*scale)+'" height="'+fmt((v-y)*scale)+'" '+props+'/>'
 const label=(x,y,msg,extra='')=>'<text x="'+x+'" y="'+y+'" text-anchor="middle" font-family="Arial,sans-serif" '+extra+'>'+msg+'</text>'
 let result=rectangle([0,0,w,h],'fill="#fff" stroke="#93acaf" stroke-width="1.3"')
 if(!small){
  result+='<defs><pattern id="hazard" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#ffdfbb"/><path d="M0 0V6" stroke="#e65720" stroke-width="3"/></pattern></defs>'
  for(let a=0;a<2;a++){
   const max=a?h:w
   for(let i=0;i<max;i++){
    if(i>0)result+=lines(a?[[0,i],[w,i]]:[[i,0],[i,h]],i%2?'#eef2f2':'#dbe6e5',1)
    if(i%2===0&&(!a||i!==0))result+=label(a?X(0)-13:X(i),a?Y(i)+4:end+16,i,'fill="#60777d" font-size="12"')
   }
  }
  result+=label(X(w),end+16,'m','fill="#60777d" font-size="12"')
 }
 for(const b of s.boxes)result+=rectangle(b,'class="fixed" fill="#91a5ad" stroke="#67848d" stroke-width="'+(small?.5:1)+'"')
 if(!small&&overlay.checked&&mode!=='normal'){
  for(const leg of s.runs.normal.legs)result+=lines(leg[2],'#7b8497',2.4,'class="reference" stroke-dasharray="5 5"')
 }
 const arrows=[]
 for(const [n,[phase,station,path]] of r.legs.entries()){
  let color=phase?blue:teal
  const selected=small||choice<0||choice===n
  let props='class="segment" data-leg="'+n+'" opacity="'+(selected?1:.19)+'"'
  const size=small?1.8:choice===n?5.8:4.2
  if(phase===1&&station===0&&r.outcome==='returned'){
   // Return may retrace the first leg. Give the outbound stroke a visible border.
   if(!small&&choice<0)result+=lines(r.legs[0][2],teal,8,'opacity=".72"')
  }
  result+=lines(path,color,size,props)
  if(!small&&selected){
   let best=0,cx,cy,angle
   for(let i=1;i<path.length;i++){
    let [x,y]=path[i-1],[u,v]=path[i],len=Math.hypot(u-x,v-y)*scale
    if(len>best){
     best=len;cx=X(x+(u-x)*.62);cy=Y(y+(v-y)*.62);angle=Math.atan2(y-v,u-x)*180/Math.PI
    }
   }
   if(best>38)arrows.push('<path d="M-6 -6 L4 0 L-6 6" fill="none" stroke="'+color+'" transform="translate('+cx+' '+cy+') rotate('+angle+')" stroke-linecap="round" stroke-linejoin="round" stroke-width="3"/>')
  }
 }
 result+=arrows.join('')
 const danger=new Set()
 for(const box of r.extra){
  const [x,y,u,v]=box
  if(Math.max(u-x,v-y)<.5){
   if(!small)result+=point([(x+u)/2,(y+v)/2],10,'fill="#ffd9be" stroke="'+orange+'" stroke-dasharray="3 2"')
   s.nodes.forEach(([a,b],i)=>{if(x<=a&&a<=u&&y<=b&&b<=v)danger.add(i)})
  }
  result+=rectangle(box,'class="extra" stroke="'+orange+'" stroke-width="'+(small?1:2.7)+'" fill="'+(small?orange:'url(#hazard)')+'"')
 }
 s.nodes.forEach((p,i)=>{
  const used=!i||r.order.includes(i)
  const color=danger.has(i)?orange:i===0?'#152f3a':used?teal:'#68797e'
  const radius=small?2.4:mobile?10:13
  if(!small&&danger.has(i))result+=point(p,radius+5,'fill="none" stroke="'+orange+'" stroke-width="3" stroke-dasharray="4 3"')
  result+=point(p,radius,'class="node" data-id="'+i+'" fill="'+(used?color:'#fff')+'" stroke="'+(used?'#fff':color)+'" stroke-width="'+(small?1:2.3)+'" '+(used?'':'stroke-dasharray="4 2"'))
  if(!small)result+=label(X(p[0]),Y(p[1])+4.7,i||'H','font-weight="700" font-size="14" fill="'+(used?'white':color)+'"')
 })
 return {view:'0 0 '+W+' '+H,body:result}
}
function draw(){
 if(!item)return
 const g=graphic(item)
 const svg=el('map')
 svg.setAttribute('viewBox',g.view)
 svg.setAttribute('aria-label',site+' '+item.label+' '+labels[mode]+' '+outcomes[item.runs[mode].outcome])
 svg.innerHTML=g.body
 const r=item.runs[mode],step=r.legs[choice]
 let note=r.legs.length?'选择一段可高亮路线。空心表示未签收。':'本工况无移动路线。'
 if(step){
  const path=step[2],length=path.slice(1).reduce((d,[x,y],i)=>d+Math.hypot(x-path[i][0],y-path[i][1]),0)
  note=(step[0]?'重派工单':'原工单')+' · '+(step[1]?'至 '+step[1]+' 站':'返航')+' · '+met(length)+' m'
 }
 text('legInfo',note)
 for(const b of el('steps').children)b.setAttribute('aria-pressed',String(Number(b.dataset.leg)===choice))
}
function show(){
 item=active.find(x=>x.site===site)
 el('detail').hidden=!item;el('empty').hidden=!!item;el('thumbs').replaceChildren()
 if(!item)return
 city.value=site
 const i=active.indexOf(item)
 el('prev').disabled=i===0;el('next').disabled=i+1===active.length
 text('code',site);text('title',item.label)
 text('dimensions',item.family+'　·　'+item.size.join(' × ')+' m　·　'+item.boxes.length+' 处固定障碍')
 text('modeName',labels[mode])
 text('firstLeg',mode==='reject'||mode==='normal'?'原工单':'阻断前行程')
 overlay.disabled=mode==='normal'
 const r=item.runs[mode]
 text('outcome',outcomes[r.outcome]);el('outcome').dataset.key=r.outcome
 text('reason',explanations[mode])
 const dist=r.distance-item.runs.normal.distance
 text('policy',r.events+' 个调度事件，'+r.grants+' 次动作许可。'+({
  complete:mode==='normal'?'三站与返航均已签收。':'重派成功。相比正常路线'+(Math.abs(dist)<.005?'路长相同。':(dist>0?'多走 ':'少走 ')+met(Math.abs(dist))+' m。'),
  returned:'剩余站点未签收，重派工单仅执行返航。',
  stopped:'未找到可用返航路线，停在已签收站点，保留未完成任务。',
  refused:'起点与目标间存在隔断，未出发，不计作返航。'
 })[r.outcome])
 const metric=(k,val,unit='')=>'<div><dt>'+k+'</dt><dd>'+val+' <small>'+unit+'</small></dd></div>'
 el('metrics').innerHTML=metric('几何路长',met(r.distance),'m')+metric('已签收',r.order.length,'/ 3 站')+
  metric('中心线净空',r.margin===null?'—':met(r.margin),r.margin===null?'':'m')+metric('新增阻断',r.extra.length,'处')
 const track=['起点',...r.order.map(n=>n+' 站')]
 if(r.outcome==='complete'||r.outcome==='returned')track.push('返航')
 text('order',track.join(' → '));text('pending',r.pending.length?'待完成　'+r.pending.join('、')+' 站':'无待完成站点')
 el('pending').dataset.clear=String(!r.pending.length)
 choice=-1;el('steps').replaceChildren()
 if(r.legs.length){
  for(let j=-1;j<r.legs.length;j++){
   const b=button(j===-1?'全程':r.legs[j][1]?'至 '+r.legs[j][1]:'返航',j===-1,()=>{choice=j;draw()})
   b.dataset.leg=j;el('steps').append(b)
  }
 }
 draw()
 const start=Math.max(0,Math.min(i-2,active.length-6))
 for(const s of active.slice(start,start+6)){
  const g=graphic(s,true)
  const b=button('',s===item,()=>{site=s.site;show()})
  b.className='thumb';b.dataset.site=s.site;b.title=s.label
  b.innerHTML='<svg viewBox="'+g.view+'" aria-hidden="true">'+g.body+'</svg><span><b></b></span><span class="minor"></span>'
  b.querySelector('b').textContent=s.site;b.querySelector('span').append(s.label)
  b.lastChild.textContent=brief[s.runs[mode].outcome];el('thumbs').append(b)
 }
}
function refresh(){
 const term=query.value.trim().toLowerCase()
 const matching=maps.filter(s=>(!family.value||s.family===family.value)&&
   (s.site+' '+s.label+' '+s.family).toLowerCase().includes(term))
 for(const b of el('modes').children)b.setAttribute('aria-pressed',String(b.dataset.mode===mode))
 el('choices').replaceChildren()
 for(const [key,label] of Object.entries({'':'全部',...brief})){
  const count=matching.filter(s=>!key||s.runs[mode].outcome===key).length
  const b=button(label+' '+count,key===outcome,()=>{outcome=key;refresh()})
  b.disabled=!count;b.dataset.outcome=key;el('choices').append(b)
 }
 active=matching.filter(s=>!outcome||s.runs[mode].outcome===outcome)
 if(!active.some(x=>x.site===site))site=active.length?active[0].site:''
 city.replaceChildren(...active.map(s=>new Option(s.site+' · '+s.label,s.site)))
 text('siteCount','场地 · '+active.length+' 图')
 city.disabled=!active.length
 show()
}
family.onchange=()=>{outcome='';refresh()}
query.oninput=()=>{outcome='';refresh()}
city.onchange=()=>{site=city.value;show()}
overlay.onchange=draw
el('prev').onclick=()=>{site=active[active.indexOf(item)-1].site;show()}
el('next').onclick=()=>{site=active[active.indexOf(item)+1].site;show()}
el('reset').onclick=()=>{query.value='';family.value='';outcome='';site=start;mode='detour';overlay.checked=false;refresh()}
window.addEventListener('resize',draw)
refresh()
</script></body></html>'''
