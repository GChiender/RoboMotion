"""Rebuild the portable SR9 patrol review from the approved local evidence only."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ARMS = ('prior', 'brake', 'gray')
COLUMNS = ('entry_ms', 'deny_ms', 'delay_ms', 'zero_ms', 'stable_ms',
           'stable_from_deny_ms', 'overlap_ms', 'peak_mm', 'empty_stop',
           'resume_ms', 'strict', 'clean', 'home_mm', 'end_ms', 'signed', 'stopped')


def ensure(condition, context):
    if not condition:
        raise ValueError(context)


def records(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def values(r):
    return {k: None if not r[k] else round(float(r[k]), 3)
            if k in ('peak_mm', 'home_mm') else int(r[k]) for k in COLUMNS}


def read(root):
    maps = json.loads((root/'地图/地图.json').read_text(encoding='utf-8'))
    ensure(sorted(maps) == [f'N{i}' for i in range(401,425)], 'maps')
    book = {}
    series = {}
    for r in records(root/'核验/过程.csv'):
        series.setdefault((r['site'],r['arm']), []).append(r)
    for r in records(root/'核验/任务.csv'):
        key, arm = r['site'], r['arm']
        spec = maps[key]
        item = book.setdefault(key, {**{k:spec[k] for k in ('size','start','boxes','points','name')},
                                     'kind':r['kind'],'start_ms':int(r['start_ms']),'runs':{},'m57':{}})
        ensure(item['kind']==r['kind'] and int(r['start_ms'])==item['start_ms'] and
               arm in ARMS and arm not in item['runs'], key)
        raw = series.pop((key,arm))
        t0 = item['start_ms']
        ensure([int(x['t']) for x in raw] == list(range(t0,t0+10001,20)), 'window')
        v = values(r)
        ensure(v['entry_ms']==next((int(x['t']) for x in raw if x['occupied']=='1'),None),'entry')
        ensure(v['deny_ms']==next((int(x['t']) for x in raw if x['permit']=='0'),None),'deny')
        ensure(v['overlap_ms']==20*sum(x['occupied']==x['permit']=='1' for x in raw),'overlap')
        ensure(v['strict']==1 and v['signed']==3 and r['reason']=='complete','mission')
        if v['entry_ms'] is not None:
            ensure(v['entry_ms']+v['delay_ms']==v['deny_ms'] and
                   v['entry_ms']+v['stable_ms']==v['deny_ms']+v['stable_from_deny_ms'],'relative')
        base = (root/'三组').resolve()
        file = (base/r['source']).resolve()
        ensure(file.is_relative_to(base/arm) and file.name=='trace.npz','path')
        ensure(hashlib.sha256(file.read_bytes()).hexdigest()==r['trace'],'checksum')
        with np.load(file,allow_pickle=False) as tape:
            obs=tape['observations']
            ensure(list(tape['columns'][:4])==['ms','step','x','y'] and
                   np.array_equal(obs[:,0],np.arange(0,v['end_ms'],20)),'trace')
            points = np.rint(obs[:,2:4]*1000).astype(int)
            anchor = t0//20
            # Event positions at the observation boundary, including the last decision tick.
            event = points[anchor:anchor+501].tolist()
            route = points[::10].tolist()+[points[-1].tolist()]
        v.update(route=route,frames=[xy+[int(x['occupied']),int(x['permit']),
                 int(round(float(x['speed'])*1000)),int(float(x['command'])==0)]
                 for xy,x in zip(event,raw,strict=True)])
        item['runs'][arm]=v
    ensure(not series and len(book)==24 and all(set(v['runs'])==set(ARMS) for v in book.values()),'coverage')
    for r in records(root/'压力/任务.csv'):
        site,arm = r['site'],r['arm']
        item=book[site]
        ensure(item['kind']=='sudden' and arm in ARMS[:2] and arm not in item['m57'],'m57')
        item['m57'][arm]=values(r)
    ensure(sum(len(x['m57']) for x in book.values())==16 and
           sum(x['kind']=='sudden' for x in book.values())==8,'stress')
    return {k:book[k] for k in sorted(book)}


def render(root: Path) -> str:
    data=json.dumps(read(root),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    return PAGE.replace('%%DATA%%',data.replace('<',r'\u003c'))


PAGE = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';script-src 'unsafe-inline';style-src 'unsafe-inline'">
<title>P30W 巡检对照 · 撤销许可与停稳</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eff3f5;color:#193443;font:15px/1.6 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main,header>div{max-width:1360px;margin:auto;padding:24px 3%}header{background:#123345;color:white}
header small{color:#90e1cf;font-size:13px;letter-spacing:.13em}h1,h2,h3,p{margin:0}h1{font-size:clamp(22px,3vw,34px);line-height:1.45;margin:8px 0}
header p{color:#d3e3ea}h2{font-size:21px}h3{font-size:17px}main{padding-top:18px}
.panel,article{background:white;border:1px solid #d4e0e5;border-radius:15px;padding:18px;margin-bottom:16px;min-width:0}
button,select{font:inherit;font-size:14px;color:#21465a;background:#fff;border:1px solid #bcced6;border-radius:8px;padding:7px 12px;cursor:pointer}
button:hover,select:hover{background:#e5f1f0}button.on,.action{background:#12596a;color:white;border-color:#12596a}
.action:hover{background:#073b49}button:disabled{opacity:.45;cursor:default}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #e29a23}
.note{font-size:13px;color:#526c7a;margin-top:7px}.row{display:flex;gap:9px;align-items:center;flex-wrap:wrap}.spread{justify-content:space-between}
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
.table{overflow:auto;margin:10px 0 4px}table{width:100%;text-align:right;border-collapse:collapse;white-space:nowrap;font-size:14px}
td,th{padding:8px 13px;border-bottom:1px solid #dfe8ed}th{color:#476575;font-weight:500;background:#f4f7f9}td:first-child,th:first-child{text-align:left}
td:first-child{font-weight:650}tr.active{background:#e4f3ee}tr:last-child td{border-bottom:none}
.bad{color:#b83725;font-weight:650}.good{color:#006b58;font-weight:650}.flag{color:#9d5e00;font-weight:650}
#sites{display:grid;grid-template-columns:repeat(12,1fr);gap:5px;margin-top:10px}#sites button{padding:5px 0}
#sites button i{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--dot);margin-right:3px}
#sites button.on i{box-shadow:0 0 0 1px white}#clock{font-weight:650;min-width:112px}
input{accent-color:#11665d;flex:1;min-width:135px;cursor:pointer}
#transport{margin:14px 0 5px;padding:10px 0;border-block:1px solid #e1e9ed}
article{padding:14px;border-top:4px solid var(--ink)}
article h3{color:var(--ink)}.identity{font-size:12px;color:#597584}
.map,.graph{width:100%;display:block}.map{margin:9px auto;background:#f4f8f9;border-radius:8px;max-height:300px}
.graph{cursor:crosshair;touch-action:pan-y}.readout{display:flex;justify-content:space-between;align-items:center;gap:4px;font-size:13px;margin:7px 0;flex-wrap:wrap}
.pill{padding:3px 7px;border-radius:5px;background:#eaf1f4;color:#385866}.pill.active{color:#fff;background:#146f63}.pill.alert{background:#ffdfd7;color:#922319}
dl{margin:10px 0 0;display:grid;grid-template-columns:1fr auto;row-gap:4px;font-size:14px}dd{margin:0;font-weight:600;text-align:right}dt{color:#466371}
.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;margin:8px 0 0}.metrics div{background:#f2f6f7;border-radius:7px;padding:6px;text-align:center;font-size:12px;color:#4a6471}.metrics b{font-size:18px;display:block}
footer{padding:0 4px 30px;color:#506974;font-size:13px}#insight{margin-top:8px}svg text{font-family:inherit}
@media(max-width:950px){#sites{grid-template-columns:repeat(8,1fr)}.cards{gap:6px}article{padding:8px}.metrics b{font-size:15px}}
@media(max-width:760px){.cards{grid-template-columns:1fr}#sites{grid-template-columns:repeat(4,1fr)}.panel,article{padding:13px}.map{max-height:245px}.graph{max-height:180px}#transport input{order:9;flex-basis:100%}td,th{padding:7px 9px}header>div,main{padding:14px 3%}}
</style></head><body><header><div><small>P30W　 /　 SR9　 /　 离线仿真回顾</small>
<h1>巡检中，什么时候撤销许可，什么时候停稳？</h1>
<p>24 张地图 · 三站巡检与返航 · 每拍 20 ms　｜　另有 8 张突现地图的 m57 同图压力试验</p>
</div></header><main>
<section class="panel"><h2>三种策略 · 同图对照</h2>
<div class="table"><table><thead><tr><th>策略</th><th>完成路线</th><th>入区仍获许可</th><th>无目标停车</th><th>入区后峰值位移</th><th>撤销至停稳</th></tr></thead><tbody id="overall"></tbody></table></div>
<p id="finding"></p><p class="note">位移与停稳为 18 张有目标地图的中位数。许可重叠表示已占道时仍有运动许可。完成路线与合规停车分别核验，重叠也不能直接等同于碰撞。</p></section>
<section class="panel"><div class="row spread"><h2>逐图查看</h2><div class="row"><select id="filter" aria-label="按场景筛选"></select><button id="prev" aria-label="上一张">上一张</button><button id="next" aria-label="下一张">下一张</button></div></div>
<nav id="sites" aria-label="地图编号"></nav>
<p class="note">圆点表示灰边策略的结果　<span class="bad">● 许可重叠</span>　<span class="flag">● 无目标停车</span>　<span class="good">● 两项均无</span></p></section>
<section class="panel"><div class="row spread"><h2 id="scene"></h2><span id="kind"></span></div><p id="insight"></p>
<div id="transport" class="row"><button id="play" class="action">播放</button><button id="minus" aria-label="前一拍">−20 ms</button><input id="scrub" type="range" min="0" max="500" step="1" value="0" aria-label="事件时间"><button id="plus" aria-label="后一拍">+20 ms</button><output id="clock"></output><select id="rate" aria-label="播放倍速"><option value=".25">0.25 倍</option><option selected value="1">1 倍</option><option value="2">2 倍</option></select></div>
<div class="row"><label for="focus">定位依据</label><select id="focus"><option value="prior">原方案</option><option value="brake">轮速制动</option><option value="gray">制动加灰边</option></select><span id="jumps" class="row"></span></div>
<p class="note">三组按任务时钟同步。标记为仿真观测位置，地图描绘全程路线与 3 个点位。下图显示这一段 10 秒的占道、许可和水平速度，可点选任意一拍。红色为许可重叠。</p></section>
<div class="cards" id="cards"></div>
<section class="panel"><h2>突现目标 · m57 轮地参数压力试验</h2>
<p class="note">同 8 张地图复测，时标不变。仅替换 SR9 四轮附加惯量、干摩擦及接触求解阻抗比。数值顺序为原方案 → 轮速制动，点地图编号查看上方 SR9 轨迹。m57 仅展示汇总数据。</p>
<div class="table"><table><thead><tr><th>地图</th><th>SR9 位移 mm</th><th>m57 位移 mm</th><th>SR9 撤销至停稳 ms</th><th>m57 撤销至停稳 ms</th><th>重叠 ms</th></tr></thead><tbody id="stress"></tbody></table></div><p id="result"></p></section>
<footer>证据来自地图、三组仿真轨迹、核验任务与逐拍过程、压力试验任务表。决策拍 20 ms，输入到齐假设 36 ms，叠加原 D 工作站耗时的 80%。停稳需持续确认 500 ms。这里只检验模拟结果，不能据此认定实机安全或已具备自主巡检能力。</footer>
</main>
<script id="payload" type="application/json">%%DATA%%</script>
<script>
"use strict";
const data=JSON.parse(document.getElementById("payload").textContent), all=Object.keys(data), $=id=>document.getElementById(id);
const keys=["prior","brake","gray"], names=["原方案","轮速制动","制动加灰边"], colors=["#315e8d","#07695f","#7850a4"];
const kinds={all:"全部场景",dark:"暗边预兆",gray:"灰边预兆",sudden:"无预兆突现",empty_mask:"有边无目标",empty:"普通空场"};
let site='N405', tick=0, timer=null, visible=all;
const num=(v,n=1)=>v==null?'—':v.toFixed(n),sum=a=>a.reduce((s,x)=>s+x,0);
function median(xs){let v=[...xs].sort((a,b)=>a-b),i=Math.floor(v.length/2);return v.length%2?v[i]:(v[i-1]+v[i])/2}
function summary(){
 const runs=keys.map(k=>all.map(s=>data[s].runs[k]));
 $('overall').innerHTML=runs.map((rr,i)=>{
  const tt=rr.filter(x=>x.entry_ms!==null), em=rr.filter(x=>x.entry_ms===null);
  return '<tr><td style="color:'+colors[i]+'">'+names[i]+'</td><td>'+sum(rr.map(x=>x.strict))+'/24</td><td class="bad">'+tt.filter(x=>x.overlap_ms>0).length+'/18</td><td class="flag">'+sum(em.map(x=>x.empty_stop))+'/6</td><td>'+num(median(tt.map(x=>x.peak_mm)))+' mm</td><td>'+median(tt.map(x=>x.stable_from_deny_ms))+' ms</td></tr>';
 }).join('');
 $('finding').innerHTML='灰边策略让 6 张灰边图都提前撤销许可，但在 <b>N421、N422</b> 多停了两次。8 张无预兆突现图仍有 <b class="bad">20–80 ms</b> 许可重叠。';
 $('filter').innerHTML=Object.entries(kinds).map(([k,v])=>'<option value="'+k+'">'+v+' · '+all.filter(s=>k==='all'||data[s].kind===k).length+'</option>').join('');
}
function stress(){
 const test=all.filter(s=>data[s].kind==='sudden'), pair=(r,k,n=1)=>keys.slice(0,2).map(a=>num(r[a][k],n)).join(' → ');
 $('stress').innerHTML=test.map(s=>{let d=data[s],a=d.runs,b=d.m57;
 return '<tr class="'+(s===site?'active':'')+'"><td><button data-test="'+s+'">'+s+'</button></td><td>'+pair(a,'peak_mm')+'</td><td>'+pair(b,'peak_mm')+'</td><td>'+pair(a,'stable_from_deny_ms',0)+'</td><td>'+pair(b,'stable_from_deny_ms',0)+'</td><td class="bad">'+a.prior.overlap_ms+'</td></tr>'}).join('');
 let p=keys.slice(0,2).map(a=>num(median(test.map(s=>data[s].m57[a].peak_mm))));
 $('result').innerHTML='m57 入区后峰值位移中位数从 '+p[0]+' 降到 '+p[1]+' mm。两套参数、两组策略在各图的许可重叠时长相同。';
}
function dot(r){return r.overlap_ms?'#ca4736':r.empty_stop?'#c77b08':'#16816c'}
function selectMap(id){
 stop();site=id;let d=data[id],r=d.runs;
 $('sites').innerHTML=visible.map(s=>'<button class="'+(site===s?'on':'')+'" data-site="'+s+'"><i style="--dot:'+dot(data[s].runs.gray)+'"></i>'+s+'</button>').join('');
 $('scene').textContent=id+'　'+d.name;$('kind').textContent=kinds[d.kind];
 $('insight').textContent=({dark:'暗边在入区前触发撤权。比较制动后机身还会移动多远。',gray:'灰边预兆使第三组更早撤权。三组的实际入区时刻可能略有差别。',sudden:'没有可见先兆。观察撤权前的红色重叠，及回零后仍在变化的速度。',empty_mask:r.prior.empty_stop?'未出现目标，但三组都因边缘信息暂停。':'未出现目标。只有增加灰边检查的策略触发停车。',empty:'本图没有目标也没有边缘提示。三组均继续巡检。'})[d.kind];
 $('cards').innerHTML=keys.map((k,i)=>card(d,k,i)).join('');stress();jumps();
 seek(Math.round(((r.prior.entry_ms??r.gray.deny_ms??d.start_ms)-d.start_ms)/20));
}
function card(d,k,i){
 const v=d.runs[k],W=d.size[0]*1000,H=d.size[1]*1000,c=colors[i],pt=(x,y)=>x+','+(H-y),entry=v.entry_ms;
 const route=v.route.map(([x,y])=>pt(x,y)).join(' '),sign=x=>x===null?'—':(x>0?'+':'')+x+' ms';
 let shapes='';
 for(let x=1000;x<W;x+=1000)shapes+='<path d="M'+x+' 0V'+H+'" stroke="#dbe6eb" stroke-width="16"/>';
 for(let y=1000;y<H;y+=1000)shapes+='<path d="M0 '+y+'H'+W+'" stroke="#dbe6eb" stroke-width="16"/>';
 for(let [x,y,u,z] of d.boxes)shapes+='<rect x="'+x*1000+'" y="'+(H-z*1000)+'" width="'+(u-x)*1000+'" height="'+(z-y)*1000+'" rx="50" fill="#718491"/>';
 shapes+='<polyline points="'+route+'" stroke="'+c+'" fill="none" stroke-width="52" opacity=".8"/>';
 [d.start,...d.points].forEach(([x,y],j)=>{shapes+='<g transform="translate('+pt(x*1000,y*1000)+')"><circle r="240" fill="'+(j?c:'#142f42')+'"/><text y="94" text-anchor="middle" fill="white" font-size="268">'+(j||'起')+'</text></g>'});
 let rows=[['撤权相对入区',sign(v.delay_ms)],['指令回零相对入区',sign(v.zero_ms)],['确认停稳相对入区',sign(v.stable_ms)],['撤权至确认停稳',v.stable_from_deny_ms===null?'—':v.stable_from_deny_ms+' ms'],['恢复许可时刻',v.resume_ms===null?'—':num(v.resume_ms/1000,2)+' s'],['点位签收 · 返航误差',v.signed+'/3 · '+num(v.home_mm)+' mm']];
 return '<article style="--ink:'+c+'"><div class="row spread"><h3>'+names[i]+'</h3><span class="identity">'+k+' · '+num(v.end_ms/1000)+' s</span></div>'+
 '<svg class="map" role="img" aria-label="巡检路线" viewBox="0 0 '+W+' '+H+'">'+shapes+'<circle id="marker'+i+'" r="146" fill="#ffbb4d" stroke="#25364b" stroke-width="55"/></svg>'+
 '<div class="readout" id="now'+i+'"></div>'+graph(v,i,c)+'<div class="readout" id="motion'+i+'"></div>'+
 '<div class="metrics"><div>许可重叠<b class="'+(v.overlap_ms?'bad':'good')+'">'+v.overlap_ms+' ms</b></div><div>入区后峰值<b>'+num(v.peak_mm)+(entry===null?'':' mm')+'</b></div><div>无目标停车<b class="'+(v.empty_stop?'flag':'')+'">'+(entry!==null?'—':v.empty_stop?'是':'否')+'</b></div></div>'+
 '<dl>'+rows.map(([a,b])=>'<dt>'+a+'</dt><dd>'+b+'</dd>').join('')+'</dl></article>';
}
function graph(v,i,c){
 const f=v.frames;let svg='',left=50,width=330,x=n=>left+width*n/500;
 for(let [j,key,name,color] of [[0,2,'占道','#eaad68'],[1,3,'许可','#5ab9a7'],[2,6,'重叠','#d84233']]){
  let y=5+j*19;svg+='<text x="3" y="'+(y+11)+'">'+name+'</text><rect x="50" width="330" y="'+y+'" height="13" fill="#e9eef1"/>';
  const show=row=>j===2?(row[2]&&row[3]):row[key];let first=-1;
  for(let n=0;n<=500;n++){if(n<500&&show(f[n])){if(first<0)first=n}else if(first>=0){svg+='<rect x="'+x(first)+'" width="'+Math.max(1,x(n)-x(first))+'" y="'+y+'" height="13" fill="'+color+'"/>';first=-1}}
 }
 svg+='<text x="3" y="86">速度</text><path d="M50 110H380" stroke="#ccdadf"/><polyline fill="none" stroke="'+c+'" stroke-width="1.8" points="'+f.map((a,n)=>x(n).toFixed(2)+','+(110-42*a[4]/250).toFixed(2)).join(' ')+'"/>';
 for(let n=0;n<=500;n+=100)svg+='<text x="'+x(n)+'" y="128" text-anchor="middle">'+n/50+'s</text>';
 return '<svg class="graph" role="img" aria-label="事件窗口，从窗口起点计秒" viewBox="0 0 396 135" font-size="12" fill="#4c6370">'+svg+'<path id="tick'+i+'" d="M0 2V112" stroke="#263543" stroke-width="1.8"/></svg>';
}
function jumps(){
 const d=data[site],r=d.runs[$('focus').value],abs=t=>r.entry_ms===null||t===null?null:r.entry_ms+t;
 $('jumps').innerHTML=[['开始',d.start_ms],['入区',r.entry_ms],['撤销许可',r.deny_ms],['指令回零',abs(r.zero_ms)],['确认停稳',abs(r.stable_ms)],['恢复许可',r.resume_ms]].map(([n,t])=>'<button '+(t===null?'disabled':'data-jump="'+((t-d.start_ms)/20)+'"')+'>'+n+'</button>').join('');
}
function seek(n){
 tick=Math.min(500,Math.max(0,Math.round(n)));$('scrub').value=tick;const d=data[site],abs=d.start_ms+tick*20;
 $('clock').textContent='任务 '+num(abs/1000,2)+' s';
 keys.forEach((k,i)=>{
 const r=d.runs[k],f=r.frames[tick],over=f[2]&&f[3],m=$('marker'+i);
 m.setAttribute('cx',f[0]);m.setAttribute('cy',d.size[1]*1000-f[1]);$('tick'+i).setAttribute('transform','translate('+(50+330*tick/500)+' 0)');
 const badge=(s,c='')=>'<span class="pill '+c+'">'+s+'</span>';
 const stopped=r.stable_ms!==null&&abs>=r.entry_ms+r.stable_ms&&abs<r.resume_ms;
 $('now'+i).innerHTML=badge(f[2]?'已占道':'未占道',f[2]?'alert':'')+badge(over?'许可重叠':f[3]?'有许可':'无许可',over?'alert':f[3]?'active':'')+badge(stopped?'已确认停稳':f[5]?'零指令':'非零指令',stopped?'active':'');
 $('motion'+i).innerHTML='<span>窗口 +'+num(tick/50,2)+' s</span><b>'+f[4]+' mm/s</b>';
 });
}
function stop(){if(timer!==null)clearInterval(timer);timer=null;$('play').textContent='播放'}
function play(){if(timer!==null){stop();return}if(tick===500)seek(0);$('play').textContent='暂停';timer=setInterval(()=>{seek(tick+1);if(tick===500)stop()},20/Number($('rate').value))}
function move(k){selectMap(visible[(visible.indexOf(site)+k+visible.length)%visible.length])}
$('filter').onchange=()=>{visible=all.filter(s=>$('filter').value==='all'||data[s].kind===$('filter').value);selectMap(visible[0])};
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);$('play').onclick=play;
$('rate').onchange=()=>{if(timer!==null){stop();play()}};
$('scrub').oninput=()=>{stop();seek(Number($('scrub').value))};$('focus').onchange=jumps;
$('minus').onclick=()=>{stop();seek(tick-1)};$('plus').onclick=()=>{stop();seek(tick+1)};
$('sites').onclick=e=>{let b=e.target.closest('[data-site]');if(b)selectMap(b.dataset.site)};
$('jumps').onclick=e=>{let b=e.target.closest('[data-jump]');if(b){stop();seek(+b.dataset.jump)}};
$('stress').onclick=e=>{let b=e.target.closest('[data-test]');if(b){$('filter').value='sudden';visible=all.filter(s=>data[s].kind==='sudden');selectMap(b.dataset.test);$('scene').scrollIntoView()}};
$('cards').onclick=e=>{let g=e.target.closest('.graph');if(g){let p=g.createSVGPoint();p.x=e.clientX;p.y=e.clientY;stop();seek((p.matrixTransform(g.getScreenCTM().inverse()).x-50)*500/330)}};
summary();selectMap(site);
</script></body></html>'''


if __name__=='__main__':
    root=Path(sys.argv[1])
    (root/'巡检对照.html').write_text(render(root), encoding='utf-8')
