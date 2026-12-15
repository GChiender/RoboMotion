"""Independent offline U-series patrol review. Embed only the pinned 2-D footprints."""
from pathlib import Path
from contextlib import closing
import csv
import io
import hashlib
import json
import math
import sqlite3

PINS={'中断':'802596cf94b8a393da107c16ec354fb10db129b2f09755047c2194c64962ad47',
      '代次':'b6547749ca4391c8d18fe90d6feb8cd077dddfd370347515542ac2050a12636f'}
# x0, y0, x1, y1 in cm from 视觉/停车响应01/地图/地图.json. Every raster verified against SQLite.
BOXES={
    'U801':[[960, 360, 1040, 720], [1040, 460, 1120, 540], [300, 860, 600, 1120], [1320, 360, 1380, 500], [1380, 660, 1440, 800]],
    'U802':[[940, 640, 1120, 740], [980, 380, 1080, 520], [320, 0, 620, 280], [1340, 380, 1400, 520], [1400, 660, 1460, 820]],
    'U803':[[960, 400, 1040, 540], [1040, 500, 1120, 740], [960, 660, 1040, 740], [340, 820, 640, 1120], [1360, 400, 1420, 540], [1420, 660, 1480, 840]],
    'U804':[[980, 380, 1060, 720], [940, 640, 980, 720], [1060, 380, 1140, 460], [360, 0, 600, 320], [1380, 360, 1440, 500], [1440, 660, 1500, 800]],
    'U805':[[960, 420, 1120, 700], [1000, 360, 1060, 420], [1060, 700, 1120, 760], [300, 860, 620, 1120], [1320, 380, 1380, 520], [1380, 660, 1440, 820]],
    'U806':[[960, 400, 1020, 640], [1040, 580, 1120, 760], [940, 700, 1000, 760], [320, 0, 640, 280], [1340, 400, 1400, 540], [1400, 660, 1460, 840]],
    'U807':[[960, 340, 1120, 420], [960, 420, 1020, 660], [960, 660, 1120, 740], [340, 820, 600, 1120], [1360, 360, 1420, 500], [1420, 660, 1480, 800]],
    'U808':[[960, 400, 1040, 500], [1000, 520, 1100, 600], [960, 640, 1080, 740], [360, 0, 620, 320], [1380, 380, 1440, 520], [1440, 660, 1500, 820]],
    'U809':[[960, 400, 1080, 700], [1080, 600, 1140, 700], [940, 700, 1020, 760], [300, 860, 640, 1120], [1320, 400, 1380, 540], [1380, 660, 1440, 840]],
    'U810':[[900, 340, 1100, 420], [1020, 420, 1100, 580], [960, 600, 1120, 700], [320, 0, 600, 280], [1340, 360, 1400, 500], [1400, 660, 1460, 800]],
    'U811':[[980, 400, 1120, 500], [960, 540, 1020, 740], [1020, 660, 1120, 740], [340, 820, 620, 1120], [1360, 380, 1420, 520], [1420, 660, 1480, 820]],
    'U812':[[980, 400, 1040, 760], [1080, 460, 1140, 700], [940, 700, 980, 760], [360, 0, 640, 320], [1380, 400, 1440, 540], [1440, 660, 1500, 840]],
    'U813':[[940, 360, 1120, 480], [940, 600, 1120, 720], [1060, 480, 1120, 600], [300, 860, 600, 1120], [1320, 360, 1380, 500], [1380, 660, 1440, 800]],
    'U814':[[980, 380, 1120, 460], [1020, 460, 1080, 740], [960, 560, 1020, 620], [320, 0, 620, 280], [1340, 380, 1400, 520], [1400, 660, 1460, 820]],
    'U815':[[960, 380, 1020, 740], [1060, 420, 1120, 560], [1060, 640, 1120, 760], [340, 820, 640, 1120], [1360, 400, 1420, 540], [1420, 660, 1480, 840]],
    'U816':[[1020, 360, 1120, 720], [960, 360, 1020, 420], [960, 640, 1020, 700], [360, 0, 600, 320], [1380, 360, 1440, 500], [1440, 660, 1500, 800]],
    'U817':[[960, 360, 1040, 720], [1040, 460, 1120, 540], [300, 0, 600, 260], [1320, 360, 1380, 520], [1220, 660, 1280, 800]],
    'U818':[[940, 640, 1120, 740], [980, 380, 1080, 520], [320, 840, 620, 1120], [1340, 380, 1400, 540], [1240, 660, 1300, 820]],
    'U819':[[960, 400, 1040, 540], [1040, 500, 1120, 740], [960, 660, 1040, 740], [340, 0, 640, 300], [1360, 400, 1420, 560], [1260, 660, 1320, 840]],
    'U820':[[980, 380, 1060, 720], [940, 640, 980, 720], [1060, 380, 1140, 460], [360, 800, 600, 1120], [1380, 360, 1440, 520], [1280, 660, 1340, 800]],
    'U821':[[960, 420, 1120, 700], [1000, 360, 1060, 420], [1060, 700, 1120, 760], [300, 0, 620, 260], [1320, 380, 1380, 540], [1220, 660, 1280, 820]],
    'U822':[[960, 400, 1020, 640], [1040, 580, 1120, 760], [940, 700, 1000, 760], [320, 840, 640, 1120], [1340, 400, 1400, 560], [1240, 660, 1300, 840]],
    'U823':[[960, 340, 1120, 420], [960, 420, 1020, 660], [960, 660, 1120, 740], [340, 0, 600, 300], [1360, 360, 1420, 520], [1260, 660, 1320, 800]],
    'U824':[[960, 400, 1040, 500], [1000, 520, 1100, 600], [960, 640, 1080, 740], [360, 800, 620, 1120], [1380, 380, 1440, 540], [1280, 660, 1340, 820]],
    'U825':[[960, 400, 1080, 700], [1080, 600, 1140, 700], [940, 700, 1020, 760], [300, 0, 640, 260], [1320, 400, 1380, 560], [1220, 660, 1280, 840]],
    'U826':[[900, 340, 1100, 420], [1020, 420, 1100, 580], [960, 600, 1120, 700], [320, 840, 600, 1120], [1340, 360, 1400, 520], [1240, 660, 1300, 800]],
    'U827':[[980, 400, 1120, 500], [960, 540, 1020, 740], [1020, 660, 1120, 740], [340, 0, 620, 300], [1360, 380, 1420, 540], [1260, 660, 1320, 820]],
    'U828':[[980, 400, 1040, 760], [1080, 460, 1140, 700], [940, 700, 980, 760], [360, 800, 640, 1120], [1380, 400, 1440, 560], [1280, 660, 1340, 840]],
    'U829':[[940, 360, 1120, 480], [940, 600, 1120, 720], [1060, 480, 1120, 600], [300, 0, 600, 260], [1320, 360, 1380, 520], [1220, 660, 1280, 800]],
    'U830':[[980, 380, 1120, 460], [1020, 460, 1080, 740], [960, 560, 1020, 620], [320, 840, 620, 1120], [1340, 380, 1400, 540], [1240, 660, 1300, 820]],
    'U831':[[960, 380, 1020, 740], [1060, 420, 1120, 560], [1060, 640, 1120, 760], [340, 0, 640, 300], [1360, 400, 1420, 560], [1260, 660, 1320, 840]],
    'U832':[[1020, 360, 1120, 720], [960, 360, 1020, 420], [960, 640, 1020, 700], [360, 800, 600, 1120], [1380, 360, 1440, 520], [1280, 660, 1340, 800]],
}


def require(value,reason):
    if not value:
        raise ValueError(reason)


def grid(boxes):
    cells=bytearray(1640*1120)
    for a,b,c,d in boxes:
        require(0<=a<c<=1640 and 0<=b<d<=1120,'map bounds')
        for j in range(b,d):
            cells[1640*j+a:1640*j+c]=bytes([1])*(c-a)
    return hashlib.sha256(b'1640x1120/'+cells).hexdigest()


def read(root,name):
    raw=(Path(root)/(name+'.csv')).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==PINS[name],'source '+name)
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))


def scenes(db):
    totals=db.execute('SELECT count(*),count(distinct family),count(distinct grid_cm) FROM coasting_worlds').fetchone()
    require(totals==(352,107,352),'catalog')
    rows=db.execute("""SELECT w.site,w.family,w.label,w.grid_cm,s.buffer_m,s.buffer_tasks,
             l.decision FROM coasting_worlds w JOIN coasting_sites s USING(site,family,label,grid_cm)
             LEFT JOIN lookahead_dispatch l USING(site) ORDER BY w.site""").fetchall()
    require([r[0] for r in rows]==list(BOXES) and len({r[1] for r in rows})==8,'U maps')
    data={}
    for site,family,label,pin,length,actions,dynamic in rows:
        require(grid(BOXES[site])==pin,'map digest')
        segments=db.execute("""SELECT leg,step,x0,y0,x1,y1 FROM coasting_segments
                     WHERE site=? AND route='buffer' ORDER BY step""",(site,)).fetchall()
        points=[]
        legs=[]
        total=0.
        for leg,i,a,b,c,d in segments:
            require(i==len(points) and (not points or math.dist(points[-1],(a,b))<1e-7),'broken route')
            total+=math.dist((a,b),(c,d))
            if not legs or leg!=legs[-1]:
                require(leg==len(legs),'phase')
                legs.append(leg)
            points.append((c,d))
        require(legs==list(range(4)) and len(points)+3==actions and abs(length-total)<1e-6,'route metrics')
        pts=[[round(x*100,5),round(y*100,5)] for x,y in [segments[0][2:4],*points]]
        ids=[max(r[1] for r in segments if r[0]==leg)+1 for leg in range(3)]
        require(pts[0]==pts[-1] and dynamic in (None,'MOTION_REVIEW'),'route')
        data[site]=dict(family=family,label=label,boxes=BOXES[site],length=round(length,2),
                      points=pts,stations=ids,dynamic=bool(dynamic),runs={})
    require(sum(s['dynamic'] for s in data.values())==4,'challenge maps')
    return data


def render(root,db):
    missions=read(root,'中断')
    ticks=read(root,'代次')
    with closing(sqlite3.connect(Path(db).resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as cx:
        s=scenes(cx)
        refs=cx.execute("""SELECT site,phase,duration_ms,trace FROM response_reconciled
            WHERE status='REVIEW' AND device=0 AND executions=0 AND permits=0 AND new_receipts=0""").fetchall()
    require(len(refs)==len(missions)==192 and len(ticks)==1152,'records')
    for n,r in enumerate(missions):
        site,phase=r['site'],r['phase']
        delay=int(r['duration_ms'])
        layout=s[site]
        require((site,phase,delay,r['trace']) in refs and layout['family']==r['family'],'parent')
        leg={'outbound':1,'pivot':2,'home':3}[phase]
        i=int(r['cursor'])-leg
        require(layout['stations'][leg-1]<=i<[*layout['stations'],len(layout['points'])-1][leg],'action')
        entries=[]
        for idx,a in enumerate(ticks[n*6:n*6+6]):
            require(a['pending']==a['duplicate_id']==r['pending'] and a['permit']=='0' and
                    a['status']=='REVIEW' and int(a['generation'])==idx+1,'identity')
            entries.append(dict(ms=int(a['offset_ms']),connected=int(a['connected']),prior=int(a['prior_connected']),
                            stopped=int(a['stopped']),ledger=a['ledger']))
        layout['runs'][phase+str(delay)]=dict(pending=r['pending'],step=i,stop=int(r['stop_ms']),
              trigger=int(r['trigger_ms']),ticks=entries,trace=r['trace'])
    require(all(len(x['runs'])==6 for x in s.values()),'cases')
    return HTML.replace('__DATA__',json.dumps(s,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c'))


HTML=r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; connect-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>巡检恢复复盘 · P30W</title>
<style>
*{box-sizing:border-box}html{background:#f4f6f9;color:#142f42;--blue:#1262c3;--teal:#047660;--dim:#526779;--line:#dbe2ea;--warm:#98500d}
body{margin:0;font:15px/1.5 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
button,select{font:inherit;color:inherit;min-width:0;border:1px solid var(--line);border-radius:7px;cursor:pointer;background:white;transition:.14s}
button:hover,select:hover{border-color:var(--blue);color:var(--blue)}button:active{transform:translateY(1px)}
button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #458bdf;outline-offset:2px}
h1,h2,p{margin:0}h1{font-size:clamp(1.55rem,2.4vw,2rem);font-weight:750;letter-spacing:.012em}h2{font-size:18px}
small,.quiet,footer{font-size:13px;color:var(--dim)}code{font-family:"DejaVu Sans Mono",monospace;font-size:13px;overflow-wrap:anywhere}
main{max-width:1270px;padding:26px 30px;margin:auto}
.row,header,.stat,.key,.cols,.entry{display:flex;justify-content:space-between;align-items:center;gap:10px}
.row,.key,.cols{flex-wrap:wrap}header{margin-bottom:20px;align-items:flex-end}
.brand{font-weight:700;letter-spacing:.09em;font-size:12px;color:var(--blue);margin-bottom:4px}
.totals{display:flex;gap:30px}.totals b{display:block;font-size:25px;line-height:1.2}.totals small{white-space:nowrap}
.box{border:1px solid var(--line);border-radius:13px;background:white;padding:20px;min-width:0}
.split{display:grid;grid-template-columns:1.08fr 1fr;gap:16px}
.place{display:grid;grid-template-columns:42px 1fr 42px;gap:8px}
.place button{font-size:23px;font-weight:400;line-height:1}.place select{height:42px;padding:0 10px;font-weight:650;width:100%}
.mapinfo{margin:17px 0 10px}.mapinfo b{font-size:16px}.mapinfo small{margin-left:auto}
#map{width:100%;display:block;background:#f2f6fa;border:1px solid var(--line);border-radius:9px}
.key{justify-content:flex-start;gap:14px;margin:12px 0;font-size:13px;color:var(--dim)}.key span{display:flex;align-items:center;gap:6px}
.key i{width:16px;height:4px;background:#1262c3}.key span:nth-child(2) i{background:#ea8020}.key span:nth-child(3) i{background:#8194a4;height:2px}.key span:last-child i{height:10px;background:#b1bfcc}
#dynamic{padding-top:10px;border-top:1px solid var(--line);font-size:13px;color:var(--dim)}
.controls{display:flex;gap:9px;align-items:center;justify-content:space-between;flex-wrap:wrap;margin-bottom:13px}
.pills{background:#eef2f6;border-radius:9px;padding:3px;display:flex;gap:2px}
.pills button{border:0;font-size:14px;min-height:35px;background:transparent;padding:5px 13px;font-weight:600;color:var(--dim)}
.pills button[aria-pressed=true],.pills button:hover{color:var(--blue);background:white;box-shadow:0 1px 4px #15284021}
.note{border-radius:9px;background:#fff6e9;padding:12px 14px;color:#783e0e;margin:10px 0 14px}
.note strong{font-size:16px}.note code{font-size:13px}.note p{font-size:13px;margin-top:6px}
.stat{justify-content:flex-start;gap:24px;flex-wrap:wrap}.stat b{font-size:21px;display:block;white-space:nowrap}
.stat b span{font-size:13px;font-weight:500;color:var(--dim)}
.clock{margin:15px 0 9px}.clock small{white-space:nowrap}
.entry,.cols{display:grid;grid-template-columns:.48fr 1fr 1.15fr .82fr .65fr;gap:4px;align-items:center;text-align:left;width:100%;padding:0 12px}
.cols{color:var(--dim);font-size:12px;margin-bottom:4px}.entry{font-size:14px;line-height:1.2;min-height:38px;border-color:transparent;border-bottom-color:#e9eef4;border-radius:0}
.entry[aria-pressed=true]{border-color:#b9d3fa;background:#edf5ff;border-radius:7px}.entry:hover{background:#f5f9fe}
.entry span:first-child{color:var(--dim);font-size:12px}.ok{color:var(--teal)}.warn{color:var(--warm)}.entry span:last-child{text-align:right}.cols span:last-child{text-align:right}
#details{display:block;margin-top:10px;background:#f4f7fa;border-radius:6px;padding:9px 12px;font-size:13px;min-height:38px}
.list{margin-top:16px}.list .row{margin-bottom:14px}.families{display:grid;grid-template-columns:1fr 1fr;gap:10px 28px}.family{display:grid;grid-template-columns:1.2fr repeat(4,1fr);align-items:center;gap:6px}
.family b{font-size:14px}.family button{font-size:14px;padding:6px 0;font-weight:550}
.family button[aria-pressed=true]{background:var(--blue);color:white;border-color:var(--blue)}
summary{cursor:pointer;font-weight:650;margin-bottom:8px}details{margin-top:20px;border-top:1px solid var(--line);padding-top:14px}
details p{margin-bottom:6px;color:var(--dim);font-size:13px}
footer{margin:15px 2px}.digest{display:block;font-size:12px;margin:4px 0}
@media(max-width:1070px){.split{grid-template-columns:.94fr 1fr}.box{padding:16px}.pills button{padding:4px 9px}.family{gap:4px}.family b{font-size:13px}.stat{gap:16px}main{padding:24px 20px}}
@media(max-width:900px){main{max-width:760px}.split,.families{grid-template-columns:1fr}.family b{font-size:15px}.totals{gap:14px}.totals b{font-size:20px}.family button{min-height:41px}.entry{min-height:42px}.totals{min-width:0}}
@media(max-width:630px){header{display:block;margin-bottom:14px}.totals{margin-top:16px;justify-content:space-between;text-align:left}.box{padding:14px}.row{gap:4px}main{padding:16px 10px}.family b{font-size:13px}.family button{font-size:13px}.pills{width:100%}.pills button{flex:1}.place select{font-size:14px;padding:0 3px}.place{grid-template-columns:35px 1fr 35px;gap:5px}.entry,.cols{padding:0 6px;gap:3px;grid-template-columns:.36fr 1fr 1.08fr .9fr .6fr}.entry{font-size:13px}.stat{display:grid;grid-template-columns:1fr 1fr 1fr;gap:4px}.stat b{font-size:18px}.stat small{font-size:12px}.stat b span{font-size:11px}.mapinfo small{margin-left:0}.key{gap:7px 10px;font-size:12px}.key i{width:12px}.box h2{font-size:16px}.brand{font-size:11px}.note code{font-size:12px}.family{gap:3px;grid-template-columns:58px repeat(4,1fr)}.clock small{font-size:12px}.cols{font-size:11px}}
@media(max-width:360px){.entry{font-size:12px}.entry,.cols{padding:0 3px}.stat b{font-size:16px}.box{padding:11px}.family button{font-size:12px}.stat small{font-size:11px}}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
</style></head><body><main>
<header><div><div class="brand">P30W-C0-HW0D3 · SE2 离线仿真</div><h1>巡检恢复复盘</h1>
<p class="quiet">仅回看历史试验。未接入真机，未授权续行。</p></div>
<div class="totals"><div><b>32</b><small>复验布局</small></div><div><b>192</b><small>中断任务</small></div><div><b>1,152</b><small>引擎重启</small></div><div><b>0</b><small>新增执行</small></div></div></header>
<div class="split">
<section class="box">
<div class="place"><button id="prev" aria-label="上一张布局">‹</button><select id="site" aria-label="布局编号与名称"></select><button id="next" aria-label="下一张布局">›</button></div>
<div class="row mapinfo"><b id="family"></b><small id="length"></small></div>
<svg id="map" role="img" aria-label="平面巡检规划图" viewBox="-20 -20 1680 1160"></svg>
<div class="key"><span><i></i>已签收段</span><span><i></i>待核段</span><span><i></i>后续规划</span><span><i></i>障碍物</span></div>
<p id="dynamic"></p>
</section>
<section class="box">
<div class="controls">
<div class="pills" role="group" aria-label="失联阶段"><button data-phase="outbound">前行</button><button data-phase="pivot">转向</button><button data-phase="home">返航</button></div>
<div class="pills" role="group" aria-label="失联时长"><button data-delay="200" aria-label="失联 200 毫秒">200 ms</button><button data-delay="6000" aria-label="失联 6 秒">6 s</button></div>
</div>
<div class="note"><div class="row"><strong>动作待核</strong><code id="pending"></code></div><p id="review"></p></div>
<div class="stat">
<div><small>任务内失联时刻</small><b id="trigger"></b></div><div><small>模拟停稳用时</small><b id="stop"></b></div><div><small>待核编号匹配</small><b>35 / 35 <span>帧</span></b></div>
</div>
<div class="row clock"><h2>六次重启</h2><small>从失联起算，选择一行查看记录</small></div>
<div class="cols"><span>次序</span><span>失联后 ms</span><span>连接</span><span>机身</span><span>游标</span></div>
<div id="rows"></div>
<output id="details" aria-live="polite"></output>
</section>
</div>
<section class="box list"><div class="row"><h2>按环境选布局</h2><small>本批 8 类 · 全库 107 类 / 352 张平面布局</small></div>
<div class="families" id="families"></div>
<details><summary>数据来源与核对依据</summary>
<p>路线取自巡检库的规划分段，颜色按签收游标划分。图中不推断失联时的精确机身位置。待核编号来自上一代受信任凭据，游标从 0 起算。</p>
<p>每个布局包含三种失联阶段和两种时长。仅 U801 另做了 36 个独立进程的交接检查。全批均为平面仿真，不含真机网络和制动测试。</p>
<p id="source"></p><code class="digest" id="ledger"></code><code class="digest" id="trace"></code>
</details></section>
<footer>原始记录取自中断.csv、代次.csv 和本地巡检库。首轮重启后共核对 6,720 帧，未新增运动许可、执行或签收。</footer>
</main>
<script id="data" type="application/json">__DATA__</script><script>
'use strict';
const $=id=>document.getElementById(id), data=JSON.parse($('data').textContent), sites=Object.keys(data);
const choose=(attr,value)=>document.querySelectorAll('[data-'+attr+']').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset[attr]===String(value))));
const el=(kind,attrs={},content='')=>{const node=document.createElement(kind); for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);node.textContent=content;return node};
let site='U801',phase='pivot',delay='6000',seq=1;
for(const id of sites)$('site').append(el('option',{value:id},id+'　'+data[id].label));
for (const name of new Set(sites.map(id=>data[id].family))){
 const g=el('div',{class:'family'});g.append(el('b',{},name));
 for(const id of sites.filter(id=>data[id].family===name)){
   const b=el('button',{'data-site':id,title:data[id].label,'aria-label':id+' '+data[id].label},id);
   b.onclick=()=>{site=id;draw();$('site').scrollIntoView({block:'center'});$('site').focus({preventScroll:true})};g.append(b);
 }
 $('families').append(g);
}
for(let j=0;j<6;j++){
 const btn=el('button',{class:'entry','data-row':j+1});btn.onclick=()=>{seq=j+1;detail()};$('rows').append(btn)
}
function mark(x,y,label){
 return '<circle cx="'+x+'" cy="'+(1120-y)+'" r="69" stroke="white" stroke-width="9" fill="#163954"/><text x="'+x+'" y="'+(1120-y+24)+'" text-anchor="middle" font-size="69" font-weight="700" fill="white">'+label+'</text>';
}
function route(s,r){
 const at=point=>point[0]+','+(1120-point[1]);
 const path=(points,color,dash,width)=>'<polyline stroke-linejoin="round" stroke-linecap="round" fill="none" stroke="'+color+'" stroke-dasharray="'+dash+'" stroke-width="'+width+'" points="'+points.map(at).join(' ')+'"/>';
 let shape='<defs><pattern id="sq" width="100" height="100" patternUnits="userSpaceOnUse"><path d="M0 100V0H100" fill="none" stroke="#d4e0eb" stroke-width="3"/></pattern><pattern id="hatch" width="22" height="22" patternUnits="userSpaceOnUse"><rect width="22" height="22" fill="#c1cfdc"/><path d="M0 22L22 0" stroke="#acbece" stroke-width="5"/></pattern></defs><rect width="1640" height="1120" fill="url(#sq)" stroke-width="5" stroke="#acbecd"/>';
 for(const [a,b,c,d] of s.boxes)shape+='<rect x="'+a+'" y="'+(1120-d)+'" width="'+(c-a)+'" height="'+(d-b)+'" fill="url(#hatch)" stroke="#859bb0" stroke-width="4"/>';
 let i=r.step;
 shape+=path(s.points.slice(i+1),'#8296ac','24 20',12)+path(s.points.slice(0,i+1),'#1262c3','none',16);
 shape+=path(s.points.slice(i,i+2),'white','none',37)+path(s.points.slice(i,i+2),'#ed8121','none',25);
 const a=s.points[i],b=s.points[i+1],f=phase==='home' ? .08 : Math.max(.5,102/Math.hypot(b[0]-a[0],b[1]-a[1]));
 const x=a[0]+f*(b[0]-a[0]),y=1120-a[1]-f*(b[1]-a[1]);
 shape+='<circle cx="'+x+'" cy="'+y+'" r="24" fill="#ed8121" stroke="#fff" stroke-width="7"/>';
 shape+=mark(...s.points[0],'起');
 s.stations.forEach((k,j)=>shape+=mark(...s.points[k],j+1));
 $('map').innerHTML=shape;
 $('map').setAttribute('aria-label',site+' 三站巡检规划路线，待核路段 '+(i+1));
}
function detail(){
 const r=data[site].runs[phase+delay],t=r.ticks[seq-1];
 choose('row',seq);
 const msg=t.prior!==t.connected?'重连帧':t.connected?'连接已恢复':'仍处于断线';
 $('details').textContent='第 '+seq+' 次 · '+msg+'，编号一致。未重发动作。';
 $('source').textContent=site+' · 第 '+seq+' 次重启发生在任务内 '+(r.trigger+t.ms)+' ms。两次同内容重放均无写入，冲突帧与补签收均被拒绝。';
 $('ledger').textContent='账本摘要　'+t.ledger;
 $('trace').textContent='轨迹摘要　'+r.trace;
}
function draw(){
 const s=data[site],r=s.runs[phase+delay],idx=r.pending.split(':').at(-1);
 $('site').value=site;
 choose('site',site);choose('phase',phase);choose('delay',delay);
 $('family').textContent=s.family;
 $('length').textContent='规划 '+s.length.toFixed(2)+' m　·　每格 1 m';
 $('dynamic').textContent=s.dynamic?'此图另测过三维动态突现，结果仍待复核。':'此图未覆盖最新一轮三维动态突现试验。';
 route(s,r);
 $('pending').textContent=r.pending;
 $('review').textContent=({outbound:'第一站后前行',pivot:'第二站后转向',home:'第三站后返航'})[phase]+'时失联 '+delay+' ms，重连后仍未续行。';
 $('trigger').replaceChildren((r.trigger/1000).toFixed(1)+' ',el('span',{},'s'));
 $('stop').replaceChildren(r.stop+' ',el('span',{},'ms'));
 r.ticks.forEach((t,j)=>{
   const state=t.prior!==t.connected?'刚重连':t.connected?'已连接':'断线';
   $('rows').children[j].replaceChildren(el('span',{},'0'+(j+1)),el('span',{},t.ms),el('span',{class:t.connected?'ok':'warn'},state),el('span',{class:t.stopped?'ok':'warn'},t.stopped?'停稳':'未停稳'),el('span',{},idx));
 });
 detail();
}
$('site').onchange=e=>{site=e.target.value;draw()};
$('prev').onclick=()=>{site=sites[(sites.indexOf(site)+sites.length-1)%sites.length];draw()};
$('next').onclick=()=>{site=sites[(sites.indexOf(site)+1)%sites.length];draw()};
for (const b of document.querySelectorAll('[data-phase]'))b.onclick=()=>{phase=b.dataset.phase;draw()};
for (const b of document.querySelectorAll('[data-delay]'))b.onclick=()=>{delay=b.dataset.delay;draw()};
draw();
</script></body></html>'''
