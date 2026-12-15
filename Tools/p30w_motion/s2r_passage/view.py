"""Offline inspection of archived control and synthetic RGB. Does not import dispatch."""
import base64
import csv
from hashlib import sha256
from itertools import groupby
import io
import json
import math
from pathlib import Path

import numpy as np

from s2r_refuge.view import SITES, number, require, tick as sample
from . import field, occlude

LANE=tuple(a+'_'+d+v+s for d in ('plus','minus') for v in ('slow','fast')
           for a,s in (('direct',''),('direct','W'),('avoid','')))
KINDS=LANE+('direct_clear','avoid_clear','avoid_right','avoid_left')


def schedule(spec):
    jobs={(s,k) for s,k,g in spec['jobs'] if g=='lookout'}
    refused={(r['site'],r['kind']) for r in spec['rejected'] if r['reason']=='no_route'}
    require(len(jobs)==len(spec['jobs'])==400 and len(refused)==len(spec['rejected'])==112 and
            jobs|refused=={(s,k) for s in SITES for k in KINDS},'schedule')
    for s in SITES:
        require({k for site,k in refused if site==s}==
            ({k for k in KINDS if k.startswith('avoid_')} if not spec['closures'][s]['legs'] else set()),'route')
    return jobs


def binary(values):
    return base64.b64encode(np.asarray(values,dtype='<i2').tobytes()).decode('ascii')


def series(rows):
    # Millimetres and 1e-4 radians. A missing target uses a reserved coordinate.
    values=[]
    for i,v in enumerate(rows):
        x=sample(v,i)
        if x[3] is None:x[3:5]=[-32768,-32768]
        require(0<=x[5] and all(-32768<=j<=32767 for j in x),'sample bounds')
        x[6]|=int(v['in_shadow'])<<8
        x[6]|=int(quiet(v))<<9
        values.append(x)
    return values


def quiet(v):
    return (0<=number(v['peak'])<=.01 and 0<=number(v['spin'])<=.05 and
            number(v['cmd'])==0 and not int(v['enabled']) and not int(v['graph']))


def entries(run,events,ticks):
    require(len(events)==run['episodes'] and bool(events)==(run['entry_ms'] is not None),'entries')
    require(sum(number(e['overlap']) for e in events)==run['overlap_ms'],'events sum')
    for j,e in enumerate(events):
        a,b=number(e['start']),number(e['end'])
        require(500<=a<b<=20*len(ticks) and int(e['event'])==j+1,'entry clock')
        require(not j or a>=number(events[j-1]['end']),'entry order')
        if not j:require(a==run['entry_ms'],'first entry')
        window=ticks[int(a//20)-25:math.ceil(a/20)]
        require(int(e['still'])==all(quiet(v) for v in window),'quiet before crossing')
    require(run['all_still']==all(int(e['still']) for e in events),'all events')
    if run['stable_margin_ms'] is not None:
        require(events and run['deny_lead_ms'] is not None,'unpaired margin')
        start=run['entry_ms']-run['deny_lead_ms']
        end=run['entry_ms']-run['stable_margin_ms']
        require(start%20==end%20==0 and end-start>=500,'margin clock')
        if end<=20*len(ticks):
            require(all(0<=number(t['peak'])<=.01 and 0<=number(t['spin'])<=.05
                       for t in ticks[int(end/20)-25:int(end/20)]),'stable interval')
    return [[number(e['start']),number(e['end']),int(e['still'])] for e in events]


def checked(folder,path,digest):
    f=folder/path
    require(not path.is_absolute() and '..' not in path.parts and f.resolve()==f and f.is_file(),'path')
    data=f.read_bytes()
    require(sha256(data).hexdigest()==digest,'payload')
    return io.BytesIO(data)


def trajectory(folder,r,samples,size):
    p=Path(r['source'])
    require(p.parts[:3]==('实验',r['kind'],'lookout') and p.parts[-2:]==(
        r['site']+'_sr9_flat_clean','trace.npz'),'trace path')
    with np.load(checked(folder,Path(*p.parts[1:]),r['trace']),allow_pickle=False) as z:
        points=z['plant'][:,:2]
    require(len(points)==int(r['primary_steps'])==int(r['end_ms'])//20 and
       len(points)>=len(samples) and (points>=0).all() and (points<=size).all(),'track length')
    pos=np.rint(points*1000).astype(np.int32)
    require(np.array_equal(pos[:len(samples)-1],[v[:2] for v in samples[1:]]),'track positions')
    return binary([samples[0][:2],*pos[19:-1:20].tolist(),pos[-1].tolist()])


BACKGROUND=np.asarray(occlude.original((0.,0.,0.),None,0,False))
MARKER=(214,48,30)


def encode(before,after):
    """Represent a pair of frames by the shared marker height and column runs."""
    cols=np.flatnonzero((before[:,:,0]==214).any(axis=0))
    if not len(cols):
        require(np.array_equal(before,BACKGROUND) and np.array_equal(after,BACKGROUND),'blank')
        return []
    ys=np.flatnonzero(before[:,cols[0],0]==214)
    a,b=int(ys[0]),int(ys[-1])+1
    l,r=int(cols[0]),int(cols[-1])+1
    spans=np.flatnonzero(np.diff(after[a,:,0]==214,prepend=False,append=False)).tolist()
    image=BACKGROUND.copy()
    image[a:b,l:r]=MARKER
    require(np.array_equal(image,before),'synthetic marker')
    image[a:b,l:r]=BACKGROUND[a:b,l:r]
    for start,end in zip(spans[::2],spans[1::2],strict=True):
        require(l<=start<end<=r,'visible columns')
        image[a:b,start:end]=MARKER
    require(np.array_equal(image,after),'lossless mask')
    return [a,b,l,r,*spans]


def exposure(folder,r,c,ticks,boxes):
    s,k=r['site'],r['kind']
    prefix=Path(k)/'lookout'
    receipt=json.loads((folder/prefix/(s+'-run.json')).read_text())
    require((s,k,r['trace'])==(receipt['site'],receipt['kind'],receipt['record']['trace']),'receipt')
    source=prefix/'mask/alert'/(s+'-rgb.npz')
    with np.load(checked(folder,source,receipt['record']['exposure']),allow_pickle=False) as z:
        rgb=z['rgb'];clock=z['clock']
    require(rgb.shape==(282,54,96,3) and rgb.dtype==np.uint8 and clock.shape==(282,4)
            and np.array_equal(clock[:,0],np.repeat(np.arange(0,14001,100),2))
            and np.array_equal(clock[:,1],np.arange(282)%2),'RGB clock')
    full=partial=lost=removed=0
    winner=priority=None
    frames={}
    def pose(i):return tuple(float(ticks[i][v]) for v in ('x','y','heading'))
    for i,(t,j,_,code) in enumerate(clock.tolist()):
        stamp=t-4*j
        person=field.cross(c,c['anchor'],stamp-c['at'])
        if person is None:
            require(code==0 and np.array_equal(rgb[i],BACKGROUND),'ghost frame')
            continue
        a=t//20
        x,y,h=pose(a)
        if j:
            b,d,w=pose(a-1)
            x,y,h=b+.8*(x-b),d+.8*(y-d),w+.8*math.remainder(h-w,2*math.pi)
        before=np.asarray(occlude.original((x,y,h),person,j,False))
        after=rgb[i]
        n=int(np.count_nonzero(before[:,:,0]==214))
        m=int(np.count_nonzero(after[:,:,0]==214))
        require(n>=m and int(m>=9)==code,'RGB flag')
        stamp_data=encode(before,after)
        if not stamp_data:continue
        frames[i]=stamp_data
        lost+=int(n>=9>m)
        removed+=n-m
        partial+=int(0<m<n)
        full+=int(m==0)
        weight=(0<m<n, n>=9>m, n-m,n)
        if priority is None or weight>priority:
            priority=weight
            winner=(stamp,j,n,m,before,after,(x,y,h),person)
    require((full,partial,lost,removed)==tuple(int(r[k]) for k in (
        'full_frames','partial_frames','lost_frames','removed_pixels')),'frame totals')
    if not winner:return dict(shot=None,frames={})
    t,j,n,m,before,after,p,point=winner
    require(np.array_equal(np.asarray(occlude.image(boxes,p,point,j,False)),after),'stored frame')
    return dict(shot=[t,j,n,m],frames=frames)


def records(root,name):
    with (root/'核验'/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            require(r['layout']=='new','unknown set')
            yield (r['site'],r['kind']),r


def collect(root,*,preview=False):
    root=Path(root).resolve()
    folder=root/'实验'
    if preview:folder=folder.resolve()
    require(folder.resolve()==folder,'trial folder')
    spec=json.loads((folder/'设计.json').read_text())
    jobs=schedule(spec)
    scenes={}
    sites=SITES[:1] if preview else SITES
    for s in sites:
        scene=spec['maps'][s]
        require(scene['id']==s and len(scene['points'])==3,'map')
        scenes[s]={k:scene[k] for k in ('id','name','size','start','points','boxes')}
        scenes[s].update(zone=spec['closures'][s]['cells'][0],runs={})
    cols=('speed signed unsigned episodes entry_ms deny_ms stable_margin_ms deny_lead_ms stable_ms '
          'range_ms vision_ms zero_ms expected_ms alarm_ms change_mit all_still overlap_ms high_ms '
          'partial_frames full_frames lost_frames removed_pixels masked_range length_m hold_ms '
          'end_ms gap_mm home_mm accepted usable optical_consistency chord_m').split()
    rows={}
    for key,v in records(root,'任务'):
        require(key in jobs and key not in rows and not int(v['truncated']),'task')
        rows[key]=v
    require(set(rows)=={key for key in jobs if key[0] in sites},'missing task')
    buckets={k:[[],[],[]] for k in rows}
    for idx,name in enumerate(('入区','签收','点检')):
        for key,v in records(root,name):
            require(key in rows,'uncatalogued evidence')
            buckets[key][idx].append(v)
    for (s,k),group in groupby(records(root,'时序'),key=lambda x:x[0]):
        require((s,k) in buckets,'repeated or missing track')
        ticks=[r for _,r in group]
        r=rows[s,k]
        scene=scenes[s]
        c=spec['conditions'][k][s]
        events,steps,photos=buckets.pop((s,k))
        v={col:number(r[col]) for col in cols}
        require(v['speed']==c['speed'] and bool(int(r['wide']))==c['wide'],'condition')
        require(len(ticks)==700 and int(r['horizon_ms'])==14000,'coverage')
        require(len(steps)==int(r['steps']) and sum(int(q['signed']) for q in photos)==v['signed']
                and len(photos)==v['signed']+v['unsigned'],'receipts')
        require(v['usable']==int(v['accepted'] and v['optical_consistency'] and
                (not k.startswith('avoid') or v['chord_m']>=.67)),'status')
        require(not c['target'] or v['expected_ms']==c['at']+c['start'],'onset')
        samples=series(ticks)
        for mask,col in ((8,'range_ms'),(16,'vision_ms'),(24,'alarm_ms')):
            first=next((20*i for i,x in enumerate(samples) if x[6]&mask),None)
            require(first==v[col],'alarm clock')
        for key,col in (('overlap_ms','overlap_ms'),('graph_overlap_ms','high_ms')):
            require(sum(number(q[key]) for q in ticks)==v[col],'overlap')
        v.update(reason=r['reason'],result=r['result'],events=entries(v,events,ticks),
                 path=trajectory(folder,r,samples,scene['size']),stream=binary(samples),
                 **exposure(folder,r,c,ticks,scene['boxes']))
        scene['runs'][k]=v
    require(not buckets,'missing track')
    return list(scenes.values())


def html(data):
    content=json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(',',':'))
    return PAGE.replace('DATA_HERE',content.replace('<',r'\u003c'))


def render(root):
    return html(collect(root))


PAGE=r"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; connect-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>P30W · 全长横穿与停稳复盘</title>
<style>
:root{--ink:#112f35;--muted:#52676d;--teal:#006d5c;--edge:#d2dedb;--light:#ecf5f1;--orange:#a04b12;--red:#a73223;--blue:#275998}
*{box-sizing:border-box}body{background:#f0f4f1;margin:0;color:var(--ink);font:15px/1.5 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main,header>div{width:min(1320px,95%);margin:auto}header{background:#102e34;color:#fff}
header>div,.line,nav{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header>div{padding:17px 0 18px}header small{font-size:13px;letter-spacing:.11em;color:#b8e4d6}
h1,h2,h3,p{margin:0}h1{font-size:clamp(23px,3vw,30px);letter-spacing:.05em}
h2{font-size:18px}h3{font-size:16px}#stats{border-left:3px solid #eea464;padding-left:14px}
#stats b{font-size:18px}#stats p{color:#d6e7e7;font-size:14px}
nav{padding:14px 0}button,select,input{font:inherit;color:inherit;max-width:100%;min-width:0;cursor:pointer}
button,select{padding:6px 11px;min-height:39px;border:1px solid #b7c9c6;border-radius:6px;background:#fff}
button:hover:not([disabled]){background:#ebf5ef}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--blue);outline-offset:-3px}
button:disabled{cursor:default;color:#738188}select{margin-left:8px}.options{display:flex;gap:7px;flex-wrap:wrap;align-items:center}
main small,footer{color:var(--muted);font-size:13px}article{display:grid;grid-template-columns:1fr 1.06fr;gap:14px}
section{background:white;min-width:0;border:1px solid var(--edge);border-radius:10px;padding:16px 19px}
#map{display:block;width:100%;margin:4px auto}#mapstatus{font-size:14px}
#mapstatus b{color:var(--teal)}#guide{display:flex;gap:6px 14px;flex-wrap:wrap;font-size:13px}
#guide span:before{display:inline-block;margin-right:5px;content:'';width:13px;height:10px;background:var(--color);border-radius:2px}
#matrix{margin:9px 0 0;display:grid;grid-template-columns:1.18fr 1fr 1fr;gap:6px;align-items:stretch}
#matrix>span{align-self:center;text-align:center;color:var(--muted);font-size:14px}
#matrix>div{align-self:center;padding:5px 0}#matrix>div small{display:block}
button[aria-pressed=true]{background:var(--light)!important;border-color:var(--teal);box-shadow:inset 0 0 0 1px var(--teal);color:var(--teal)}
.trial{min-width:0;padding:4px 5px}#matrix .trial{display:flex;align-items:center;justify-content:center;gap:0 9px;flex-wrap:wrap}
.trial b{font-size:16px;text-align:center;display:block}.trial span{font-size:13px}
.good{color:var(--teal)}.bad{color:var(--red)}.dim{color:var(--muted)}.orange{color:var(--orange)}
.note{font-size:13px;color:var(--muted);margin-top:7px}
#other{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;margin-top:9px}#other b{font-size:13px}
hr{margin:14px 0;border:0;border-top:1px solid var(--edge)}
#highlight{margin:8px 0 9px;font-size:14px;background:#eff5f3;padding:8px 10px;border-left:3px solid var(--teal)}
#highlight.fail{border-color:#b24322;background:#fff2ea}#detail[hidden],#no_route[hidden],#camera[hidden]{display:none!important}
#no_route{background:#fff5e8;padding:12px;color:#843d0e}
#timeline{display:grid;grid-template-columns:max-content 1fr;align-items:center;gap:4px 10px;font-size:12px;color:#48616b}
#axis{grid-column:2;display:flex;justify-content:space-between}
.track{position:relative;height:11px;background:#edf2f1;cursor:pointer}
.track i{position:absolute;height:100%;min-width:1px}.cursor{position:absolute;top:-2px;height:15px;border-left:1.5px solid #132b34;pointer-events:none}
#controls{display:flex;gap:6px;align-items:center;margin:10px 0}#controls button{padding:4px 8px;font-size:14px;min-height:34px}
#seek{flex:auto;width:0;min-width:15px;accent-color:var(--teal)}#at{min-width:64px;text-align:right}
#jumps{display:grid;grid-template-columns:repeat(6,1fr);gap:4px}#jumps button{font-size:12px;padding:3px 1px;color:var(--muted)}
#jumps b{display:block;font-size:14px;color:var(--ink)}#jumps button:disabled{background:#f5f7f7}
#camera{display:grid;grid-template-columns:1fr 1fr 2fr;gap:16px;margin-top:14px;align-items:center}
#camera canvas{width:100%;display:block;image-rendering:pixelated;margin-bottom:5px;border-radius:4px}
#camera figure{margin:0}figcaption{font-size:14px}
#camcopy{font-size:14px}#camcopy p{margin:7px 0}
#camcopy button{font-size:14px;padding:4px 9px;min-height:34px}
#cohort{position:relative;margin-top:14px}
#summary{display:grid;grid-template-columns:repeat(6,1fr);margin-top:10px;gap:9px}
#summary>div{border-left:2px solid #84b6ae;padding-left:12px}
#summary b{display:block;font-size:21px}#summary span{font-size:14px}
footer{padding:14px 0 24px}
@media(max-width:1080px){article{grid-template-columns:1fr}#map{max-width:610px}#summary{grid-template-columns:repeat(3,1fr)}#camera{grid-template-columns:1fr 1fr}#camcopy{grid-column:1/3}}
@media(max-width:600px){section{padding:12px}body{font-size:14px}nav{gap:7px}nav label{width:100%;display:flex;align-items:center;white-space:nowrap}nav select{flex:1}#pair{font-size:13px}#matrix{gap:4px}#matrix .trial{display:block}.trial b{font-size:15px}.trial span,#other b{font-size:12px}
#guide{gap:5px 10px}#guide span{font-size:12px}#camera{gap:8px}#controls{gap:3px}#controls button{padding:3px 7px}#at{min-width:57px}#summary{grid-template-columns:repeat(2,1fr)}#jumps{grid-template-columns:repeat(3,1fr)}#stats b{font-size:16px}#choice{width:100%;font-size:13px}#choice button{flex:1}h2{font-size:17px}#guide span:before{width:10px}#matrix>div small{font-size:12px}}
</style></head>
<body>
<header><div><div><small>P30W　/　MuJoCo 离线巡检</small><h1>全长横穿与停稳复盘</h1></div>
<div id="stats"><b id="totals"></b><p id="scope"></p></div></div></header>
<main>
<nav><label>场景<select id="site"></select></label><button id="pair"></button>
<div class="options" id="choice"><button id="plus">从南往北</button><button id="minus">从北往南</button>
<button id="find">查找遮挡帧</button></div></nav>
<article>
<section id="plan">
<div class="line"><h2 id="title"></h2><small id="dimensions"></small></div>
<canvas id="map" width="1080" height="948" aria-label="全程轨迹和开场动态观察区域"></canvas>
<div id="guide"><span style="--color:#445f65">障碍物</span><span style="--color:#eba25d">预划禁行区</span><span style="--color:#007260">机身轨迹</span><span style="--color:#3272ae">占道判定区</span><span style="--color:#ba422d">目标轨迹</span></div>
<hr><p id="mapstatus"></p><p id="metrics" class="note"></p>
<p class="note">每格 1 m，H 为出发和返航点，1–3 为点检站。仅绕行方案避开橙色区域。红线是目标轨迹。蓝框随机身运动，目标中心进入蓝框计入占道。扩大探测的虚线圆仅示意 3.4 m 半径，墙体会阻挡测距。</p>
</section>
<section>
<div class="line"><h2>同图停稳余量</h2><small id="direction"></small></div>
<div id="matrix"></div>
<p class="note">单位为 ms。正数表示首次入区前已确认连续静止 500 ms，负数表示确认晚于首次入区。判定还需覆盖每次入区前的两级许可、速度和命令。</p>
<div id="other"></div><hr>
<div id="no_route" hidden>禁行区两端都无法绕行，任务在规划时退回。没有运动轨迹或传感器记录。</div>
<div id="detail">
<div class="line"><h3 id="trialname"></h3><small id="meta"></small></div>
<p id="highlight"></p>
<div id="timeline"></div>
<div id="controls"><button id="play">播放</button><button id="prev" aria-label="上一拍">−20</button><input type="range" id="seek" min="0" step="20" max="13980" aria-label="仿真毫秒"><button id="next" aria-label="下一拍">+20</button><b id="at"></b></div>
<div id="jumps"></div>
<p class="note">时间从模拟开场起算，单位 ms。按 20 ms 取最近一拍，入区按 0.5 ms 复核。停稳按钮定位首次停车的确认时刻。绿线为全程轨迹，时间条聚焦开场 14 秒。</p>
</div>
</section>
</article>
<section id="camera" hidden>
<figure><canvas id="prior" width="96" height="54" aria-label="无遮挡条件下的同姿态合成帧"></canvas><figcaption id="priorcaption"></figcaption></figure>
<figure><canvas id="after" width="96" height="54" aria-label="遮挡后保留的原始模拟帧"></canvas><figcaption id="aftercaption"></figcaption></figure>
<div id="camcopy"><div class="line"><h3>双摄遮挡复核</h3><button id="locate">定位样例</button></div>
<div class="options" style="margin-top:7px"><button id="front">前摄</button><button id="rear">后摄</button><button id="prevFrame">−100 ms</button><button id="nextFrame">+100 ms</button></div>
<p id="framedetail"></p><p id="camtotal"></p>
<small>左为同姿态重绘，右为试验保存的合成帧。墙体只遮挡红色标记。按曝光时刻显示，前后摄相差 4 ms，图像到达控制器另有延迟。</small>
</div></section>
<section id="cohort"><h2 id="cohorttitle"></h2><div id="summary"></div>
<p class="note">按全长横穿的启动任务计，汇总南北两向。每格依次为整项通过数与启动数。未入区只能检验绕开，不能据此判断制动。空场、未标记突现、规划拒绝均单列。</p>
</section>
<footer>目标在 4 m 固定通道内匀速单程横穿。新路突现单独复用首段 1.44 m 的往返反例。扩大探测假定无遮挡时具有 3.4 m 半径的理想测距能力。双摄为 96 × 54 合成标记，墙按无限高矩形处理。全页只读离线结果，未验证真人识别和实机停车。</footer>
</main>
<script>
'use strict';
const maps=DATA_HERE
"""
PAGE+=r"""
const $=id=>document.getElementById(id),text=(id,msg)=>$(id).textContent=msg
const all=maps.flatMap(m=>Object.values(m.runs))
const alternatives={direct_clear:'原路空场',avoid_clear:'绕行空场',avoid_right:'新路右突现',avoid_left:'新路左突现'}
const strategies=[['direct','原路','原探测'],['wide','原路','扩大探测'],['avoid','绕行','原探测']]
const cases=(d,v,a)=> (a==='avoid'?'avoid_':'direct_')+d+v+(a==='wide'?'W':'')
const score=r=>r==null?'无路':r.usable?(r.result==='outside'?'绕开':r.result==='empty'?'完成':'通过'):!r.all_still?'未停稳':'待复核'
const tone=r=>!r?'dim':r.usable?'good':'bad'
const label=x=>x==null?'—':String(x)
const times=x=>x==null?'—':(x>0?'+':'')+x
const canvas=$('map'),pen=canvas.getContext('2d')
const preview=maps.length!==32
const blocked=maps.reduce((n,m)=>n+16-Object.keys(m.runs).length,0)
text('totals',(preview?'局部预览　':'')+maps.length+' 张图　·　'+all.length+' 项仿真　·　'+blocked+' 项无路')
text('scope','对比两档目标速度、三种方案。仅用于离线复核。')
text('cohorttitle',(preview?'样图':'全组')+'横穿结果')
let scene,run,index=0,timer=null,direction='minus',which='avoid_minusslow'
let samples,path,cameraId=0,frameId=0
function unpack(str,stride){
    const bytes=Uint8Array.from(atob(str),c=>c.charCodeAt(0))
    const view=new DataView(bytes.buffer),out=[]
    for(let i=0;i<bytes.length;i+=stride*2){
        const v=[]
        for(let j=0;j<stride;j++)v.push(view.getInt16(i+j*2,true))
        if(stride===7&&v[3]===-32768)v[3]=v[4]=null
        out.push(v)
    }
    return out
}
function title(k){
    if(k in alternatives)return alternatives[k]
    const who=k.includes('plus')?'南→北':'北→南'
    const speed=k.includes('slow')?'0.8':'1.25'
    return (k.startsWith('avoid')?'绕行':k.endsWith('W')?'扩大探测':'原探测')+' · '+who+' · '+speed+' m/s'
}
function totals(){
    for(const [a,b,c] of strategies){
        for(const v of ['slow','fast']){
            const group=maps.flatMap(m=>['plus','minus'].map(d=>m.runs[cases(d,v,a)])).filter(Boolean)
            const cell=document.createElement('div')
            const n=group.filter(r=>r.entry_ms!=null).length
            cell.innerHTML='<span>'+b+' · '+(a==='wide'?'扩大':'原')+'探测</span><small>　'+(v==='slow'?'0.8':'1.25')+' m/s</small><b>'+group.filter(r=>r.usable).length+' / '+group.length+'</b><small>入区 '+n+' 项，未入区 '+(group.length-n)+' 项</small>'
            $('summary').append(cell)
        }
    }
}
"""
PAGE+=r"""
function paint(){
    const c=pen,W=canvas.width,H=canvas.height
    const [w,h]=scene.size,scale=Math.min((W-44)/w,(H-44)/h),originX=(W-w*scale)/2,originY=(H+h*scale)/2
    const X=x=>originX+x*scale,Y=y=>originY-y*scale
    const line=(a,b,color,width=2)=>{
        c.strokeStyle=color;c.lineWidth=width;c.beginPath()
        c.moveTo(X(a[0]),Y(a[1]));c.lineTo(X(b[0]),Y(b[1]));c.stroke()
    }
    function circle(x,y,r,fill,stroke){
        c.beginPath();c.arc(X(x),Y(y),r,0,Math.PI*2);c.fillStyle=fill;c.fill()
        if(stroke){c.strokeStyle=stroke;c.lineWidth=3;c.stroke()}
    }
    c.clearRect(0,0,W,H)
    c.fillStyle='#f0f5f3';c.fillRect(X(0),Y(h),w*scale,h*scale)
    for(let i=0;i<=w;i++)line([i,0],[i,h],'#d3e1dc')
    for(let j=0;j<=h;j++)line([0,j],[w,j],'#d3e1dc')
    c.strokeStyle='#87a19d';c.lineWidth=3;c.strokeRect(X(0),Y(h),w*scale,h*scale)
    for(const [a,b,d,e] of scene.boxes){
        c.fillStyle='#435d64';c.fillRect(X(a),Y(e),(d-a)*scale,(e-b)*scale)
    }
    const [a,b,d,e]=scene.zone
    c.save();c.beginPath();c.rect(X(a),Y(e),(d-a)*scale,(e-b)*scale)
    c.fillStyle='#fff0da';c.fill();c.strokeStyle='#b56313';c.lineWidth=3;c.stroke();c.clip()
    for(let j=b-2;j<=e;j+=.16)line([a,j],[d,j+d-a],'#efb870',2)
    c.restore()
    if(run){
        const [x,y,yaw,u,v,s,mask]=samples[index]
        if(which.endsWith('W')){
            c.save()
            c.beginPath();c.rect(X(0),Y(h),w*scale,h*scale);c.clip()
            c.strokeStyle='#6a8fbb';c.lineWidth=2;c.setLineDash([12,7])
            c.beginPath();c.arc(X(x/1000),Y(y/1000),3.4*scale,0,Math.PI*2);c.stroke()
            c.restore()
        }
        if(u!=null && (mask&256)){
            c.save();c.setLineDash([8,6]);line([x/1000,y/1000],[u/1000,v/1000],'#b8321c',3);c.restore()
        }
        c.lineJoin='round';c.lineCap='round'
        c.strokeStyle='#007260';c.lineWidth=6;c.beginPath()
        for(const [i,[a,b]] of path.entries()){
            if(!i)c.moveTo(X(a/1000),Y(b/1000))
            else c.lineTo(X(a/1000),Y(b/1000))
        }
        c.stroke()
        c.beginPath();let prev=false
        c.strokeStyle='#bb3e24';c.lineWidth=5
        for(const z of samples){
            if(z[3]==null){prev=false;continue}
            if(!prev)c.moveTo(X(z[3]/1000),Y(z[4]/1000))
            else c.lineTo(X(z[3]/1000),Y(z[4]/1000))
            prev=true
        }
        c.setLineDash([9,9]);c.stroke();c.setLineDash([])
        c.save();c.translate(X(x/1000),Y(y/1000));c.rotate(-yaw/10000);c.scale(scale,scale)
        c.fillStyle='rgba(72,132,193,.13)';c.fillRect(-.4,-.84,2.3,1.68)
        c.lineWidth=2.8/scale;c.strokeStyle='#477bad';c.setLineDash([.08,.06])
        c.strokeRect(-.4,-.84,2.3,1.68);c.setLineDash([])
        c.fillStyle='#235b9e';c.fillRect(-.497,-.308,.994,.616)
        c.lineWidth=4/scale;c.strokeStyle='#fafdfc';c.beginPath()
        c.moveTo(.12,-.17);c.lineTo(.35,0);c.lineTo(.12,.17);c.stroke()
        c.restore()
        if(u!=null)circle(u/1000,v/1000,.14*scale,'#be3921','#fff')
        const target=u==null?'目标不在场':'目标在场'
        text('mapstatus',target+'　·　'+(mask&32?'本拍占道':'本拍未占道')+'　·　'+(mask&2?'执行许可开':'执行许可关')+'　·　'+s+'\u00a0mm/s')
    }else text('mapstatus','规划阶段已退回，未生成绕行轨迹。')
    for(const [i,[x,y]] of [scene.start,...scene.points].entries()){
        if(!i&&run&&Math.hypot(x-samples[index][0]/1000,y-samples[index][1]/1000)<.75){
            c.fillStyle='#163b40';c.font='bold 27px system-ui';c.fillText('H',X(x-.75),Y(y));continue
        }
        circle(x,y,22,i?'#193b40':'#fff',i?'#fff':'#133e40')
        c.fillStyle=i?'white':'#163b40';c.font='bold 27px system-ui';c.textAlign='center';c.textBaseline='middle'
        c.fillText(i?String(i):'H',X(x),Y(y))
    }
}
function halt(){
    clearInterval(timer);timer=null
    text('play','播放')
}
function go(t){
    if(!run)return
    index=Math.max(0,Math.min(samples.length-1,Math.round(t/20)))
    $('seek').value=index*20
    text('at',(index*.02).toFixed(2)+' s')
    document.querySelectorAll('.cursor').forEach(el=>el.style.left=(100*index/samples.length)+'%')
    $('prev').disabled=index===0
    $('next').disabled=index===samples.length-1
    paint()
    showFrame(Math.floor((index*20+4*cameraId)/100))
}

"""
PAGE+=r"""
function timeline(){
    const n=samples.length,root=$('timeline')
    root.replaceChildren()
    const axis=document.createElement('div')
    axis.id='axis'
    for(let i=0;i<=5;i++){
        const x=document.createElement('span')
        x.textContent=Number((i*2.8).toFixed(1))+' s'
        axis.append(x)
    }
    root.append(axis)
    for(const [name,bit,fill] of [['目标在场',0,'#bd722e'],['中心遮挡',256,'#885474'],['测距报警',8,'#ae6250'],['图像报警',16,'#7d589c'],['区内占道',32,'#bb4025'],['上层许可',1,'#3573a0'],['执行许可',2,'#047864'],['静止条件',512,'#5f7b82']]){
        const title=document.createElement('span'),track=document.createElement('div')
        title.textContent=name
        track.className='track'
        let a=-1
        for(let i=0;i<=n;i++){
            const on=i<n&&(bit?samples[i][6]&bit:samples[i][3]!=null)
            if(on && a<0)a=i
            if(!on && a>=0){
                const bar=document.createElement('i')
                bar.style.cssText='left:'+100*a/n+'%;width:'+100*(i-a)/n+'%;background:'+fill
                bar.title=name+' '+a*20+' – '+i*20+' ms'
                track.append(bar)
                a=-1
            }
        }
        const cursor=document.createElement('span')
        cursor.className='cursor'
        track.append(cursor)
        track.onclick=e=>{halt();const rect=track.getBoundingClientRect();go(14000*(e.clientX-rect.left)/rect.width)}
        root.append(title,track)
    }
    const jumps=$('jumps')
    jumps.replaceChildren()
    for(const [name,at] of [['目标出现',run.expected_ms],['首次报警',run.alarm_ms],['首次入区',run.entry_ms],['MIT 变化',run.change_mit],['命令回零',run.zero_ms],['首次停稳',run.stable_ms]]){
        const btn=document.createElement('button')
        btn.innerHTML=name+'<b>'+label(at)+'</b>'
        btn.disabled=at==null||at>=14000
        btn.onclick=()=>{halt();go(at)}
        jumps.append(btn)
    }
}
function button(k,aux){
    const r=scene.runs[k],b=document.createElement('button')
    b.className='trial'
    b.dataset.key=k
    b.setAttribute('aria-pressed',String(which===k))
    const label=aux?alternatives[k]:!r?'—':r.entry_ms==null?'未入区':r.stable_margin_ms==null?'无配对':times(r.stable_margin_ms)
    b.title=title(k)
    b.innerHTML='<b>'+label+'</b><span class="'+tone(r)+'">'+score(r)+'</span>'
    b.onclick=()=>{which=k;refresh()}
    return b
}
function matrix(){
    text('direction',(direction==='plus'?'南→北':'北→南')+'　·　目标速度')
    for(const d of ['plus','minus'])$(d).setAttribute('aria-pressed',String(d===direction))
    const matrix=$('matrix')
    matrix.innerHTML='<span>方案</span><span>0.8 m/s</span><span>1.25 m/s</span>'
    for(const [a,b,c] of strategies){
        const heading=document.createElement('div')
        heading.innerHTML='<b>'+b+'</b><small>'+c+'</small>'
        matrix.append(heading)
        for(const v of ['slow','fast'])matrix.append(button(cases(direction,v,a),false))
    }
    $('other').replaceChildren(...Object.keys(alternatives).map(k=>button(k,true)))
}
function showFrame(i){
    frameId=Math.min(140,Math.max(0,i))
    const code=run.frames[frameId*2+cameraId]||[]
    const t=frameId*100-4*cameraId
    const paintFrame=(id,cols)=>{
        const ctx=$(id).getContext('2d')
        ctx.fillStyle='#74808f';ctx.fillRect(0,0,96,27)
        ctx.fillStyle='#505c60';ctx.fillRect(0,27,96,27)
        ctx.fillStyle='#d6301e'
        let n=0
        for(let j=0;j<cols.length;j+=2){
            const w=cols[j+1]-cols[j],h=code[1]-code[0]
            ctx.fillRect(cols[j],code[0],w,h)
            n+=w*h
        }
        return n
    }
    const n=paintFrame('prior',code.slice(2,4)),m=paintFrame('after',code.slice(4))
    text('priorcaption','重绘无遮挡 · '+n+' 红像素')
    text('aftercaption','合成实录 · '+m+' 红像素')
    text('framedetail',(cameraId?'后摄':'前摄')+'　'+t+' ms　'+(!n?'画面无红色标记。':
        (n===m?'标记未被遮挡':m===0?'标记完全遮挡':'标记局部遮挡')+'。'+
        (n>=9&&m<9?'遮挡后低于 9 像素触发阈值。':m>=9?'可触发识别。':'原图已不足 9 个红像素。')))
    $('front').setAttribute('aria-pressed',String(cameraId===0))
    $('rear').setAttribute('aria-pressed',String(cameraId===1))
    $('prevFrame').disabled=frameId===0
    $('nextFrame').disabled=frameId===140
}
function frameJump(i,cam){
    halt()
    cameraId=cam
    go(i*100-4*cam)
    showFrame(i)
}
$('front').onclick=()=>frameJump(frameId,0)
$('rear').onclick=()=>frameJump(frameId,1)
$('prevFrame').onclick=()=>frameJump(frameId-1,cameraId)
$('nextFrame').onclick=()=>frameJump(frameId+1,cameraId)
function camera(){
    $('camera').hidden=!run
    if(!run)return
    cameraId=run.shot?.[1]??0
    text('camtotal','本项双路部分遮挡 '+run.partial_frames+' 帧，完全遮挡 '+run.full_frames+' 帧，丢失触发 '+run.lost_frames+' 帧。测距被挡 '+run.masked_range+' 次。')
    $('locate').disabled=!run.shot
    $('locate').onclick=()=>{if(run.shot)frameJump(Math.round(run.shot[0]/100),run.shot[1])}
}
function refresh(){
    halt()
    const i=Number($('site').value)
    scene=maps[i];run=scene.runs[which]
    $('pair').hidden=preview
    text('pair',preview?'局部预览':'对照 '+maps[(i+16)%32].id)
    text('title',scene.id+' · '+scene.name)
    text('dimensions',scene.size.join(' × ')+' m　/　'+(scene.runs.avoid_clear?'绕行连通':'绕行无路'))
    matrix()
    camera()
    $('detail').hidden=!run
    $('no_route').hidden=!!run
    if(!run){text('metrics','');paint();return}
    samples=unpack(run.stream,7);path=unpack(run.path,2)
    text('trialname',title(which)+' · '+score(run))
    text('meta','签收 '+run.signed+' / 3　·　'+run.length_m.toFixed(2)+' m　·　'+(run.end_ms/1000).toFixed(1)+' s')
    const details=[]
    if(run.entry_ms==null)details.push(which.endsWith('clear')?'空场未检验横穿制动':'目标未进入占道区，不能据此验证制动')
    else{
        if(run.stable_margin_ms==null)details.push('首次入区没有可配对的停稳确认')
        else details.push('首次入区比停稳确认'+(run.stable_margin_ms<0?'早 ':'晚 ')+Math.abs(run.stable_margin_ms)+' ms')
        details.push(run.events.length+' 次入区，'+run.events.filter(e=>e[2]).length+' 次满足前置静止条件')
    }
    if(run.high_ms||run.overlap_ms)details.push('占道与上层许可重叠 '+run.high_ms+' ms，与执行许可重叠 '+run.overlap_ms+' ms')
    if(run.reason!=='complete')details.push(({geometry_outside_arrival:'到点几何超限',drift_rotation:'旋转漂移',hold_timeout:'停等超时',action_timeout:'任务超时'})[run.reason]||'任务未完成')
    if(run.unsigned)details.push(run.unsigned+' 张点检图未签收')
    text('highlight',details.join('。')+'。')
    $('highlight').classList.toggle('fail',!run.usable)
    text('metrics','目标最小间隙 '+(run.gap_mm==null?'—':run.gap_mm.toFixed(1)+' mm')+'　·　停等 '+(run.hold_ms/1000).toFixed(2)+' s　·　末端距起点 '+(run.home_mm==null?'—':run.home_mm.toFixed(1)+' mm'))
    timeline()
    go(run.entry_ms??run.shot?.[0]??run.expected_ms??5000)
}
function find(){
    const trials=maps.flatMap((m,i)=>Object.entries(m.runs).filter(([k,r])=>r.partial_frames).map(([k,r])=>[i,k,r.shot]))
    if(!trials.length)return
    const current=trials.findIndex(([i,k])=>maps[i]===scene&&k===which)
    const [i,k,shot]=trials[(current+1)%trials.length]
    $('site').value=i
    which=k
    direction=k.includes('minus')?'minus':'plus'
    refresh()
    frameJump(Math.round(shot[0]/100),shot[1])
    $('camera').scrollIntoView({block:'center'})
}
for(let i=0;i<maps.length;i++)$('site').add(new Option(maps[i].id+' · '+maps[i].name,i))
$('site').onchange=refresh
$('pair').onclick=()=>{$('site').value=(Number($('site').value)+16)%32;refresh()}
for(const d of ['plus','minus'])$(d).onclick=()=>{
    if(which in alternatives)which='direct_'+d+'slow'
    else which=which.replace(direction,d)
    direction=d
    refresh()
}
$('find').disabled=!all.some(r=>r.partial_frames)
$('find').onclick=find
$('seek').oninput=()=>{halt();go(Number($('seek').value))}
$('prev').onclick=()=>{halt();go(index*20-20)}
$('next').onclick=()=>{halt();go(index*20+20)}
$('play').onclick=()=>{
    if(timer){halt();return}
    if(index===samples.length-1)go(0)
    text('play','暂停')
    timer=setInterval(()=>{go((index+1)*20);if(index===samples.length-1)halt()},20)
}
totals()
refresh()
</script>
</body></html>"""
