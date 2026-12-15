"""Offline derived SVG atlas. Three named cohorts, never re-label old physical trials."""
import gzip,json,sys
from pathlib import Path
from html import escape
from html.parser import HTMLParser
from math import dist
import numpy as np
from .halls import scenes,extra,unseen,layouts,verify
from .catalog import read,load,require,csv_out
from .pair import receipt,sha

HEAD="""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>P30W 巡检轨迹图册</title><style>
*{box-sizing:border-box}body{background:#f1f4f6;color:#132c44;font:16px/1.55 system-ui,sans-serif;margin:0}
main{max-width:1230px;margin:auto;padding:34px 4vw}h1{font-size:clamp(26px,4vw,42px);margin:8px 0 4px}
h2{font-size:19px;margin:0}b{color:#00796b}p{margin:.6em 0}nav{display:grid;grid-template-columns:repeat(12,1fr);gap:5px;margin:20px 0 28px}
a{color:#006959;text-decoration:none}nav a{font:600 14px/2 system-ui;text-align:center;background:#fff;border-radius:6px}
nav a:hover,nav a:focus{color:white;background:#00796b}.cards{display:grid;grid-template-columns:repeat(2,1fr);gap:16px;align-items:start}
article{background:white;padding:20px;border-radius:13px;border-top:4px solid #d8e2e9;scroll-margin:15px}
article:target{border-color:#008572;box-shadow:0 0 0 2px #008572}small,td,th,summary{font-size:14px}
summary{cursor:pointer;color:#006959}small{color:#50677a}svg{width:100%;height:300px;margin:10px 0}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:4px 2px;border-bottom:1px solid #e2e9eb}td:first-child,th:first-child{text-align:left}
@media(max-width:820px){.cards{grid-template-columns:1fr}nav{grid-template-columns:repeat(6,1fr)}}
@media print{article{break-inside:avoid}nav{display:none}}</style>
<main id="top"><b>P30W-C0-HW0D3　/　本机 MuJoCo · 离线记录</b>
<h1>48 种环境的巡检轨迹</h1>
<p>点选编号查看路线，展开每张图的回执可核对到点前半秒。橙色 H 为起点和返航点，数字是取证顺序，青线为仿真机身中心轨迹。</p>
<small>每图选取一条已有仿真。P01–36 为采样时差组，P37–42 为摩擦系数 1.00 组，P43–48 为本轮 SR9 组。各组条件不同。采用仿真位置、合成面板、脚本化横穿。图上每 0.4 秒抽一点，误差按原始 50 Hz 轨迹复算，不能用来推断现场通过率。</small>
"""


def poly(points,h):
    require(len(points) and np.isfinite(points).all(),'bad path')
    return ' '.join(f'{x:.3f},{h-y:.3f}' for x,y in points)


def render(scene,meta,trace,title):
    sid=scene['id']
    label=escape(scene['name'])
    w,h=scene['size']
    with np.load(trace) as f:
        q=f['plant']
        require(f['mit'].shape==(len(q),16,6) and np.isfinite(f['mit']).all(),'control coverage')
    r=meta['result']
    require(r['id']==sid and r['complete'] and r['checks']==3 and len(meta['feedback'])==r['actions'] and
            abs(r['home_error']-dist(q[-1,:2],scene['start']))<1.e-8,'home or missing replies')
    path=poly(np.vstack([q[::20,:2],q[-1,:2]]),h)
    parts=[f'<article id="{sid}"><a style="float:right" href="#top">返回目录 ↑</a><h2>{sid}　{label}</h2>',
          f'<small>{title}　·　{w} × {h} m　·　{r["sim_s"]:.1f} 秒</small>',
          f'<svg role="img" aria-label="{label}巡检路径" viewBox="-.1 -.1 {w+.2} {h+.2}">',
          f'<rect width="{w}" height="{h}" fill="#f2f6f8" stroke="#b1c1d0" stroke-width=".04"/>']
    for a,b,c,d,_ in scene['boxes']:
        parts.append(f'<rect x="{a}" y="{h-d}" width="{c-a}" height="{d-b}" fill="#8298aa"/>')
    parts.append(f'<polyline points="{path}" fill="none" stroke-linejoin="round" stroke="#008572" stroke-width=".085"/>')
    for j,(x,y) in enumerate([scene['start'],*scene['points']]):
        fill='#c35325' if not j else '#163450'
        parts.append(f'<circle cx="{x}" cy="{h-y}" r=".41" fill="{fill}"/><text x="{x}" y="{h-y+.16}" text-anchor="middle" font-size=".45" fill="white">{j or "H"}</text>')
    items=[]
    ok=0
    for i,item in enumerate(meta['feedback']):
        k=item['ms']//20
        _,p,g,inspect=meta['tasks'][i]
        a=receipt(q[k-25:k],p,g)
        require(item['index']==i and item['accepted'] and abs(item['velocity']-a['m_s'])<1.e-7,'feedback')
        ok+=int(a['pass_window'])
        action='取证' if inspect else '返航' if i==len(meta['tasks'])-1 else '行进'
        items.append(f'<tr><td>{i+1} {action}</td><td>{k*.02:.1f}</td><td>{1000*a["m"]:.1f}</td><td>{a["deg"]:.2f}</td><td>{1000*a["m_s"]:.3f}</td><td>{a["rad_s"]:.4f}</td></tr>')
    parts.append(f'</svg><b>回执复核 {ok}/{len(items)}</b>　返航误差 {1000*r["home_error"]:.1f} mm　停稳确认 {r["stop_ms"]} ms')
    parts.append(f'<p>{escape(scene["challenge"])}</p><details><summary>展开每一步的末 25 拍最大偏差与速度</summary><table>')
    parts.append('<tr><th>步骤</th><th>秒</th><th>mm</th><th>度</th><th>mm/s</th><th>rad/s</th></tr>')
    parts.extend(items)
    parts.append('</table><small>上限依次为 80 mm、5°、10 mm/s、0.05 rad/s。</small></details></article>')
    return ''.join(parts),dict(layout=sid,cohort=title,receipts=len(items),matched=ok,sim_s=r['sim_s'],
                               home_m=r['home_error'],stop_ms=r['stop_ms'],file=str(trace),sha256=sha(trace))


class Audit(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids=set()
        self.links=set()
        self.svgs=0
    def handle_starttag(self,tag,attrs):
        at=dict(attrs)
        require(tag not in ('script','iframe','form','object') and 'src' not in at,'unexpected content')
        if tag=='svg':self.svgs+=1
        if 'id' in at:self.ids.add(at['id'])
        if 'href' in at:self.links.add(at['href'])


def run(first,mid,base,out):
    rooms=scenes()+extra()+unseen()+layouts()
    require([s['geometry'] for s in verify(rooms[42:])]==[s['geometry'] for s in read(base/'新增巡检/布局48.csv')],'old room')
    refs={r['layout']:r for r in read(mid/'巡检索引/整圈96.csv') if r['variant']=='v5' and float(r['mu'])==1.}
    last={r['id']:r for r in read(base/'新增巡检/巡检.csv') if r['model']=='sr9'}
    cards=[]
    rows=[]
    for k,s in enumerate(rooms,1):
        sid=s['id']
        if k<37:
            trace=first/(sid+'.npz')
            with gzip.open(first/(sid+'.json.gz')) as f:doc=json.load(f)
            require(doc['result']==load(first/(sid+'.json')),'old summary')
            title='采样时差组'
        elif k<43:
            trace=mid/refs[sid]['trajectory']
            require(sha(trace)==refs[sid]['trajectory_sha256'] and sha(trace.with_suffix('.json'))==refs[sid]['decision_sha256'],'mid')
            doc=load(trace.with_suffix('.json'))
            title='摩擦 1.00 组'
        else:
            trace=base/'新增巡检/sr9'/(sid+'.npz')
            require(sha(trace)==last[sid]['sha256'],'last')
            doc=load(trace.with_name(sid+'_events.json'))
            title='本轮 SR9'
        card,row=render(s,doc,trace,title)
        cards.append(card)
        rows.append(row)
    nav=''.join('<a href="#{0}">{0}</a>'.format(x['layout']) for x in rows)
    html=HEAD+'<nav>'+nav+'</nav><div class="cards">'+''.join(cards)+'</div></main></html>'
    checker=Audit()
    checker.feed(html)
    checker.close()
    require(len(checker.ids)==49 and checker.svgs==48 and checker.links=={'#'+k for k in checker.ids},'links')
    with (out/'48图巡检轨迹.html').open('x') as f:f.write(html)
    csv_out(out/'原始轨迹.csv',rows)
    print(len(cards),sum(r['matched'] for r in rows),sum(r['receipts'] for r in rows))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
