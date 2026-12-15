"""Read only generated camera outputs. Offline timing and missed-event audit."""
from pathlib import Path
import csv
from .vision_scene import SITES,VARIANTS,CASES,TIMES,observe

def save(out,name,rows):
    with (out/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        dst=csv.DictWriter(f,fieldnames=list(rows[0]))
        dst.writeheader()
        dst.writerows(rows)

def frames(out):
    rows=[]
    for site in SITES:
        for v in VARIANTS:
            rows.extend(observe(site,v))
    if len(rows)!=len(SITES)*len(VARIANTS)*7*len(TIMES):
        raise ValueError('camera roster')
    save(out,'预警',rows)
    return rows

def results(out,rows):
    from .vision_scene import PINS,mj
    from .vision_score import score,metrics
    from hashlib import sha256
    import json
    events=score(rows)
    if len(events)!=220:
        raise ValueError('event roster')
    save(out,'事件',events)
    summary=dict(rows=len(rows),events=len(events),sites=SITES,version=mj.__version__,
                 synthetic=True,device=False,pins=PINS,sha256=sha256((out/'预警.csv').read_bytes()).hexdigest(),
                 **metrics(events))
    with (out/'统计.json').open('x',encoding='utf-8') as f:
        f.write(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    return summary

def main(out):
    out.mkdir()
    rows=frames(out)
    summary=results(out,rows)
    supplement(out,rows,medium(out)+extended(out))
    return summary

def medium(out):
    rows=[r for s in SITES for r in observe(s,'normal',['medium'])]
    if len(rows)!=1024:
        raise ValueError('additional speed')
    save(out,'中速',rows)
    return rows

def extended(out):
    others=['U'+str(n) for n in range(801,833) if 'U'+str(n) not in SITES]
    rows=[r for s in others for r in observe(s,'normal',['medium'])]
    if len(rows)!=7168:
        raise ValueError('other 28 maps')
    save(out,'中速扩展',rows)
    return rows

def supplement(out,rows,more):
    import json
    from .vision_score import score,bridge,metrics
    from .vision_scene import layout
    from patrol30 import route
    groups={s['site'] for s in more}
    if groups!={'U'+str(n) for n in range(801,833)}:
        raise ValueError('sites')
    directions=set()
    for s in groups:
        m,c,a,b=layout(s)
        p,q=list((c-1.75*b)[:2]),list((c+1.75*b)[:2])
        if not route.clear(m,p,q,.14):
            raise ValueError('static clearance')
        directions.add(tuple(a.round(5)))
    event=score(more)
    if len(event)!=128:
        raise ValueError('missing events')
    summary=dict(bridge=bridge(rows),medium=metrics(event),medium_bridge=bridge(more),
                 sites=len(groups),directions=len(directions),rows=len(more),device=False)
    with (out/'补充.json').open('x',encoding='utf-8') as f:
        f.write(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    return summary
