"""Read the physical route for each method, plus distinct frozen-localization tests."""
import sys,json
from pathlib import Path
import numpy as np
from s2r_mission.branch import m,read,require
from . import catalog,slide


def payload(root):
    base=root/catalog.TREES[0]
    maps=m.load(base/'全图/地图.json')
    cases={s:dict(id=s,label=g['label'],size=g['size'],points=g['points'],boxes=g['boxes'],home=g['start'],arms={})
           for s,g in maps.items()}
    tracks={}
    for r in read(base/'对照/全组.csv'):
        if r['model']!='sr9':continue
        s=r['site'];h=r['trace']
        if h not in tracks:
            path=root/r['source']
            require(m.sha(path)==h,'trace')
            with np.load(path) as z:
                p=z['plant'][:,:2]; require(len(p)*20==int(r['end_ms']),'time')
                tracks[h]=p[np.unique(np.r_[0:len(p):25,len(p)-1])].round(3).tolist()
        cases[s]['arms'][r['method']]=dict(trace=h,ok=int(r['strict']),reason=r['reason'],steps=int(r['steps']),
                tasks=int(r['tasks']),photos=int(r['photos']),signed=int(r['signed']),time=int(r['end_ms'])/1000,
                executed=not int(r['reused']),at=int(r['applied_ms'])/1000 if r['applied_ms'] else None)
    require(len(cases)==124 and all(len(v['arms'])==4 for v in cases.values()),'missing routes')
    slides=[]
    for it in slide.run(base)[0]:
        trace=it['trace']
        r,=[s for s in read(base/'对照/故障.csv') if s['trace']==trace and s['method']==it['method']]
        batch={'both':'压力','base':'压力','late':'按需','common':'共模'}[it['method']]
        job=next(x for x in read(base/(batch+'核验')/'任务.csv') if x['trace']==trace)
        with np.load(base/job['path']) as z:
            xy=z['plant'][int(r['onset'])//20-1:,:2]
        it['series']=(1000*np.linalg.norm(xy-xy[0],axis=1)).round(4).tolist()
        slides.append(it)
    return dict(cases=sorted(cases.values(),key=lambda r:int(r['id'][1:])),tracks=tracks,slides=slides)


def write(root,out):
    data=json.dumps(payload(root),ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    with out.open('x') as f:f.write(Path(__file__).with_name('viewer.html').read_text().replace('__DATA__',data))


if __name__=='__main__':write(*map(Path,sys.argv[1:]))
