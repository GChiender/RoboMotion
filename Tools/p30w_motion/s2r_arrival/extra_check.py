from pathlib import Path
import sys
import numpy as np
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor
from . import evaluate as e,extend as x
from .batch import m,require,csv_out

def check(job):
    o,src,dest,history,s,surface,model,new,cfg,maps,data=job
    special=s=='P11'
    root=(dest/'C' if special else dest)/surface/'pulse'
    base=history/'runs/C' if special else src/surface/'baseline'
    record=m.load(root/(s+'.json'))
    ref=m.load(base/('record.json' if special else s+'.json'))
    scenes=maps if special else cfg['sites']
    require(m.load(root/'sync100/late/45/normal/normal/bounded/地图.json')==scenes,'layout')
    with x.alt.overlay(data) if special else nullcontext():
        old,oldrow,*_=e.verify_one(o,scenes,model,new,cfg['meta'],base,s,'sr9','baseline',ref)
        f,row,steps,photos,decisions,arr=e.verify_one(o,scenes,model,new,cfg['meta'],root,s,'sr9','pulse',record)
    header=m.load(f.parent.parent/'result.json')
    require(header['surface']==surface and header['meta']['angle']=={'W':0.,'DW':-2.25}[surface] and header['meta']['strip'],'floor')
    with np.load(old) as a,np.load(f) as z:k,kind=e.prefix(a,z)
    require(kind=='hold' or kind=='none' and row['trace']==oldrow['trace'],'prefix')
    serving=None
    if special:
        with np.load(f.parent.parent/'async.npz') as z:serving=x.alt.admission(z['capture'],data)
    ids=dict(site=s,surface=surface,variant='pulse',model='sr9',timing='C' if special else 'D')
    r=dict(**ids,served=serving,run=1,old=oldrow['strict'],reference=oldrow['trace'],old_steps=oldrow['steps'],
            old_signed=oldrow['signed'],shared_ticks=k,change=kind,source=str(f.relative_to(dest)),**e.key_metrics(row))
    return [[r]]+[[{**v,**ids} for v in rows] for rows in (decisions,arr,steps,photos)]

def run(o,trained,before,history,dest,out,n):
    model,new,cfg,maps,data,plan=x.design(o,trained,before,history)
    require(m.load(dest/'设计.json')==plan,'settings')
    items=[m.load((dest/'C' if s=='P11' else dest)/z/'pulse'/(s+'.json')) for s,z in plan['jobs']]
    require(items==m.load(dest/'完成.json'),'jobs')
    with ProcessPoolExecutor(n) as pool:
        groups=list(pool.map(check,[(o,before,dest,history,s,z,model,new,cfg,maps,data) for s,z in plan['jobs']]))
    out.mkdir()
    for i,tag in enumerate(('任务','选择','到位','回执','取证')):
        rows=[r for g in groups for r in g[i]]
        csv_out(out/(tag+'.csv'),rows)
        if not i:
            for t,z in [('D','W'),('D','DW'),('C','DW')]:
                sub=[r for r in rows if r['surface']==z and r['timing']==t]
                print(t,z,len(sub),sum(r['strict'] for r in sub),'changed',sum(r['change']=='hold' for r in sub),
                 'stops',[(r['site'],r['reason']) for r in sub if not r['strict']])
if __name__=='__main__':run(*map(Path,sys.argv[1:7]),int(sys.argv[7]))
