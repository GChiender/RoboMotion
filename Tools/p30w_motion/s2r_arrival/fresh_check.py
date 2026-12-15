"""Verify the new layouts, the surface, common task, decision prefix and physical results."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from . import fresh as q,evaluate as e
from .batch import m,require,csv_out

def compare(job):
    o,dest,model,new,cfg,s,surface=job
    results=[[] for _ in range(5)]
    for v in q.VERSIONS:
        root=dest/surface/v
        item=m.load(root/(s+'.json'))
        f,row,steps,photos,choices,arr=e.verify_one(o,cfg['sites'],model,new,cfg['meta'],root,s,'sr9',v,item)
        require(row['surface']==surface and row['site']==s and row['model']=='sr9','surface or model')
        terrain=m.load(f.parent.parent/'result.json')['meta']
        require(terrain['angle']=={'DW':-2.25,'W':0}[surface] and terrain['strip'],'slope')
        ids=dict(site=s,variant=v,surface=surface,model='sr9')
        rev=m.load(f.with_name('review.json'))
        if v=='baseline':
            baseline=f;goal=rev['tasks'];reference=row
        require(goal==rev['tasks'] and len(goal)==row['tasks'],'tasks')
        with np.load(baseline) as a,np.load(f) as z:k,kind=e.prefix(a,z)
        require(kind=='none' and row['trace']==reference['trace'] or kind==v,'different trajectory')
        results[0].append(dict(**ids,run=1,old=reference['strict'],reference=reference['trace'],old_steps=reference['steps'],
            old_signed=reference['signed'],shared_ticks=k,change=kind,source=str(f.relative_to(dest)),**e.key_metrics(row)))
        for entries,result in zip((choices,arr,steps,photos),results[1:]):
            result.extend({**r,**ids} for r in entries)
    return results

def audit(o,trained,dest,out,n):
    model,new,cfg,rows,tasks=q.setup(o,trained)
    require(cfg==m.load(dest/'设计.json'),'design')
    for v in q.VERSIONS:
        for surface in q.SURFACES:
            require(m.load(dest/surface/v/'sync100/late/45/normal/normal/bounded/地图.json')==cfg['sites'],'map')
    require([m.load(dest/z/v/(s+'.json')) for s,v,z in cfg['plan']]==m.load(dest/'完成.json'),'coverage')
    with ProcessPoolExecutor(n) as pool:
        data=list(pool.map(compare,[(o,dest,model,new,cfg,s,q0) for s in cfg['sites'] for q0 in q.SURFACES]))
    out.mkdir()
    for i,name in enumerate(('任务','选择','到位','回执','取证')):
        rows=[r for a in data for r in a[i]]
        csv_out(out/(name+'.csv'),rows)
        if i==0:
            for v in q.VERSIONS:
                for surface in q.SURFACES:
                    selected=[r for r in rows if r['variant']==v and r['surface']==surface]
                    print(surface,v,len(selected),sum(x['strict'] for x in selected),sum(x['change']!='none' for x in selected),
                       [(x['site'],x['reason']) for x in selected if not x['strict']])
if __name__=='__main__':audit(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
