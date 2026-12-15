"""Whole-route simulation only. Keep sr9 and fit1 outputs physically separate."""
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import numpy as np
from s2r_frontier import transfer as run,age
from s2r_mission.branch import read,require,m,csv_out
from . import train,forecast

SOURCE=Path('视觉/接近串联01')
def base(o):
    src=o/SOURCE
    rows={}
    for f in ['迁移核验/迁移.csv','联合/接近对照.csv']:
        for r in read(src/f):
            if r['version']!='screen':continue
            d=r.get('model','sr9');s=r['site']
            p=src/r['source'] if 'source' in r else src/'policy'/r['path']
            root=src/('screen' if 'source' in r else 'policy/screen')
            require((s,d) not in rows and p.resolve().is_relative_to(src.resolve()),'reference')
            rows[s,d]=dict(site=s,model=d,root=root,trace=p,record=r)
    require(len(rows)==188 and sum(d=='sr9' for s,d in rows)==156,'sets')
    return rows

def channel(d):return {'sr9':'simA','fit1':'simB'}[d]
def select(rows,variant,new):
    result=[]
    for (site,d),r in rows.items():
        t=None
        if variant=='predict':
            with np.load(r['root']/(site+'.npz')) as z:
                for x in z['choices']:
                    if forecast.propose(int(x[2]),*forecast.predict(new,x[3:13]))!=x[2]:t=int(x[0]);break
        else:
            from . import after
            t=after.first(r,variant,new)
        result.append(dict(site=site,model=d,execute=int(t is not None),first=t,trace=r['record']['trace']))
    return sorted(result,key=lambda x:(x['site'] not in ('P46','P69','P04','P11','P116','P38'),x['site'],x['model']))

def switches(stack,variant,new):
    if variant=='predict':
        stack.enter_context(patch.object(run.gate,'Screen',forecast.factory(new)))
    else:
        from . import after
        after.install(stack,variant,new)

def task(job):
    o,out,model,margin,new,s,d,variant=job
    root=out/channel(d)
    with ExitStack() as stack:
        switches(stack,variant,new)
        row=run.execute((o,root,model,margin,s,d))
    m.write(root/(s+'.json'),row)
    print('ran',variant,s,d,row['item']['entry']['row']['reason'],flush=True)
    return row

def config(o,trained,variant):
    maps,model,meta=run.setup(o)
    rows=base(o)
    new=train.load(trained)
    cases=select(rows,variant,new)
    dependencies=[Path(__file__),Path(run.__file__),Path(forecast.__file__),Path(train.__file__),train.PLAN]
    if variant!='predict':
        from . import after
        dependencies+=after.dependencies(variant)
    spec=dict(variant=variant,offline=True,code={f.name:m.sha(f) for f in dependencies},base=m.sha(o/SOURCE/'SHA256SUMS'),
              forecast=m.sha(trained/'训练.json'),meta=meta,cases=cases)
    return maps,model,new,spec

def launch(o,trained,dest,variant,n):
    require(1<=n<=24,'parallel limit')
    maps,model,new,spec=config(o,trained,variant)
    dest.mkdir()
    m.write(dest/'冻结.json',spec)
    csv_out(dest/'排程.csv',spec['cases'])
    for d in ['sr9','fit1']:run.prepare(dest/channel(d),maps)
    jobs=[(o,dest,model,spec['meta']['margin'],new,a['site'],a['model'],variant) for a in spec['cases'] if a['execute']]
    print('queued',variant,len(jobs),flush=True)
    with ProcessPoolExecutor(n) as pool:
        results=list(pool.map(task,jobs))
    m.write(dest/'完成.json',results)

if __name__=='__main__':launch(*map(Path,sys.argv[1:4]),sys.argv[4],int(sys.argv[5]))
