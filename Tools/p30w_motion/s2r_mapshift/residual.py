"""Intervention on simulated yaw using the measured camera/IMU disagreement scale."""
import sys,json,math,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from unittest.mock import patch
from .source import load,put,read,HERE,sha,require
from . import world,dispatch,freeze,score
DATA=HERE.parent/'sync/正式/验证分窗.csv'
ARMS=('front','rear','mean')
def cases(sites):
    rows=[x for x in read(DATA) if x['phase']=='D' and x['clock']=='11' and x['intervals']=='10' and x['slide']=='0']
    return [dict(index=i,site=sites[i%len(sites)],event=x['event'],first=int(x['first']),last=int(x['last']),
             duration=float(x['duration_ms']),arm=a,error=float(x[a])) for i,x in enumerate(rows) for a in ARMS]
def perturb(row,mode,age):
    require(mode=='jitter' and 900<row['duration']<1100 and math.isfinite(row['error']),'condition')
    return 0.,math.radians(row['error'])*min(1.,age/row['duration']) if 0<=age<1800 else 0.
def folder(dest,row):return dest/(str(row['index']).zfill(2)+'_'+row['arm'])
def execute(target,r,m):
    with patch.object(world,'pulse',lambda mode,age:perturb(r,mode,age)):
        return dispatch.run(folder(target,r)/(r['site']+'_jitter'),r['site'],'jitter',m)
def measure(target,r,m):
    src=folder(target,r)
    d=json.loads((src/(r['site']+'_jitter/log.json')).read_text())
    require(d['trigger'] is not None,'missing trigger')
    import numpy as np
    with np.load(src/(r['site']+'_jitter/trace.npz'),allow_pickle=False) as z:
        a=z['sensors']
        t=z['state'][1:]
        offset=np.where((a[:,0]>=d['trigger'])&(a[:,0]<d['trigger']+1800),
            np.minimum(1,(a[:,0]-d['trigger'])/r['duration'])*np.deg2rad(r['error']),0.)
        require(np.max(abs(a[:,3]-t[:,45]-offset))<=.0000051 and np.max(abs(t[:,:2]-a[:,1:3]))<=.00000051,'wrong stimulus')
    base,acts,frames,xy,axes,brake=score.one((src,r['site'],'jitter',m))
    resume=bool(d['stop'].get('resume'))
    success=base['outcome']=='complete' and base['visits']==3 and base['home_mm']<=80 and not base['invalid'] and base['lower_m']>0 and base['settled']
    return dict(**r,verified=int(success),trigger=d['trigger'],outcome=base['outcome'],stops=int(bool(brake)),resumed=int(resume),
        correction_ms=brake[0]['release_ms'] if brake else 0,peak_yaw=max(v['yaw_deg'] for v in acts),
        elapsed=base['elapsed_ms'],clearance=base['lower_m'],home=base['home_mm'],ticks=base['ticks'],
        shots=len(frames)*3,trace=base['trace'],ledger=base['events'])
def run(target,n,check_only=False):
    freeze.check()
    maps=load()
    rows=cases(list(maps))
    plan=dict(rows=rows,files={f.name:sha(f) for f in (Path(__file__),HERE/'角差补测.md',DATA,HERE/'冻结.json')})
    if check_only:require(json.loads((target/'登记.json').read_text())==plan,'manifest')
    else:
        target.mkdir()
        put(target/'登记.json',plan)
        for r in rows:folder(target,r).mkdir()
    with ProcessPoolExecutor(n) as pool:
        if not check_only:
            futures={pool.submit(execute,target,r,maps[r['site']]):r for r in rows}
            for i,f in enumerate(as_completed(futures),1):print(i,futures[f]['arm'],*f.result(),flush=True)
        records=list(pool.map(measure,[target]*len(rows),rows,[maps[r['site']] for r in rows]))
    out=target/'对照.csv'
    if not check_only:score.dump(out,records)
    require(read(out)==[{k:str(v) for k,v in rec.items()} for rec in records],'recompute')
    for arm in ARMS:
        rr=[x for x in records if x['arm']==arm]
        print(arm,len(rr),*[sum(x[k] for x in rr) for k in ('verified','stops','resumed','ticks')])
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]),len(sys.argv)>3)
