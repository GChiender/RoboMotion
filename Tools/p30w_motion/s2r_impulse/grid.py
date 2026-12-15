"""Match every observed velocity increment and freeze settings before transfer."""
import sys,json
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
import numpy as np
from .segment import prepare,records,extract,require,check,output,sha,BASE,real,WHEELS,MS
from .motor import CANDIDATES,FIT,select

def error(segment,trace):
    s=segment
    x=trace[s.index]
    return (x[s.mask]-x[s.pre])-(s.real[s.mask]-s.real[s.pre])

def worker(job):
    case,arms=job
    data=defaultdict(list)
    for s in prepare(case):
        for a in arms:
            e=error(s,s.run(a)).T.copy().T  # keep each axis contiguous like the original scalar reduction
            data[s.name,a].extend((s.stamp,WHEELS[j],float(e[:,j].dot(e[:,j])),len(e)) for j in s.ids)
    results=[]
    for (key,(lag,tau)),rows in data.items():
        n=sum(r[3] for r in rows)
        results.append(dict(clip=key,lag=lag,tau=tau,events=len(rows),samples=n,
                    rmse=(sum(r[2] for r in rows)/n)**.5))
        if lag in (0,2) and not tau:
            refs={(int(v['event_ns']),v['axis']):v for v in real.load_rows(BASE/'迁移/逐次.csv')
                    if v['clip']==key and float(v['lag'])==lag}
            require(len(refs)==len(rows) and all(float(refs[t,j]['sq'])==e and int(refs[t,j]['n'])==n
                   for t,j,e,n in rows),'previous predictions')
    print(case[0],arms[0][0],len(results),flush=True)
    return results

def run(path,n):
    check()
    jobs=[(extract(*job),[p for p in CANDIDATES if p[0]==d]) for job in records()[0][:2] for d in (0,2,4,5.5)]
    with ProcessPoolExecutor(n) as pool:rows=[r for part in pool.map(worker,jobs) for r in part]
    best,flat,filtered=select(rows)
    path.mkdir(exist_ok=False)
    output(path,'搜索',rows)
    lock=dict(best=best,pure=flat,filtered=filtered,fit=FIT,grid_sha=sha(path/'搜索.csv'),historical=True,
              approach='mean_per_action_rmse',model_promoted=False,independent=False)
    with (path/'冻结.json').open('x') as f:print(json.dumps(lock,ensure_ascii=False,indent=2),file=f)
    print(lock,flush=True)

def load(path):
    lock=json.loads((path/'冻结.json').read_text())
    require(lock['grid_sha']==sha(path/'搜索.csv') and lock['fit']==list(FIT),'frozen search')
    entries=[dict(clip=r['clip'],lag=float(r['lag']),tau=int(r['tau']),events=int(r['events']),
              samples=int(r['samples']),rmse=float(r['rmse'])) for r in real.load_rows(path/'搜索.csv')]
    best,pure,filtered=select(entries)
    require([best,pure,filtered]==[tuple(lock[k]) for k in ('best','pure','filtered')],'changed selection')
    return tuple(tuple(lock[k]) for k in ('best','pure','filtered'))

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
