"""Independent wall-clock stress schedules for fixed geometry. Times are not accessible to the adapter."""
import sys
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor,as_completed
from s2r_watch import phase
from . import split,study as p
from .study import HERE,world,study,sha,load,write,require

TIMES=(4451,5753,7309,9961,11981,15551)
def matrix():
    data={}
    for j,t in enumerate(TIMES):
        spec,tasks=split.scheduled()
        sites=world.FULL[j%2::2]
        jobs=[k for k in tasks if k[0] in sites and k[1] in ('avoid_clear','avoid_left','avoid_right')]
        require(len(jobs)==6,'roster')
        for s,k,_ in jobs:
            c=spec['conditions'][k][s]
            c.update(start=t-c['at'],reference=t)
            require(c['start']>0 and t+3980<=20000 and c['speed']==0.,'duration')
        spec.update(horizon=20000,jobs=jobs)
        for mode in ('native','wait'):
            data[f'{t}-{mode}']=dict(cfg=spec,tasks=jobs,mode=mode,time=t,horizon=20000)
    cfg,seq=split.scheduled()
    data['known-native']=dict(cfg=cfg,tasks=seq,mode='native',time=0,horizon=14000)
    return data

def pins():
    return dict(split.pins(),**{f.name:sha(f) for f in (Path(__file__),HERE/'异时计划.md')})
def run(args):
    root,meta,model,task=args
    s,k,a=task
    with patch.object(phase,'MS',meta['horizon']):
        if meta['mode']=='wait':
            with patch.object(p.restart,'Reconfirm',p.adapter()):
                r=study.timed((root,model,meta['cfg'],*task))
        else:r=study.timed((root,model,meta['cfg'],*task))
    print('DONE',root.name,s,k,r['record']['trace'][:10],flush=True)
    return r
def launch(root,n):
    spec=matrix()
    stamps=pins()
    root.mkdir()
    write(root/'设计.json',dict(parent=p.PIN,inputs=stamps,device=False,scenario=spec))
    model=study.model()
    for name,d in spec.items():
        for s,k,a in d['tasks']:
            f=root/name/k/a/'mask/alert'
            if not f.exists():study.runs.e.previous.sim.tx.prepare(f,d['cfg']['maps'])
    # Submit from both ends of the schedule before the remaining times.
    order=sorted(spec,key=lambda k:(spec[k]['time'] not in (4451,15551),k))
    with ProcessPoolExecutor(n) as pool:
        jobs={name:[pool.submit(run,(root/name,spec[name],model,t)) for t in spec[name]['tasks']] for name in order}
        for f in as_completed([v for group in jobs.values() for v in group]):f.result()
        write(root/'回执.json',{k:[f.result() for f in jobs[k]] for k in spec})
    require(stamps==pins(),'changed')

if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]))
