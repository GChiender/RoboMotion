"""Precommit relative-phase stress times from independent empty simulated trajectories."""
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import sys
from . import matrix,experiment as exp
from .experiment import old,study,load,sha,write,HERE,require

DELAYS=(100,900,1800)
NAMES=['old','new']

def clock(site):
    path=HERE/'先导/standard/medium/avoid_clear/lookout'
    doc,=path.rglob(site+'_sr9_flat_clean/review.json')
    require(load(doc)['restarts']==[],'disturbed clock')
    event=next(e for e in load(doc)['events'] if e['initial_watch']=='released')
    t=event['ms']
    require(t==(7600 if site in ('U801','U826') else 7800),'pilot clock')
    return t

def build():
    previous=exp.config()['cases']['standard']
    new=matrix.cases()[0]['standard']
    times={s:clock(s) for s in exp.PILOT}
    cases={};jobs=[]
    for n in DELAYS:
        for label,raw in zip(NAMES,(previous,new)):
            batch=label+str(n)
            d=deepcopy(raw)
            cfg=d['cfg']
            seq=[]
            for site in exp.PILOT:
                onset=(3000 if label=='old' else times[site])+n+1418
                for k in ('avoid_left','avoid_right'):
                    c=cfg['conditions'][k][site]
                    c.update(start=onset-c['at'],reference=onset)
                    require(c['start']>0 and c['target'] and c['speed']==0 and onset+3980<20000,'timing')
                    seq.append([site,k,'lookout'])
                    jobs.append([batch,'medium',*seq[-1]])
            d.update(horizon=20000,tasks=seq,origin=label,offset=n)
            cfg.update(horizon=20000,jobs=seq)
            cases[batch]=d
    return cases,jobs

def plan():
    cases,jobs=build()
    return dict(cases=cases,jobs=jobs,stage='phase',inputs=exp.pins(),extra=matrix.stamps(),
      scheduler=sha(Path(__file__)),plan=sha(HERE/'相位计划.md'),device=False)

def launch(root,n):
    spec=plan()
    require(not root.exists() and 1<=n<=16,'launch')
    root.mkdir()
    write(root/'设计.json',spec)
    model=study.model()
    jobs=[]
    for j in spec['jobs']:
        d=spec['cases'][j[0]]
        p=old.folder(root,j)/j[3]/j[4]/'mask/alert'
        if not p.exists():study.runs.e.previous.sim.tx.prepare(p,d['cfg']['maps'])
        jobs.append((old.run if d['origin']=='old' else exp.run,(root,model,d,j)))
    with ProcessPoolExecutor(n) as pool:
        futures=[pool.submit(fn,arg) for fn,arg in jobs]
        for f in as_completed(futures):f.result()
        require(spec==plan(),'input changed')
        write(root/'回执.json',[f.result() for f in futures])

if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]))
