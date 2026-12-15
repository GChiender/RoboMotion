"""Sixteen full offline missions with the frozen observer and command clocks."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
import numpy as np
from s2r_reentry import brake
from s2r_reentry.brake import ex,trial,sha,write,load,require
from . import coast

ROOT=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_earlystop/coast'
OLD=brake.ROOT/'正式'
PIN='f51f7e387cadf548c8069452719bd0083ad22622dedbb6af4ae71b7cd9d5833d'


def inputs():
    d,_=brake.inputs()
    prior=load(OLD/'扩展回执.json')
    require(sha(OLD/'扩展回执.json')==PIN and
            all(sha(OLD/f)==digest for f,digest in prior['tables'].items()),'historical scores')
    jobs=[]
    for s in ('U808','U812','U814','U822'):
        for k in ('avoid_clear','avoid_left','avoid_right'):
            j=['standard','medium',s,k,'lookout']
            jobs.append(['split',j])
            if s=='U812' or (s=='U808' and k=='avoid_clear'):jobs.append(['even',j])
    require(len(jobs)==16,'budget')
    return d,dict(jobs=jobs,device=False,split=coast.SPLIT,source=brake.DESIGN,prior=PIN,
                  files={p.name:sha(p) for p in (ROOT/'plan.md',Path(__file__),Path(coast.__file__))})


def run(job):
    root,model,d,mode,j=job
    main=trial.sim.setup
    log=[]
    def setup(*a,**kw):
        w,p=main(*a,**kw)
        coast.attach(w,mode,log)
        return w,p
    with patch.object(trial.sim,'setup',setup):
        rec=ex.run((root,model,d,j))
    require(len(log)>160,'commands')
    folder=ex.old.folder(root,j)/j[3]/j[4]
    path=folder/(j[2]+'-raw.npz')
    leg,gz,n=map(np.asarray,zip(*log))
    with path.open('xb') as f:np.savez_compressed(f,leg=leg,gz=gz,n=n)
    print('finished',mode,j[2:4],len(log),flush=True)
    return dict(mode=mode,result=rec,raw=sha(path))


def launch(dest,n):
    require(1<=n<=5 and not dest.exists(),'workers or path')
    d,spec=inputs()
    dest.mkdir()
    write(dest/'设计.json',spec)
    model=ex.study.model()
    jobs=[]
    for mode,j in spec['jobs']:
        root=dest/mode/'三维'
        folder=ex.old.folder(root,j)/j[3]/j[4]/'mask/alert'
        if not folder.exists():ex.study.runs.e.previous.sim.tx.prepare(folder,d['cfg']['maps'])
        jobs.append((root,model,d,mode,j))
    with ProcessPoolExecutor(n) as pool:
        rows=list(pool.map(run,jobs))
    require(inputs()==(d,spec),'source changes')
    write(dest/'回执.json',rows)


if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]))
