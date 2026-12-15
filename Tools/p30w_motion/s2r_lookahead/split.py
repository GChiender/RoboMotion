from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys
from s2r_refuge import planner
from . import study as p
from .study import config,world,write,load,require,sha,study,HERE

def route(cfg,site):
    m=cfg['maps'][site]
    ref=cfg['closures'][site]
    old=ref['legs']
    start,goal=m['start'],old[0][0]
    point=[.5*(x+y) for x,y in zip(start,goal)]
    legs=[[point,*old[0]],*old[1:]]
    require(planner.allowed(m,ref['reservation'],legs),'path')
    return dict(ref,legs=legs)

def scheduled():
    cfg=config()
    for s in world.FULL:cfg['closures'][s]=route(cfg,s)
    return cfg,[t for t in cfg['jobs'] if t[0] in world.FULL]

def pins():
    return dict(p.inputs(),**{f.name:sha(f) for f in (Path(__file__),HERE/'分段计划.md')})

def launch(root,n,cfg,tasks,extra=None,worker=p.job):
    stamps=pins()
    root.mkdir()
    write(root/'设计.json',dict(parent=p.PIN,config=cfg,tasks=tasks,inputs=stamps,device=False,extra=extra))
    for s,k,a in tasks:
        path=root/k/a/'mask/alert'
        if not path.exists():study.runs.e.previous.sim.tx.prepare(path,cfg['maps'])
    model=study.model()
    with ProcessPoolExecutor(n) as pool:
        js=[pool.submit(worker,(root,cfg,model,t)) for t in tasks]
        for f in as_completed(js):f.result()
        write(root/'回执.json',[f.result() for f in js])
    require(stamps==pins(),'changed')

if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]),*scheduled())
