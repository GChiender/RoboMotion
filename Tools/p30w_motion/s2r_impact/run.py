"""Causal, paired full-route patrol. Controller cannot access the fixture or its start time."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from s2r_reserve import experiment as e
from s2r_mission.branch import read
from s2r_reserve.experiment import sha,require,write,sim,fixture
from . import scene,entry
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_impact/main'
ORIG=e.rooms.O/'视觉/横穿余量01'
MJ=e.learn.g.mj
SITES=tuple('N'+str(i) for i in range(411,419))
KINDS=('sudden','lead','fringe','empty')
def design():
    require(sha(ORIG/'SHA256SUMS')=='b06949ffe9b0e7d9e259dc069bc76098973080b26c41294b6074a96fd992dbd6','source')
    cfg,model=e.plan(ORIG)
    known=e.receipts.read(ORIG/'三组/验证前冻结.json')
    require(cfg==known,'input version')
    origins={}
    for r in read(ORIG/'核验/任务.csv'):
        s=r['site']
        if s not in SITES or r['arm']!='prior':continue
        f=ORIG/'三组'/r['source']
        log=e.receipts.read(f.with_name('review.json'))
        require(sha(f)==r['trace'] and log['start']==int(r['start_ms']),'anchor')
        origins[s]=dict(anchor=log['origin'],at=log['start'],reference=r['trace'])
    cfg.update(entries=origins,actions=entry.CAP,
        modules={p.name:sha(p) for p in (Path(__file__),Path(entry.__file__),Path(scene.__file__),HERE/'plan.md')},
        jobs=[[s,k,a] for s in SITES for k in KINDS for a in entry.CAP if k in KINDS[:2] or a not in ('mid','creep')])
    require(len(cfg['jobs'])==128,'jobs')
    return cfg,model

def config(cfg,s,k):
    return dict(cfg['scenario'][s],**cfg['entries'][s]) | dict(kind=k,target=k in KINDS[:2])

def job(args):
    dest,model,cfg,s,k,arm=args
    c=config(cfg,s,k)
    root=dest/k/arm
    adjust=sim.gc.variant.adjust
    real=MJ.mj_step
    pose=[]
    class Fixed(sim.Sensors):
        def update(self,t,w,m,goal,trigger):
            return super().update(t,w,m,goal,t==c['at'])
    def step(model,data):
        real(model,data)
        if len(pose)<(3200+c['at']+5200)*2:
            pose.append(data.qpos[:7].copy())
    def rate(mode,q,goal,h,start,cmd):
        return entry.limit(arm,q,start,adjust(mode,q,goal,h,start,cmd))
    with ExitStack() as st:
        for obj,attr,value in [(sim,'Sensors',Fixed),(MJ,'mj_step',step),(sim.gc.variant,'adjust',rate),
              (fixture,'config',lambda _s:c),(fixture,'cross',scene.cross),
              (sim.sight,'observe',lambda p,x:entry.clear(arm,p,x))]:
            st.enter_context(patch.object(obj,attr,value))
        receipt=e.previous.job((root,model,cfg['model']['margin'],s,'mask'))
    if arm=='prior' and k=='sudden':require(receipt['trace']==c['reference'],'prior not identical')
    q=np.asarray(pose)[(3200+c['at'])*2-1:]
    require(q.shape==(10401,7),'integration interval')
    f=root/(s+'-body.npz')
    with f.open('xb') as fp:np.savez_compressed(fp,q=q)
    return dict(site=s,kind=k,arm=arm,pose=sha(f),record=receipt)

def run(dest,n,subset=None):
    cfg,model=design()
    dest.mkdir()
    write(dest/'设计.json',cfg)
    jobs=cfg['jobs'] if subset is None else subset
    for s,k,arm in jobs:
        require([s,k,arm] in cfg['jobs'],'unknown')
        folder=dest/k/arm/'mask/alert'
        if not folder.exists():e.previous.sim.tx.prepare(folder,cfg['maps'])
    with ProcessPoolExecutor(n) as pool:
        pending={pool.submit(job,(dest,model,cfg,*r)):r for r in jobs}
        failures=[]
        for future in as_completed(pending):
            s,k,a=pending[future]
            try:
                row=future.result()
                write(dest/k/a/(s+'-run.json'),row)
                print('DONE',s,k,a,flush=True)
            except Exception as err:
                print('FAIL',s,k,a,repr(err),repr(err.__cause__),flush=True)
                failures.append(pending[future])
    require(not failures,'failed '+str(failures))
    write(dest/'回执.json',[e.receipts.read(dest/k/a/(s+'-run.json')) for s,k,a in jobs])

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
