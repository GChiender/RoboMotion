"""Frozen offline experiment on the existing SR9/DW mission chain. No device driver."""
import sys
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from unittest.mock import patch
import numpy as np
from s2r_impact import run,sector
from s2r_impact.run import MJ,e,sim,entry,fixture,sha,require,write
from . import world,observe
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_blind/main'
OLD=run.ORIG.parent/'突现制动01'

def design():
    cfg,model=run.design()
    require(sha(OLD/'SHA256SUMS')=='b1ef7ea7644b82f7f1f1bb8b33ecb8f4df6c446d448d0ca60ed9c1e4205c73f8','previous')
    cfg['reference']={r['site']:r['trace'] for r in run.read(OLD/'核验/任务.csv')
                       if r['kind']=='near' and r['arm']=='sector'}
    cfg['files']={p.name:sha(p) for p in (HERE/'plan.md',Path(world.__file__),Path(observe.__file__),
                                         Path(sector.__file__),Path(__file__))}
    cfg['jobs']=[[s,k,a] for k in world.CASES for s in run.SITES for a in world.ARMS]
    cfg['conditions']={k:{s:world.fixture(run.config(cfg,s,'sudden'),s,k) for s in run.SITES} for k in world.CASES}
    cfg['horizon']=world.MS
    return cfg,model

def job(args):
    dest,model,cfg,s,k,a=args
    c=cfg['conditions'][k][s]
    root=dest/k/a
    raw_adjust=sim.gc.variant.adjust
    step_mj=MJ.mj_step
    poses=[]
    clock=None
    class Rig(sim.Sensors):
        def update(self,t,w,m,goal,trigger):
            nonlocal clock
            clock=t
            return super().update(t,w,m,goal,t==c['at'])
    def step(model,data):
        step_mj(model,data)
        if (3200*2-1)<=step.index<((3200+world.MS)*2):
            poses.append(data.qpos[:7].copy())
        step.index+=1
    step.index=0
    def adjust(mode,q,goal,h,start,cmd):
        return entry.limit('slow',q,start,raw_adjust(mode,q,goal,h,start,cmd))
    def range_read(pose,point):
        if world.hidden(c,clock,pose,point):return True
        return sector.visible(pose,point)
    with ExitStack() as st:
        for module,key,value in [(sim,'Sensors',Rig),(sim.gc.variant,'adjust',adjust),(MJ,'mj_step',step),
                (fixture,'config',lambda _:c),(fixture,'packets',lambda r,v,data:world.packets(r,a,data)),
                (fixture,'cross',world.cross),(sim.sight,'observe',range_read)]:
            st.enter_context(patch.object(module,key,value))
        receipt=e.previous.job((root,model,cfg['model']['margin'],s,'mask'))
    if k=='reference':require(receipt['trace']==cfg['reference'][s],'reference changed')
    f=root/(s+'-body.npz')
    with f.open('xb') as fp:np.savez_compressed(fp,q=poses)
    rec=dict(site=s,kind=k,arm=a,pose=sha(f),record=receipt)
    write(root/(s+'-run.json'),rec)
    return rec

def launch(dest,n,subset=None):
    cfg,model=design()
    todo=cfg['jobs'] if subset is None else subset
    require(0<n<=20 and todo and all(r in cfg['jobs'] for r in todo)
            and len({tuple(j) for j in todo})==len(todo),'jobs')
    dest.mkdir()
    write(dest/'设计.json',dict(cfg,jobs=todo))
    for s,k,a in todo:
        d=dest/k/a/'mask/alert'
        if not d.exists():e.previous.sim.tx.prepare(d,cfg['maps'])
    bad=[]
    with ProcessPoolExecutor(n) as pool:
        jobs={pool.submit(job,(dest,model,cfg,*r)):r for r in todo}
        for f in as_completed(jobs):
            try:
                f.result()
                print('DONE',*jobs[f],flush=True)
            except Exception as exc:
                print('FAILED',jobs[f],repr(exc),repr(exc.__cause__),flush=True)
                bad.append(jobs[f])
    require(not bad,'partial '+str(bad))
    write(dest/'回执.json',[e.receipts.read(dest/k/a/(s+'-run.json')) for s,k,a in todo])

if __name__=='__main__':
    launch(Path(sys.argv[1]),int(sys.argv[2]),[sys.argv[3:]] if len(sys.argv)>3 else None)
