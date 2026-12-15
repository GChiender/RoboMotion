"""Exploratory local composition of a frozen terminal policy and a synchronized stop."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
import numpy as np
from s2r_horizon import gate,review
from s2r_mission import audit as policy,controller as c
from s2r_mission.branch import sim,read,csv_out
from . import audit,batch
from .batch import t,m,require

PLAN=batch.PLAN.with_name('policy.md')
SOURCE=Path('视觉/巡检新图01')
ARM='sync100'
def run_one(job):
    o,output,model,margin,site,version=job
    dest=output/version
    actor=c.Terminal(model) if version=='prior' else gate.Screen(model,margin)
    log=[];choices=[]
    original=m.yaw.BASE
    def apply(q,xy,h,permit):
        base=original(q,xy,h,permit)
        command=actor.tick(*q[:2],sim.gc.heading(q),xy,h,base,permit)
        if actor.decision:
            state,valid,gain=actor.decision
            choices.append([len(log),int(valid),actor.action,*state,*gain])
        log.append([int(permit),actor.action,*base,*command])
        return command
    with patch.object(m.yaw,'BASE',apply):
        item=batch.execute((o,dest,site,'sr9',ARM))
    recording=dest/(site+'.npz')
    with recording.open('xb') as f:
        np.savez_compressed(f,log=log,choices=np.array(choices).reshape(-1,18))
    return dict(version=version,site=site,policy_log=m.sha(recording),item=item)

def design(o):
    _,model,_,_,info=t.inputs(o)
    maps,plan=batch.dataset(o,'新图')
    src=o/SOURCE/'新图'
    require(m.load(src/'地图.json')==maps and m.load(src/'冻结.json')==plan,'unpaired')
    grid=[[s,v] for s in sorted(maps) for v in ('prior','screen')]
    return maps,model,dict(jobs=grid,common=ARM,plan=m.sha(PLAN),source=m.sha(o/SOURCE/'SHA256SUMS'),
       noise=plan['noise'],model=info['original'],margin=info['margin'],code=m.sha(Path(__file__)),
       calibration=info['code'],offline=True)
def run(o,out,n):
    maps,model,plan=design(o)
    out.mkdir()
    for v in ['prior','screen']:
        root=batch.experiment.paths(out/v/ARM,'normal','late')
        (root/'DW/ramp').mkdir(parents=True)
        m.write(root/'地图.json',maps)
    m.write(out/'冻结.json',plan)
    with ProcessPoolExecutor(n) as pool:
        items=list(pool.map(run_one,[(o,out,model,plan['margin'],s,v) for s,v in plan['jobs']]))
    m.write(out/'完成.json',items)
    print(len(items))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
