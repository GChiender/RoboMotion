"""Apply one fixed screened policy and one fixed 100 ms pose-clock rule on both cohorts."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from .terminal import batch,m,require,t,sim,ARM,gate,design,SOURCE
PLAN=batch.PLAN.with_name('external.md')

def setup(o):
    new,model,spec=design(o)
    old,_,_,_,info=t.inputs(o)
    maps={**old,**new}
    jobs=[[s,'fit1' if s in new else 'sr9'] for s in sorted(maps)]
    require(len(jobs)==len({v['hash'] for v in maps.values()})==156,'geometry')
    return maps,model,dict(jobs=jobs,margin=info['margin'],noise=info['noise'],source=spec,
                     plan=m.sha(PLAN),code=m.sha(Path(__file__)),version='screen')
def execute(job):
    o,root,model,margin,site,dyn=job
    actor=gate.Screen(model,margin)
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
        item=batch.execute((o,root,site,dyn,ARM))
    recording=root/(site+'.npz')
    with recording.open('xb') as f:
        np.savez_compressed(f,log=log,choices=np.array(choices).reshape(-1,18))
    return dict(site=site,model=dyn,policy_log=m.sha(recording),item=item)

def prepare(root,maps):
    folder=batch.experiment.paths(root/ARM,'normal','late')
    (folder/'DW/ramp').mkdir(parents=True)
    m.write(folder/'地图.json',maps)

def run(o,out,n):
    maps,model,plan=setup(o)
    out.mkdir()
    prepare(out,maps)
    m.write(out/'冻结.json',plan)
    with ProcessPoolExecutor(n) as pool:
        items=list(pool.map(execute,[(o,out,model,plan['margin'],*j) for j in plan['jobs']]))
    m.write(out/'完成.json',items)
    print(len(items))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
