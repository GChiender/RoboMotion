"""Fixed post-stop candidate. Intervene only where reconstructed actuation can change."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from s2r_frontier import age
from s2r_mission.branch import m,require
from . import drift,drift_score
PARAMS=(32,0,3.5,2)
def dependencies(variant):
    require(variant=='hold','not registered')
    return [Path(f) for f in (__file__,drift.__file__,drift_score.__file__)]
def install(stack,variant,new):
    dependencies(variant)
    def compose(lag,align):
        require(lag==100 and align,'changed clock')
        return drift.controller(*PARAMS)
    stack.enter_context(patch.object(age,'delayed',compose))

def first(r,variant,new):
    dependencies(variant)
    f=r['trace']
    require(m.sha(f)==r['record']['trace'],'original changed')
    with np.load(f.parent.parent/'monitor.npz') as a:
        cap=a['anchors'][80:,1].astype(bool)
    with np.load(f) as z:ob=z['observations']
    require(len(ob)==len(cap),'hold clock')
    tasks=m.load(f.with_name('review.json'))['tasks']
    for i,j in np.flatnonzero(np.diff(np.r_[0,cap,0])).reshape(-1,2):
        h=tasks[int(ob[i,1])][2]
        fire=np.flatnonzero(drift_score.trigger(ob[i:j,4],h,*PARAMS[2:]))
        if len(fire):return int(i+fire[0])
    return None
