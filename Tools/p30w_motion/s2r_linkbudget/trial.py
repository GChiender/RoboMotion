"""Offline timing envelope for the original 32 simulated rooms, never a device interface."""
import sys
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
from s2r_unified import run,resume,expand
from s2r_pairpath.window import original
from . import budget
from .budget import MS,WARM,capacity,delivered,expiry

PREV=run.HOME.parents[1]/'task_p30w_s2r_support'
HERE=PREV.parent/'task_p30w_s2r_linkbudget/main'
PIN='f66334c9e4e2bc8406cfa93620188ce1fa7e18a532307b762eb718f65e75b795'
PLAN='601c095f63707748a6c5a1d408c48973248956029686073435574c5e36a30a29'
JOBS=[(site,'pauseC') for site in run.SITES]
def schedule(profile):
    run.require(profile=='rx20','unexpected base')
    clock={}
    prior,margin,last=WARM,0,-10**12
    for seq,f,r,_,__,v in original()[0].tolist():
        dq=r+45*MS
        _,start,ready=budget.stages(dq,20*MS,50*MS,last)
        run.require(ready==r+115*MS and start>=dq and delivered(ready)<=expiry(prior-margin)
                    and capacity(prior,ready,margin)>=0,'timing')
        tick=delivered(r)//MS
        run.require(tick not in clock and tick*MS-40*MS<=f<r<=tick*MS<ready,'exposure')
        clock[tick]=(seq,f,r,dq,ready,v)
        prior,margin,last=f,v,ready
    return clock
@contextmanager
def context(site,tag):
    run.require((site,tag) in JOBS and run.sha(PREV/'SHA256SUMS')==PIN and run.sha(HERE/'plan.md')==PLAN,'unregistered')
    header=run.registration
    def pins():
        return dict(**header(),budget=dict(parent=PIN,design=PLAN,run=run.sha(Path(__file__)),
            clock=run.sha(Path(budget.__file__)),times_ms=[45,20,50],hypothesis=True))
    with patch.object(run,'registration',pins),patch.object(run.window,'timeline',schedule),expand.scope(site,tag):
        yield
if __name__=='__main__':
    root,s,k=sys.argv[1:]
    with context(s,k):resume.execute(Path(root),s,k)
