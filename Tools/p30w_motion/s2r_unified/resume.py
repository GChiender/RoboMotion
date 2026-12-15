"""Deferred execution after a crossing. This cannot authorize a graph request."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import sys
import numpy as np
from . import run,long

from .wait import Pause
EIGHT=('V706','V708','V715','V724','V702','V707','V717','V730')
JOBS=[(s,'pauseR') for s in run.SITES]+[(s,'pauseC') for s in EIGHT]
def design(s,k):
    return original(s,{'pauseR':'releaseR','pauseC':'clean'}[k])
original=run.design

@contextmanager
def settings():
    with long.scope():
        header=run.registration
        def pins():
            return dict(**header(),wait=run.sha(Path(__file__)),pause=run.sha(Path(__file__).with_name('wait.py')),worker=run.sha(run.HOME/'record.md'),wait_plan=run.sha(run.HOME/'wait.md'))
        with patch.multiple(run,design=design,registration=pins,JOBS=JOBS):
            yield

def execute(root,s,k):
    latest=None
    history=[]
    pause=Pause()
    original_sample=run.Safety.sample
    class Reports(long.Candidate):
        def put(self,*args):
            nonlocal latest
            super().put(*args)
            latest=self
    def sample(self,t,visual,clear,beat):
        ok=original_sample(self,t,visual,clear,beat)
        consider=ok and self.blocked and t%200==0
        if self.fault or not (consider or pause.pending):return ok
        n=visual['serial']
        run.require(latest and n==latest.last[0] and self.block_at is not None,'unbound observation')
        raw=latest.raw
        decision=pause.tick(t,self.block_at,n,latest.last[-1],raw)
        history.append([t,self.block_at,n,int(self.blocked),int(ok),raw,decision])
        if decision<0:self.trip('hold_timeout')
        return ok and decision==1
    call=run.base.scene.worker
    def collected(args,**kwargs):
        item=call(args,**kwargs)
        run.require(history,'missing release evidence')
        file=args[0]/'pause.npz'
        with file.open('xb') as fd:np.savez_compressed(fd,history=np.array(history,dtype=int).reshape(-1,7))
        return item
    with settings(),patch.object(run,'Evidence',Reports),patch.object(run.Safety,'sample',sample),patch.object(run.base.scene,'worker',collected):
        run.execute(root,s,k)

if __name__=='__main__':execute(Path(sys.argv[1]).resolve(),*sys.argv[2:])
