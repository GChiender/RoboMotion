"""Record a rejected handoff even if the trial ends before a resume check."""
import json,sys
import numpy as np
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
from s2r_unified import run,resume,long
from s2r_unified.wait import Pause
from .trial import context

def rejected(meta):
    return (meta['fault'] in ('camera_stuck','bay_observation') and not meta['restarts']
            and not meta['checks'] and meta['hit'] is None and meta['issue'] is None)

@contextmanager
def register(s,k):
    origin=run.registration
    def pin():
        return dict(**origin(),capture_rate=run.sha(Path(__file__)))
    with patch.object(run,'registration',pin),context(s,k):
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
        if not history:
            doc=json.loads(next(args[0].rglob('review.json')).read_text())
            run.require(rejected(doc),'unaccounted missing release')
        file=args[0]/'pause.npz'
        with file.open('xb') as fd:np.savez_compressed(fd,history=np.array(history,dtype=int).reshape(-1,7))
        return item
    with resume.settings(),patch.object(run,'Evidence',Reports),patch.object(run.Safety,'sample',sample),patch.object(run.base.scene,'worker',collected):
        run.execute(root,s,k)

if __name__=='__main__':
    root,s,k=sys.argv[1:]
    with register(s,k):execute(Path(root),s,k)
