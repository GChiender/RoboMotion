"""One simulated pair arrives on a decision tick or one ns later."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import sys
from .budget import expiry
def moved(clock,seq,delay):
    if type(delay)!=int or delay not in (0,1):raise ValueError('offset')
    keys=[i for i,r in enumerate(clock.values()) if r[0]==seq]
    if len(keys)!=1 or not 0<keys[0]<len(clock)-1:raise ValueError('not an interior event')
    j=keys[0]
    prev,row,after=list(clock.values())[j-1:j+2]
    t=expiry(prev[1]-prev[-1])+delay
    if prev[0]+1!=seq or after[0]!=seq+1 or not row[4]<t<after[4]:raise ValueError('noncausal')
    result=clock.copy()
    result[list(clock)[j]]=(*row[:4],t,row[5])
    return result

@contextmanager
def setup(site,k,delay):
    from . import trial
    from s2r_unified import run
    origin=run.registration
    def read(p):return moved(trial.schedule(p),357,delay)
    def register():
        return dict(**origin(),boundary_check=dict(script=run.sha(Path(__file__)),plan=run.sha(trial.HERE/'boundary.md'),
                                         seq=357,delay_ns=delay))
    with patch.object(run,'registration',register),trial.context(site,k),patch.object(run.window,'timeline',read):
        yield

if __name__=='__main__':
    from s2r_unified import resume
    root,s,k=sys.argv[1:]
    delay={'整拍':0,'迟到':1}[Path(root).parent.name]
    with setup(s,k,delay):resume.execute(Path(root),s,k)
