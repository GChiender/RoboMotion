"""Test a second veto, only at the point of first release in the offline simulation."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import run
from s2r_watch.stage import Gate
from .run import HERE,SIX,sha,require
ARMS={'ongoing':'both','before':'both','clear':'still','normal':'clean'}
def release(allowed,first,enabled,repeat):
    veto=allowed and first and enabled and repeat==3
    return bool(allowed and not veto),bool(veto)
def pins(mode):
    return dict(arm=mode,rules=sha(HERE/'start.md'),start_code=sha(Path(__file__)))
def execute(root,s,mode):
    require(s in SIX and mode in ARMS,'unregistered startup')
    initial=run.injection
    sample=Gate.sample
    old=run.pins
    last={}
    def inject(tag,j,t):
        if mode in ('before','ongoing'):return 500<=t<4500
        return initial(tag,j,t)
    class Test(run.Monitor):
        def add(self,n,*args):
            a=super().add(n,*args)
            last[n]=a[0]
            return a
    def assess(self,t,**kwargs):
        prior=self.release
        allowed=sample(self,t,**kwargs)
        first=prior is None and self.release==t
        n=kwargs['serial']
        if first and n not in last:raise ValueError('unbound gate')
        vote,veto=release(allowed,first,mode!='before',last.get(n))
        if veto:
            self.release=prior
            self.phase='review'
        return vote
    with patch.object(Gate,'sample',assess),patch.object(run,'Monitor',Test),\
         patch.object(run,'pins',lambda:dict(**old(),**pins(mode))),patch.object(run,'injection',inject):
        run.execute(root/mode,s,ARMS[mode])
if __name__=='__main__':execute(Path(sys.argv[1]).resolve(),*sys.argv[2:])
