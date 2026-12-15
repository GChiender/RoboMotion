"""Supplementary offline check only after release, with no authority to resume."""
from . import run
from pathlib import Path
from unittest.mock import patch
import sys

class Run:
    def __init__(self):
        self.serial=None
        self.streak=[0,0]
        self.last=None
    def update(self,active,serial,signatures):
        if not active:
            self.__init__()
            return 0
        if serial==self.serial:return 0
        for j in (0,1):
            same=self.serial is not None and self.serial+1==serial and self.last[j]==signatures[j]
            self.streak[j]=self.streak[j]+1 if same else 1
        self.serial=serial;self.last=signatures
        return sum(1<<j for j in (0,1) if self.streak[j]>=6)

def tasks():
    return [('late',s) for s in run.SITES]+[('retry',s) for s in ('V707','V717')]+[('normal',s) for s in run.SIX]

def pins(mode):return dict(dwell=mode,extension=run.sha(Path(__file__)),registration=run.sha(run.HERE/'dwell.md'))

def execute(dest,mode,s):
    from s2r_watch.stage import Gate
    run.require((mode,s) in tasks(),'unregistered')
    initial=run.injection
    header=run.pins
    sample=Gate.sample
    released=False
    tracker=Run()
    def inject(tag,j,t):
        if mode=='late':return j==1 and 11000<=t<13000
        return initial(tag,j,t)
    def release(self,t,**kwargs):
        nonlocal released
        r=sample(self,t,**kwargs)
        if self.release is not None and r:released=True
        return r
    class Additional(run.Monitor):
        def add(self,n,t,x,y,a,h):
            raw,move,trigger,_=super().add(n,t,x,y,a,h)
            trigger|=tracker.update(released,n,h)
            self.lock=self.lock or bool(trigger)
            self.last=raw,move,trigger,self.lock
            return self.last
    with patch.object(run,'Monitor',Additional),patch.object(Gate,'sample',release),\
         patch.object(run,'injection',inject),patch.object(run,'pins',lambda:dict(**header(),**pins(mode))):
        run.execute(dest/mode,s,'clean' if mode=='normal' else 'rear')

if __name__=='__main__':execute(Path(sys.argv[1]).resolve(),*sys.argv[2:])
