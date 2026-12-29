"""Independent components for deciding when to release under delayed proprioception."""
import sys
import numpy as np
from measure import ROOT,angle,sim
from constraint import Cap, Envelope, flagged,subset,compare,DT,SLEW,LOW,MID
from reverse import brake_arc,DELAY

class Stop(Envelope):
    stop='brake'
    def next(self,omega,gravity,*,cancel=False):
        x=super().next(omega,gravity,cancel=cancel)
        if not x:return 0.
        v=max(0.,self.last*self.sign)
        r=self.sign*(self.target-self.angle)
        if self.stop=='brake':d=brake_arc(v)
        if self.stop=='half':d=brake_arc(v)*.5
        if self.stop=='lag':d=DELAY*v+brake_arc(v)
        if self.stop=='tick':d=v*DT
        if self.stop=='coast':d=.5*v*DT+brake_arc(v)
        if self.stop=='zoh':d=1.5*DT*v
        if r<=d:
            self.ticks-=1
            self.status='released'
            return 0.
        return x

def one(args):
    name,k=args
    Stop.rule,Stop.stop=name.split('-')
    Cap.form='interval'
    try:return dict(law=name,**angle(k,Cap,Stop))
    except (ValueError,AssertionError,KeyError) as e:
        print(name,k,repr(e));return None

if __name__=='__main__':
    names=['damped-'+x for x in ('brake','half','lag','tick','coast','zoh')]+['mean-brake','mean-tick']
    keys=[k for k in flagged()if k[-1]==28]+flagged()[::4]+subset()+[('both',mu,r,136,28) for mu in (.5,.6,.7,.8,.9) for r in (-1.3,1.3)]
    compare(ROOT/sys.argv[1],names,keys,one,12)
