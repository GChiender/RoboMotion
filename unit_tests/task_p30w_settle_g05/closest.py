"""Quantize release time by comparing heading at the current vs next control tick."""
import sys
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from measure import angle,Profile,AimPlan,tl,ROOT
from core_v03.controller import LOW, DT, MID
from reverse import brake_arc,DELAY

class Forward(AimPlan):
    horizon_s=DT/2
    def next(self,omega,gravity,*, cancel=False):
        x=super().next(omega,gravity,cancel=cancel)
        if x:
            v=max(0.,self.last*self.sign)
            left=self.sign*(self.target-self.angle)
            if left<=self.residual+self.horizon_s*v:
                self.ticks-=1
                self.status='released'
                return 0.
        return x
class Complete(Forward):
    horizon_s=DT

class Delayed(Forward):
    horizon_s=DT/2+DELAY

def one(args):
    cls,k=args
    return dict(name=cls.__name__,**angle(k,Profile,cls))

if __name__=='__main__':
    keys=list(product(['both','angle'],[.5,.7,.9],[-1.3,1.3],[152,167],[14,19,26,50]))
    keys.extend([('angle',.9,1.3,150,m) for m in (75,100,175,200)])
    labels=[AimPlan,Forward,Delayed,Complete]
    with ProcessPoolExecutor(16) as p:
        rs=list(p.map(one,product(labels,keys)))
    tl.table(ROOT/sys.argv[1],rs)
    for c in labels:
        a=[r for r in rs if r['name']==c.__name__]
        print(c.__name__,len(a),'bad',sum(abs(r['error'])>2 or not r['quiet500'] or r['pre'] or r['clips'] or r['wheel'] for r in a),'max',*[round(max(abs(r[k]) for r in a),4)for k in ('error','tail_deg','cycle_psi_dot')], 'avg',np.mean([abs(d['error'])for d in a]))
