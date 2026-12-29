"""Compare vertical reach with horizontal wheel position unchanged. Development diagnostics only."""
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import sys,numpy as np
from pair_support import length
from firm_landing import Firm,LIVE
from core_v03.controller import Q_STAND,DT,TURNS,_smooth
from measure import ROOT,tl
from wheel_support import assess
import wheel_support

def adjust(q,h):
    x=.32*(np.sin(q[4:8])+np.sin(q[4:8]+q[8:12]))
    if h.shape!=(4,) or not np.isfinite(h).all() or (h<=0).any():raise ValueError('reach')
    ratio=np.hypot(x,h)/.64
    if not np.all(ratio<1):raise ValueError('length')
    k=-2*np.arccos(ratio)
    out=q.copy()
    out[4:8]=np.arctan2(x,h)-k*.5
    out[8:12]=k
    return out

class Approach(Firm):
    config='neutral:servo:approach'
    def reset(self):
        super().reset()
        self.reach_history=None
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        method,depth,start=self.config.split(':')
        returning=self.motion_ticks and command[2]<0 and self.entry_rate>=LIVE-1e-8
        braking=mode=='walk' and not command[2] and self.velocity[2]<=-LIVE+1e-8
        r=length(u[:,0])
        if not returning and not(braking and start=='approach'):
            self.reach_history=r
            return u
        time=DT*self.motion_ticks*TURNS[-1][0]
        gain=1.-_smooth(time-1.)
        if not gain:return u
        tau=u[8,4]/u[8,3]
        gain*={'full':1.,'servo':tau/(tau+DT),'half':.5,'pair':.25,'tick':DT/(tau+DT)}[depth]
        h=length(Q_STAND)
        if method=='neutral':z=h
        elif method=='mean':z=r.mean()
        elif method=='diagonal':z=(r+r[::-1])*.5
        elif method=='bridge':z=np.maximum(r,h)
        elif method=='extend':z=np.maximum(r,r.mean())
        elif method=='average':z=self.reach_history
        elif method=='shorten':z=np.minimum(r,h)
        else:raise KeyError(method)
        self.reach_history=r+gain*(z-r)
        u[:,0]=adjust(u[:,0],self.reach_history)
        return u

def variant(k):return type('StepHeight',(Approach,),dict(config=k))
def original(r):
    return (r['status']=='ok' and r['early_RL_n']<837.833 and r['early_RL_20n']<307.83
           and r['early_RL_ns']<91.7 and r['cycle_rl_n']<1589 and r['cycle_rl_20n']<585
           and r['cycle_all_n']<1589 and r['peak_xy']<.146 and abs(r['error'])<1.926)
def run(dest,n):
    wheel_support.model=variant
    labels=[':'.join(k)for k in product(('neutral','mean','diagonal','bridge','extend','average','shorten'),('full','servo','half','pair','tick'),('restart','approach'))]
    with ProcessPoolExecutor(n)as pool:
        d=list(pool.map(assess,[(v,('step',.9,-1.3,150,2,1,150))for v in labels]))
    tl.table(dest,sorted(d,key=lambda q:-len(q)))
    good=[r for r in d if original(r)]
    for r in sorted(good,key=lambda r:r['early_all_20n'])[:10]:
        print(r['config'],*[round(r[k],3)for k in ['cycle_rl_n','cycle_rl_20n','error','peak_xy','early_RL_n','early_RL_20n','early_FR_20n','early_FL_20n','early_RR_20n']])
    print(len(good),'passed',sum(r['early_all_20n']<342.81 for r in good),'early all',flush=True)
if __name__=='__main__':
    run(ROOT/sys.argv[1],int(sys.argv[2]))
