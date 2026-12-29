"""Pitch-joint reach ablations for the same-rate right-turn experiment only."""
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import sys,numpy as np
from firm_landing import Firm,STATIC_SHARE,LIVE
from share_probe import jac, taper
from core_v03.controller import Q_STAND,TURNS,DT,_smooth
from measure import ROOT,tl
from wheel_support import assess
import wheel_support

def length(q):
    return .32*(np.cos(q[4:8])+np.cos(q[4:8]+q[8:12]))

def shorten(u,i,distance,style):
    if distance<=0:return
    q=u[:,0]
    t=q[i+4]
    l=q[i+8]
    j=.16*(np.sin(t)-np.sin(t+l)) if style=='aligned' else -.32*np.sin(t+l)
    dd=distance/max(j,.1)
    q[i+8]-=dd
    if style=='aligned':q[i+4]+=.5*dd

class Pair(Firm):
    config='equal:front:restart:aligned'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        condition,legs,start,style=self.config.split(':')
        returning=self.motion_ticks and command[2]<0 and self.entry_rate>=LIVE-1e-8
        braking=mode=='walk' and not command[2] and self.velocity[2]<=-LIVE+1e-8
        if not returning and not(braking and start=='approach'):return u
        gain=1.-_smooth(DT*self.motion_ticks*TURNS[-1][0]-1.)
        if gain<=0:return u
        reach=length(u[:,0])
        nominal=length(Q_STAND)
        for i in {'front':[1],'axle':[1,0],'all':[0,1,2,3]}[legs]:
            c=reach[i]; peer=reach[3-i]
            x=jac(i,u[:,0],[0.,0.,-1.])
            compliance=x*x/u[i+8,3]
            cap=nominal[i]+STATIC_SHARE*compliance
            if condition=='equal':ref=peer
            elif condition=='center':ref=(c+peer)*.5
            elif condition=='soft':ref=cap
            elif condition=='stand':ref=nominal[i]
            elif condition=='strict':ref=min(peer,cap)
            elif condition=='floor':ref=max(peer,nominal[i])
            else:raise KeyError(condition)
            shorten(u,i,gain*(c-ref),style)
        return u

def variant(k):return type('Reach',(Pair,),dict(config=k))
def run(dest,n):
    wheel_support.model=variant
    labels=[':'.join(k)for k in product(('equal','center','soft','stand','strict','floor'),('front','axle','all'),('restart','approach'),('aligned','knee'))]
    with ProcessPoolExecutor(n)as pool:
        d=list(pool.map(assess,[(v,('step',.9,-1.3,150,2,1,150))for v in labels]))
    tl.table(dest,sorted(d,key=lambda q:-len(q)))
    good=[r for r in d if r['status']=='ok' and r['early_RL_n']<837.833 and r['early_RL_20n']<307.83 and r['early_RL_ns']<91.7 and r['cycle_rl_n']<1589 and r['cycle_rl_20n']<585 and r['cycle_all_n']<1589 and r['peak_xy']<.146 and abs(r['error'])<1.926]
    for r in sorted(good,key=lambda r:r['early_all_20n'])[:10]:
        print(r['config'],*[round(r[k],3)for k in ['cycle_rl_n','cycle_rl_20n','error','peak_xy','early_RL_n','early_RL_20n','early_FR_20n','early_FL_20n','early_RR_20n']])
    print(len(good),'passed',sum(r['early_all_20n']<342.81 for r in good),'early all',flush=True)
if __name__=='__main__':
    run(ROOT/sys.argv[1],int(sys.argv[2]))
