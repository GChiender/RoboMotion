"""Paired interventions on estimated displacement while still carrying a recent turn."""
import sys,numpy as np
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from right_restore import Restore,Reserved,inputs
from measure import ROOT,tl,straight
from core_v03.controller import ROLL,DT,MID,TURNS,_smooth
from core_v03.odometry import rolling
from observe_lag import align

class Memory(Restore):
    memory_test='nominal'
    def reset(self):
        super().reset()
        self.right_ticks=0
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        z=command[2]
        if mode!='walk' or z>=-MID:self.right_ticks=0
        elif self.gap and self.previous_request < -MID:self.right_ticks=1
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.right_ticks:self.right_ticks+=1
        return u
    def _balance(self,u,omega,gravity,q,dq,f,wz,theta,blend):
        if self.right_ticks and self.motion_ticks:
            action=self.memory_test
            angle=DT*omega[2]
            if 'rotation'in action:
                c,s=np.cos(angle),np.sin(angle)
                a,b=self.drift
                self.drift[:]=c*a+s*b,-s*a+c*b
            if 'erase'in action and self.right_ticks==1:self.drift.fill(0.)
            if 'fade'in action:self.drift*=np.exp(-abs(angle))
            if 'forward'in action:self.drift[0]=0.
            if 'lateral'in action:self.drift[1]=0.
            if 'align'in action:
                dt=DT*f*(1.+self.slow_mix*(np.sqrt(abs(wz)/1.3)-1.))
                v=omega,gravity,q,dq
                self.drift+=dt*(rolling(*align(*v,'joint_time'))-rolling(*v))
        super()._balance(u,omega,gravity,q,dq,f,wz,theta,blend)

def run(job):
    option,ax,k=job
    c=Memory();c.memory_test=option;c.axes=(ax,) if ax!='none'else ()
    result=dict(label=option,axis=ax,shape=k[0],mu=k[1],r=k[2],n=k[3],pause=k[4],m=k[-1])
    try:
        d=straight(k,lambda:c)
        flags=any(d[v]for v in ['clips','pre','wheel','ref_change']) or not d['quiet500']
        result.update(status='limits' if flags else 'ok',**d)
    except (KeyError,AssertionError,ValueError) as e:result['status']=repr(e)
    result.update(trims=c.trims,tilt=c.tilt_peak,gate=c.max_weight)
    return result

if __name__=='__main__':
    cases=[q for q in inputs(sys.argv[3]) if q[4] in (3,5)]
    with ProcessPoolExecutor(int(sys.argv[2]))as pool:out=list(pool.map(run,product(sys.argv[4:],('none','roll','rate'),cases)))
    tl.table(ROOT/sys.argv[1],sorted(out,key=lambda r:-len(r)))
    for x,z in product(sys.argv[4:],('none','roll','rate')):
        sub=[r for r in out if (r['label'],r['axis'])==(x,z)]
        if all(r['status']=='ok'for r in sub):
            print(x,z,[(r['pause'],round(r['error'],2),round(r['peak_xy'],3),round(r['tilt'],3),r['trims'])for r in sub])
