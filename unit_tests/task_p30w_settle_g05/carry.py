"""Compare actual full-clock retention and the original warm reset on a fast return."""
import sys
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from measure import ROOT,tl,straight,angle
from settle import Transfer,RESERVE
from core_v03.controller import MID,LOW,DT,YAW_CAP,SIDE,TRACK,ROLL,_smooth,TURNS
from reverse import yaw_rate,brake_arc,DELAY,SLEW

class Live(Transfer):
    law='resume'
    def reset(self):
        super().reset()
        self.carried=0
        self.credit=0.
        self.yaw_last=0.
        self.lastcmd=0.
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        z=command[2]
        pure=mode=='walk' and not any(command[:2]) and not any(self.velocity[:2])
        if not pure or z>=-MID:
            self.carried=0
        if self.gap and pure and z<-MID and self.previous_request<-MID and self.velocity[2]<-MID and self.anchor and not self.quiet_frames:
            self.carried=1
            self.gap=0
            self.credit=0.
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.carried:
            rate=yaw_rate(omega,gravity)
            if self.carried>1:
                self.credit+=DT*(self.lastcmd-.5*(self.yaw_last+rate))-DELAY*(rate-self.yaw_last)
            self.yaw_last=rate
            self.lastcmd=z
            self.carried+=1
            drift=self.credit
            v=self.velocity[2]
            if self.law!='resume':
                if self.law.startswith('coast'):drift-=brake_arc(v)
                if self.law.startswith('old'):drift=0.
                if self.law.startswith('coast2'):drift-=2*z*DT
                gain=1.8 if self.law.endswith('pi') else 4*TURNS[-1][0]/.55
                if self.law.endswith('gait'):gain=TURNS[-1][0]/.55
                g=_smooth((self.carried-1)*DT*TURNS[-1][0])*_smooth((abs(v)-MID)/(YAW_CAP-MID))
                corr=-SIDE*TRACK*ROLL*g*gain*drift
                w=u[12:,1]
                room=np.min(15.-RESERVE-np.sign(corr)*w)
                w+=np.sign(corr)*np.minimum(abs(corr),max(0.,room))
        return u

def run(args):
    label,k=args
    Live.law=label
    try:return dict(name=label,status='ok',**straight(k,Live))
    except (ValueError,AssertionError,KeyError) as e:
        sh,mu,r,n,g,s,m=k
        return dict(name=label,status=repr(e),shape=sh,mu=mu,r=r,n=n,pause=g,m=m)

def study(path,names,keys,fn=run):
    with ProcessPoolExecutor(12)as pool:
        rr=list(pool.map(fn,product(names,keys)))
    tl.table(path,sorted(rr,key=lambda r:r['status']!='ok'))
    for name in names:
        a=[r for r in rr if r['name']==name and r['status']=='ok']
        if not a:continue
        print(name,len(a),'clean',sum(bool(d['quiet500'] and not (d['clips']+d['pre']+d['wheel']))for d in a),'40ms',*[round(a[0][k],2)for k in ('error','rl_n','rl_20n')],'worst',*[round(max(abs(d[k]) for d in a),3)for k in ('error','peak_xy','wz','rl_n','rl_20n','all_n','clips','pre','wheel')],flush=True)
if __name__=='__main__':
    names=['resume','coastpi','coastgait','coastfast','coast2fast','creditpi']
    keys=[('step',.9,-1.3,n,g,1,150)for g in (2,3,4,5) for n in range(150,174)]
    study(ROOT/sys.argv[1],names,keys)
