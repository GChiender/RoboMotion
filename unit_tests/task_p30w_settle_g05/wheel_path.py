"""Near-continuous direct inputs. No torque or contact measurements enter the controller."""
import sys
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from settle import Transfer
from core_v03.controller import DT,FORE,SIDE,MID,LOW,YAW_CAP, _smooth
from core_v01.controller import REF
from measure import tl,straight,ROOT

def leg(q,dq,gyro,i):
    s=np.s_[i:i+9:4]
    a,t,k=q[s]
    a-=REF[i]
    ca,sa=np.cos(a),np.sin(a)
    h=.32*(np.cos(t)+np.cos(t+k))
    x=.3015*FORE[i]-.32*(np.sin(t)+np.sin(t+k))
    y=SIDE[i]*.21279*ca+h*sa
    J=np.array([y,.32*(np.sin(t)+np.sin(t+k))*ca,.32*np.sin(t+k)*ca])
    vz=J@dq[s]+gyro[0]*(y+.067*SIDE[i])-gyro[1]*x
    return J,vz

def change(u,q,dq,omega,i,g,kind):
    j=np.s_[i:i+9:4]
    J,v=leg(q,dq,omega,i)
    k,d=u[j,3:5].T
    a=J/k
    tau=d/k
    dt=DT*tau/(DT+tau)
    if kind=='hip':
        u[i,0]-=g*dt[0]*min(0.,dq[i]*SIDE[i])*SIDE[i]
        return
    if kind=='abd':
        u[i,0]-=g*dt[0]*max(0.,dq[i]*SIDE[i])*SIDE[i]
        return
    if kind=='rise':v=max(0.,v)
    if kind=='drop':v=min(0.,v)
    if kind=='wobble':v-=J@dq[j]
    if kind=='limb':v=J@dq[j]
    if kind=='elastic':dt=tau
    u[j,0]-=g*dt*v*a/max(1e-8,J@a)

class Path(Transfer):
    variant='before'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if self.active and not self.rested and not self.ramped and self.age>1 and self.variant!='before':
            kind,when=self.variant.split('-')
            t=self.phase
            g=_smooth((t-.275)/.225)*(1-_smooth((t-.725)/.225))
            if when=='up':g=_smooth((t-.05)/.225)*(1-_smooth((t-.275)/.225))
            if when=='touch':g=_smooth((t-.5)/.225)*(1-_smooth((t-.725)/.225))
            if when=='wide':g=_smooth((t-.05)/.225)*(1-_smooth((t-.725)/.225))
            g*=_smooth((abs(self.velocity[2])-MID)/(YAW_CAP-MID))
            for i in ([2,1] if when=='pair' else [2]):
                change(u,q,dq,omega,i,g,kind)
        return u

def one(args):
    label,key=args
    Path.variant=label
    try:return dict(name=label,**straight(key,Path))
    except Exception as e:
        print('error',args,repr(e))
        return None

def study(out,names,keys,fn=one):
    with ProcessPoolExecutor(16)as pool:
        rows=list(pool.map(fn,product(names,keys)))
    tl.table(out,[r for r in rows if r])
    for n in names:
        rr=[r for r in rows if r and r['name']==n]
        if rr: print(n,len(rr),'40ms',*[round(rr[0][k],2)for k in ('rl_n','rl_20n','error','flight')],'max',*[round(max(abs(r[k])for r in rr),2)for k in ('rl_n','rl_20n','all_n','error','peak_xy','wz','clips','pre','wheel')])

if __name__=='__main__':
    names=['before']+[x+'-'+y for x in ['both','drop','rise','wobble','limb','elastic','hip','abd']for y in ['late','up','touch','pair']]
    keys=[('step',mu,-1.3,150,g,1,150)for mu in (.9,.7,.5)for g in (2,3,4)]
    study(ROOT/sys.argv[1],names,keys)
