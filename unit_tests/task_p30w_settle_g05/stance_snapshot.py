"""Replay one overlap, match MIT and normal-force data, then compute causal wheel approach features."""
from pathlib import Path
import sys
import numpy as np
from measure import sim,tl,ROOT
from review import check,BASE,load_trace
from support_memory import Centered
from core_v01.controller import WHEEL_RADIUS,REF,SIDE,FORE
from share_probe import jac
from settle import vertical_rate
from observe_lag import align
from core_v03.controller import DT

def radius(q,down):
    a,t,k=q[:12].reshape(3,4)
    c,s=np.cos(a-REF),np.sin(a-REF)
    x=FORE*.3015-.32*(np.sin(t)+np.sin(t+k))
    y=SIDE*.21279
    z=-.32*(np.cos(t)+np.cos(t+k))
    gy=c*down[1]+s*down[2]
    r=x*down[0]+(y*c-z*s+SIDE*.067)*down[1]+(y*s+z*c)*down[2]
    return r+WHEEL_RADIUS*np.sqrt(np.maximum(0.,1.-gy**2))+.0225*abs(gy)

def extrapolate(o,g,q,dq,u):
    o,g,q,dq=align(o,g,q,dq,'current')
    now=radius(q,g)
    q1=q+DT*dq
    g1=g+DT*np.cross(g,o);g1/=np.linalg.norm(g1)
    motion=radius(q1,g1)
    target=radius(u[:,0],g1)
    passive=u[:12,4]+DT*u[:12,3]
    q2=q.copy()
    q2[:12]+=(DT/passive)*(u[:12,3]*(u[:12,0]-q[:12])+u[:12,2]+u[:12,4]*u[:12,1])
    reach=radius(q2,g1)
    tau=u[:12,2]+u[:12,3]*(u[:12,0]-q[:12])+u[:12,4]*(u[:12,1]-dq[:12])
    J=np.array([jac(i,q,g)for i in range(4)])
    load=(tau[8:12]-.5*tau[4:8])/np.maximum(J,.1)
    return now,motion,target,reach,load

def snapshot():
    src=load_trace(BASE/'centered/step_0.9_-1.3_150_2.npz')
    steps=[]
    class Seen(Centered):
        def step(self,o,g,q,dq,command,mode='walk'):
            u=super().step(o,g,q,dq,command,mode)
            steps.append((self.phase,o.copy(),g.copy(),q.copy(),dq.copy(),u.copy()))
            return u
    w=sim.warm(.9,[],Seen)
    steps.clear()
    r=sim.Recorder(w,len(src['request']))
    for i,z in enumerate(src['request']):r.tick(z,i>=302)
    d=r.finish()
    for n,v in d.items():
        np.testing.assert_array_equal(v,src[n])
    j=int(src['start'])
    data=[]
    for t in range(j-2,j+32):
        phase,o,g,q,dq,u=steps[t]
        now,b,c,p,load=extrapolate(o,g,q,dq,u)
        f=d['normal'][40*t:40*t+40]
        for axis,label in enumerate(('FL','FR','RL','RR')):
            data.append(dict(ms=(t-j)*20,wheel=label,phase=phase,gap=now.max()-now[axis],
             dz=b[axis]-now[axis],pd=p[axis]-now[axis],goal=c[axis]-now[axis],
             linear_gap=b.max()-b[axis],pd_gap=p.max()-p[axis],generalized_N=load[axis],
             vertical=vertical_rate(q,dq,o,axis)[1],mean=f[:,axis].mean(),peak=f[:,axis].max(),body_z=d['body'][40*t-1,2]))
    return data
if __name__=='__main__':
    path=ROOT/sys.argv[1]
    data=snapshot()
    tl.table(path,data)
    for r in data:
        if 380<=r['ms']<=480:
            print(r['ms'],r['wheel'],*[round(float(r[n]),3) for n in 'phase gap dz pd goal linear_gap pd_gap generalized_N vertical mean peak body_z'.split()])
