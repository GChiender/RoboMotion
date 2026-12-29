"""Isolated, single-direction pressure diagnostics. Never alter the physics or accept a reversal."""
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,numpy as np
from measure import ROOT,sim,schedule,tl,rows,warm
from review import BASE,check
from firm_landing import Firm
from symmetric import positions,rates,mit,AXIAL,POLAR,LR
import pressure_grid as grid
from firm_grid import plan as oldplan

class Side:
    names=Firm.names
    right=Firm
    left=Firm
    def __init__(self):
        self.reset()
    def reset(self):
        self.c=self.right()
        self.c.reset()
        self.direction=0
    @property
    def command_ref(self):
        return -self.c.command_ref if self.direction==1 else self.c.command_ref
    @property
    def velocity(self):
        return self.c.velocity*np.array([1.,-1.,-1.]) if self.direction==1 else self.c.velocity
    @property
    def pre(self):
        return self.c.pre[LR[:4]] if self.direction==1 else self.c.pre
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        if np.shape(command)!=(3,) or not np.isfinite(command).all() or any(command[:2]):
            raise ValueError('pure spin only')
        z=command[2]
        if self.direction*z<0:raise ValueError('same direction only')
        if not self.direction and z:self.direction=int(np.sign(z))
        if self.direction==1:
            return mit(self.c.step(AXIAL*omega,POLAR*gravity,positions(q),rates(dq),(0.,0.,-z),mode))
        return self.c.step(omega,gravity,q,dq,command,mode)

class BothWays(Side):
    """Left measurements to right template, returned targets to original joint axes."""

def failures():
    return [(r['shape'],float(r['mu']),float(r['r']),int(r['n']),int(r['pause']),1,int(r['m']))for r in rows(BASE/'firm/distinct.csv') if r['status']!='ok']

def grid_for(label):
    if label=='witness':return failures()
    if label=='left_hold':return [k for k in oldplan('distinct')if k[2]>0]
    if label in ('expanded','left_timing'):
        return list(product(['step'],[.5,.7,.9],[1.3],range(150,174),range(1,46) if label=='expanded' else (1,4,7,8,9,13,14,20,45),[1],[150]))
    if label=='unused':
        return list(product(['step'],[.5,.7,.9],[-1.3,1.3],[177,186,196,208],[1,2,3,5,6,8,9,11,12,13,14,16,22,31,44],[1],[150]))
    return oldplan(label)

def diagnose(job):
    cls,k,path=job
    sh,mu,r,n,g,s,m=k
    a,b,t=schedule(sh,r,n,g,s,m)
    v=np.r_[a,b]
    w=warm(mu,[],cls)
    exception=''
    flags=[]
    first_pre=first_wheel=first_clip=None
    rec=sim.Recorder(w,len(v))
    for i,z in enumerate(v):
        phase=i-len(a)
        try:rec.tick(z,i>=len(a) and t is not None and phase>=t)
        except (ValueError,KeyError,AssertionError) as e:
            exception=repr(e)
            if isinstance(e,KeyError)and e.args:
                exception='non-wheel contact '+str(w.model.geom(e.args[0]).name)
            break
        pred=abs(rec.data[-1][8]).max()
        act=abs(rec.data[-1][7][12:,1]).max()
        clip=int(rec.data[-1][9].sum())
        if first_pre is None and pred>=15:first_pre=phase*20
        if first_wheel is None and act>=15:first_wheel=phase*20
        if first_clip is None and clip:first_clip=phase*20
        flags.append([phase*20,z,w.controller.velocity[2],*w.gyro, *w.down, pred,act,clip])
    l=len(flags)
    check(l>len(a),'failure before restart')
    d=rec.body[:l*40]
    q=d[:,6:]
    tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,1]**2+q[:,2]**2),-1.,1.)))
    def first(deg):
        h=np.flatnonzero(tilt>=deg)
        return (h[0]-len(a)*40)*.5 if len(h) else None
    if path:
        name='_'.join(map(str,[cls.__name__,mu,r,n,g]))
        np.savez_compressed(path/(name+'.npz'),body=d,normal=rec.normal[:l*40],metrics=np.array(flags),
            mit=np.array([x[7] for x in rec.data]),clips=np.array([x[9] for x in rec.data]),pos=np.array([x[4] for x in rec.data]))
    j=len(a)*40
    return dict(controller=cls.__name__,mu=mu,r=r,n=n,g=g,intended=len(v),finished=l,
      first_pre_ms=first_pre,first_wheel_ms=first_wheel,first_clip_ms=first_clip,clips=sum(x[-1]for x in flags),
      first_10_ms=first(10),first_25_ms=first(25),tilt_at_restart=tilt[j-1],tilt_before=tilt[:j].max(),
      tilt_deg=tilt.max(),rise_rate=np.linalg.norm(d[j-1,3:5]),peak_rate=abs(d[:,5]).max(),v0=flags[len(a)-1][2],
      wz=d[j-1,5], end_ms=(l-len(a))*20,exception=exception)

def diagnostics(dest,workers):
    dest.mkdir(exist_ok=False,parents=True)
    keys=failures()
    with ProcessPoolExecutor(workers)as pool:
        out=list(pool.map(diagnose,[(cls,k,dest)for cls in (Firm,BothWays)for k in keys]))
    tl.table(dest/'witness.csv',out)
if __name__=='__main__':
    dest=ROOT/sys.argv[1]
    if sys.argv[3]=='trace':diagnostics(dest,int(sys.argv[2]))
    else:
        grid.RawTurn=BothWays
        grid.inputs=grid_for
        grid.run(dest,sys.argv[3:],int(sys.argv[2]))
