"""Causal left-gait ablations for the raw velocity study. No actor or device IO."""
from itertools import product
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from bilateral import failures, grid_for, grid
from firm_landing import Firm, LIVE
from angle_control import Fused
from pressure import diagonal, H, differential
from core_v03.controller import TURNS,DT,TRACK,ROLL,MID,YAW_CAP,LOW,_smooth
from core_v03.settling import hip_reference
from core_v03.continuous import project_calf
from settle import ROOM, allocate
from measure import ROOT,tl,rows
from raw_review import inspect

class Recovery(Firm):
    features=()
    def reset(self):
        super().reset()
        self.since=0
        self.returned=False
        self.brake_left=False
        self.before_restart=0.
        self.prior_request=0.
        self.unwind_error=0.
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        z=command[2]
        pure=mode=='walk' and not any(command[:2])
        if not z and pure and self.velocity[2]>2*MID:
            self.brake_left=True
        if not pure or z:self.brake_left=False
        if self.gap and pure and z>MID and self.previous_request>MID:
            self.returned=True
            self.before_restart=self.velocity[2]
            self.unwind_error=0.
            self.since=1
            if 'continued' in self.features and 1e-8<self.velocity[2]<LIVE-1e-8:
                self.gap=0
                self.arm_left=True
        if not pure or z<=0:
            self.since=0
            self.returned=False
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.brake_left and 'prebrake' in self.features:
            gain=1.-_smooth((self.velocity[2]-MID)/(LIVE-MID))
            differential(u,3.*gain*omega[2])
            u[:4,0]+=.5*gain*(-gravity[1]+omega[0]*np.sqrt(H/9.81))
            self._guard(u,q,dq)
        if not self.returned:return u
        a=self.since*DT*TURNS[1][0]
        self.since+=1
        tau=np.sqrt(H/9.81)
        gain=1 if 'keep' in self.features else 1.-_smooth(a-1.)
        if 'pitch' in self.features:
            shift=gain*ROLL*H*(gravity[0]/tau+omega[1])
            v=u[12:,1]
            v+=np.clip(shift,min(0.,-ROOM-v.min()),max(0.,ROOM-v.max()))
        if 'roll' in self.features:
            u[:4,0]+=.5*gain*(-gravity[1]+omega[0]*tau)
        if 'level' in self.features:diagonal(u,omega,q,gain)
        if 'velocity' in self.features:
            u[:4,0]+=.5*gain*omega[0]*tau
        if 'pose' in self.features:
            u[:4,0]-=.5*gain*gravity[1]
        self._guard(u,q,dq)
        return u
    def _balance(self,u,omega,gravity,q,dq,f,wz,theta,blend):
        if self.returned and 'clear' in self.features:
            self.drift.fill(0.)
        super()._balance(u,omega,gravity,q,dq,f,wz,theta,blend)

def specific(tag):
    return type('Left'+tag.replace('+','_'),(Recovery,),dict(features=tag.split('+')))

def one(item):
    tag,k=item
    return dict(label=tag,**inspect(k,specific(tag)))

def problems():
    old=failures()
    old+=[('step',.9,1.3,n,g,1,150)for n,g in ((181,5),(181,6),(201,6),(201,10),(181,9),(193,12),(193,15),(193,44))]
    return old

def matrix(phase):
    if phase=='effects':
        names=['guard','clear','continued','prebrake','prebrake+continued']
        names += [x+y for x in ['pitch','roll','pitch+roll','pitch+level','pitch+pose','pitch+velocity','pitch+roll+clear','pitch+pose+clear','pitch+roll+prebrake','pitch+roll+continued'] for y in ('','+keep')]
        return names,problems()
    raise KeyError(phase)

def report(tag,a):
    passed=[r for r in a if r['status']=='ok']
    print(tag,len(passed),len(a),'failures',','.join(f"{r['mu']}/{r['n']}/{r['pause']}"for r in a if r['status']!='ok')[:130],
          *[round(max(abs(float(r[k]))for r in passed),4)for k in ('error','peak_xy','cycle_all_n')]if passed else [],flush=True)
def study(dest,names,keys,workers,func=one):
    with ProcessPoolExecutor(workers)as pool:
        tests=pool.map(func,product(names,keys))
        data=[]
        for tag in names:
            v=[next(tests)for _ in keys]
            report(tag,v)
            data.extend(v)
    tl.table(dest,sorted(data,key=lambda r:-len(r)))
if __name__=='__main__':
    study(ROOT/sys.argv[1],*matrix(sys.argv[3]),int(sys.argv[2]))
