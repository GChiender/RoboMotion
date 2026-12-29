"""Reflect the complete pure-turn controller, never the MuJoCo model or recorded outcome."""
import numpy as np,sys
from core_v01.controller import REF
from stress_spin import Stress
from raw_review import ROOT,inspect,compare
LR=np.arange(16)^1
AXIAL=np.array([-1.,1.,-1.])
POLAR=np.array([1.,-1.,1.])

def positions(q):
    v=q[LR].copy()
    v[:4]=REF-(v[:4]-REF[LR[:4]])
    return v

def rates(dq):
    v=dq[LR].copy()
    v[:4]*=-1.
    return v

def mit(u):
    v=u[LR].copy()
    v[:4,0]=REF-(v[:4,0]-REF[LR[:4]])
    v[:4,1:3]*=-1.
    return v

class Symmetric:
    names=Stress.names
    def __init__(self):
        self.c=Stress()
        self.reset()
    def reset(self):
        self.c.reset()
        self.direction=0
    @property
    def command_ref(self):return self.c.command_ref*(-1 if self.direction<0 else 1)
    @property
    def velocity(self):
        return self.c.velocity*np.array([1.,-1.,-1.]) if self.direction<0 else self.c.velocity
    @property
    def pre(self):
        return self.c.pre[LR[:4]] if self.direction<0 else self.c.pre
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        z=command[2]
        if any(command[:2]) or not np.isfinite(z) or (self.direction and z*self.direction<0):
            raise ValueError('single-direction pure spin only')
        if not self.direction and z:self.direction=int(np.sign(z))
        if self.direction<0:
            return mit(self.c.step(AXIAL*omega,POLAR*gravity,positions(q),rates(dq),(0.,0.,-z),mode))
        return self.c.step(omega,gravity,q,dq,command,mode)

def one(k):return inspect(k,Symmetric)
if __name__=='__main__':compare(ROOT/sys.argv[1],sys.argv[3:],int(sys.argv[2]),one)
