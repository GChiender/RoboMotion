"""Alternative actuator memory and sensor clock, without any recorded suffix."""
from itertools import product
import numpy as np
from .signals import need,indices

def variants():
    values=(0,.03,.06,.12,.24)
    return list(product(values,values,(0,4,9)))

def ticks(anchor,k,size,j,enable):
    need(size>0 and 3<=j<30,'sample age')
    seq=k+10*np.arange(size)
    delta=seq-indices(seq,anchor) if enable else np.zeros_like(seq)
    ix=3+np.arange(size)*40-j-4*delta
    ix[0]=0
    need(np.all(ix>=0),'sample order')
    return ix

def choose(actions,prior,n,delay):
    need(0<=n and len(actions)==n//40+1 and delay in (0,4,9),'actuator memory')
    last=prior if n<40 else actions[-2]
    u=actions[-1].copy()
    if n%40<8:u[:4]=last[:4]
    if n%40<delay:u[4:12]=last[4:12]
    return u

def tape(t,u,clock,delay):
    need(u.shape==(len(t),16,6) and (np.diff(t)>0).all() and t[-1]>=clock[-1] and
         delay in (0,4,9) and np.isfinite(u).all(),'source')
    times=clock[:,None]-np.array([8]*4+[delay]*8+[0]*4)*500000
    i=t.searchsorted(times,'right')-1
    need(i.min()>=0,'coverage')
    return u[i,np.arange(16)]

def cost(r):
    need(r.shape==(27,) and np.isfinite(r).all() and np.all(r>=0),'metrics')
    return r.mean()+.25*max(r.max()-1.,0.)
