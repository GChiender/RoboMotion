"""Contact geometry, wheel observations and predeclared SR9 drive parameter grid."""
from itertools import product
import numpy as np
from s2r_margin.gravity import sample

def modes():
    grid=product((0.,.0045,.009,.0135,.018),(0.,.5,1.5),(1.,.25),(100.,3.))
    return {'base' if i==0 else f'm{i:02}':v for i,v in enumerate(grid)}

def slip(axle,center,omega,r):
    a=np.asarray(axle[:2])
    norm=np.linalg.norm(a)
    if not np.isfinite(norm) or norm<.1: raise ValueError('axle too steep')
    v=np.asarray(center)+np.cross(omega,r)
    return np.array([v[0]*a[1]-v[1]*a[0],v[:2]@a])/norm

def weighted(x,w):
    if (w<0).any(): raise ValueError('load')
    return np.sqrt(np.average(x*x,weights=w)) if w.sum()>0 else None

def sense(t,n,x,tp,xp):
    if n not in (0,1,2,4) or tp[-1]>=0 or len(x)!=401: raise ValueError('history')
    return sample(np.r_[tp,np.arange(401)*500000],np.concatenate((xp,x)),t-n*500000)
