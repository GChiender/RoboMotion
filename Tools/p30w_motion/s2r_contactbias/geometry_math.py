"""Wheel edge projection. Raw order FL RL FR RR. Heights in m."""
import numpy as np
from s2r_rgb.contact import relative
from s2r_rgb.contact_static import fit_rot

MS=1_000_000

def center(x):
    return x-x.mean(axis=-1,keepdims=True)

def edge(c,a,n):
    return center(relative(c@n,a@n))

def quiet(t,i,j,v,s,e):
    def span(t,step):
        d=np.diff(t)
        return (len(t)>=((e-s)/MS/step)*.98 and s<=t[0]<=s+2*step*MS and
                e-2*step*MS<=t[-1]<e and d.min()>0 and d.max()<=2*step*MS)
    return (span(t,5) and span(j,2) and np.isfinite(i).all() and
            np.max(abs(v))<.05 and np.max(np.linalg.norm(i[:,3:6],axis=1))<.03 and
            9.5<np.linalg.norm(i[:,:3].mean(0))<10.1)

def project(u,v):
    return fit_rot(u,v)[0]

def pair(r,t,n):
    return t.T@r@n
def matrix(r,kind):
    if kind not in ('body','world','both'):raise ValueError('mode')
    b,w=np.eye(2),r[:2,:2].T
    return b if kind=='body' else w if kind=='world' else np.c_[b,w]

def solve(mode,rows):
    A=np.vstack([matrix(r,mode) for r,d in rows])
    b=np.concatenate([d for r,d in rows])
    p,_,rank,_=np.linalg.lstsq(A,b,rcond=None)
    if rank!=A.shape[1]:raise ValueError('rank')
    return p if mode=='both' else np.r_[p,0.,0.] if mode=='body' else np.r_[0.,0.,p]

def infer(r,params):
    xy=r[2,:2]+matrix(r,'both')@params
    if not xy@xy<1.:raise ValueError('normal')
    return np.r_[xy,np.sqrt(1-xy@xy)]

def calf_shift(q,v):
    x=np.asarray(q,dtype=float).copy()
    if x.shape!=(16,) or np.shape(v)!=(4,) or not np.isfinite(v).all():raise ValueError('shape/value')
    x[2::4]+=v
    return x
