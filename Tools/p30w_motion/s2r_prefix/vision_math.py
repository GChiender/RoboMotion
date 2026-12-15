"""Body-frame optical observations. No absolute depth and no metric body speeds."""
import numpy as np
from scipy.spatial.transform import Rotation

def derotate(a,b,w):
    if a.ndim!=2 or b.shape!=a.shape or a.shape[1]!=3 or len(a)==0 or w.shape!=(3,):
        raise ValueError('rays')
    if not np.isfinite(w).all() or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('finite')
    return Rotation.from_rotvec(w).apply(b)

def fit(A,d):
    """Estimate T / depth, assuming common inverse depth in one view."""
    if len(d)<8:raise ValueError('few')
    scale=np.ones(len(d))
    for _ in range(5):
        lhs=(A*scale[:,None,None]).reshape(-1,A.shape[-1])
        rhs=(d*scale[:,None]).ravel()
        if np.linalg.cond(lhs)>1e4:raise ValueError('degenerate')
        u=np.linalg.lstsq(lhs,rhs,rcond=None)[0]
        e=np.linalg.norm(A@u-d,axis=-1)
        scale=1/np.sqrt(1+(e/max(1e-4,1.5*np.median(e)))**2)
    return u


def horizontal(a,b,cell,duration):
    if not (.09<=duration<=.11) or len(a)!=len(cell) or b.shape!=a.shape:
        raise ValueError('support')
    if not np.allclose(np.linalg.norm(a,axis=1),1.) or not np.allclose(np.linalg.norm(b,axis=1),1.):
        raise ValueError('bearings')
    mid=(a+b)/2
    m=mid/np.linalg.norm(mid,axis=1)[:,None]
    A=np.eye(3)-m[:,:,None]*m[:,None,:]
    d=a-b
    odd=(cell%8+cell//8)%2==1
    error=[]
    for design in (A[:,:,2:],A):
        estimates=np.zeros_like(d)
        for part in (odd,~odd):
            if len(np.unique(cell[part]))<4:raise ValueError('geometry')
            estimates[~part]=design[~part]@fit(design[part],d[part])
        error.append(np.median(np.linalg.norm(d-estimates,axis=1)))
    return fit(A,d)/duration,*error


def select(rows,stamp,host):
    avail=previous=across=following=None
    for i,r in enumerate(rows):
        if r['begin']>=r['end'] or i and rows[i-1]['end']!=r['begin']:
            raise ValueError('frames')
        if r['end']<=stamp:
            previous=r
            if r['host']<=host:avail=r
        elif r['begin']<=stamp:across=r
        elif following is None:following=r
    return dict(available=avail,previous=previous,across=across,next=following)

def integrate(t,rates,a,b):
    i=int(np.searchsorted(t,a,'right'))-1
    j=int(np.searchsorted(t,b))
    if i<0 or j>=len(t) or i>=j or a>=b:raise ValueError('range')
    ns=t[i:j+1]-a
    delta=np.diff(ns)
    if not np.all((delta>0)&(delta<=6_000_000)):raise ValueError('imu gap')
    ticks=np.r_[0,ns[1:-1],b-a]
    w=np.column_stack([np.interp(ticks,ns,v) for v in rates[i:j+1].T])
    increments=.5e-9*(w[1:]+w[:-1])*np.diff(ticks)[:,None]
    r=Rotation.identity()
    for step in Rotation.from_rotvec(increments):r=r*step
    return r.as_rotvec(),int(delta.max()),i,j

def expansion(p,q,duration,cam):
    if cam not in ('video0','video2') or not .09<=duration<=.11:raise ValueError('camera or duration')
    x,y=np.triu_indices(len(p),1)
    near=np.linalg.norm(p[x]-p[y],axis=1)
    far=np.linalg.norm(q[x]-q[y],axis=1)
    valid=(near>=160)&(far>0)
    if valid.sum()<16:return None
    sign=1 if cam=='video2' else -1
    return sign*np.median(np.log(far[valid]/near[valid]))/duration
