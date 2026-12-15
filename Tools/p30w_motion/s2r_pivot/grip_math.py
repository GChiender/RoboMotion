"""Weighted inverse for no-slip horizontal velocity. SI, world velocity, body angular rates."""
import numpy as np
from s2r_prefix.turns import require,MS

def solve(a,b,weights):
    # a is the velocity column for body z angular velocity, b the negative residual
    # contact velocities with translation and body z suppressed. Eliminate translation.
    n=len(a)
    if (a.shape!=(n,4,2) or b.ndim!=4 or b.shape[:3]!=(n,4,2) or weights.shape!=(n,4)
            or np.any(weights<0.) or any(not np.isfinite(z).all() for z in (a,b,weights))):
        raise ValueError('invalid geometry or weights')
    wa=weights[...,None]
    centre=(wa*a).sum(1)/np.maximum(wa.sum(1),1e-15)
    x=a-centre[:,None,:]
    dot=np.sum(wa*x*x,axis=(1,2))
    numerator=np.sum((wa*x)[...,None]*b,axis=(1,2))
    good=((weights>0).sum(1)>=2)&(dot>weights.sum(1)*1.e-10)
    return np.divide(numerator,dot[:,None],out=np.full_like(numerator,np.nan,dtype=float),where=good[:,None])

def heading(q):
    if q.ndim!=2 or q.shape[1]!=4 or not np.all(abs(np.linalg.norm(q,axis=1)-1)<.02):
        raise ValueError('quaternion')
    x,y,z,w=(q/np.linalg.norm(q,axis=1)[:,None]).T
    c=1-2*(x*x+y*y)
    s=2*(y*z+w*x)
    den=c*c+s*s
    require(np.min(den)>.8,'pitch')
    return c/den,s/den

def parts(J,vel,axes):
    if J.shape[:3]!=(len(vel),4,2) or len(set(axes))!=16 or min(axes)<6:raise ValueError('axes')
    xs=[axes[:12],axes[12:],np.array([3,4])]
    return J[:,:,:,5],-np.stack([np.einsum('nfij,nj->nfi',J[:,:,:,idx],vel[:,idx]) for idx in xs],axis=-1)

def decompose(J,vel,axes,q,weights):
    a,b=parts(J,vel,axes)
    z=solve(a,b,weights)
    c,s=heading(q)
    rates=z*c[:,None]
    rates[:,2]+=s*vel[:,4]
    residual=a*z.sum(axis=1)[:,None,None]-b.sum(axis=3)
    residual-=residual.mean(axis=1)[:,None,:]
    return rates,np.sqrt((residual**2).sum(axis=2).mean(axis=1))

def imugrid(t,it,values):
    k=it.searchsorted(t)
    if (any(np.any(np.diff(u)<=0) for u in (t,it)) or k[0]==0 or k[-1]>=len(it)
            or np.diff(t).max()>4*MS or np.diff(it[k[0]-1:k[-1]+1]).max()>10*MS):
        raise ValueError('timing')
    y=values[k,3:10].copy()
    x=values[k-1,3:10]
    y[np.sum(x[:,3:]*y[:,3:],axis=1)<0,3:]*=-1.
    z=x+(y-x)*((t-it[k-1])/(it[k]-it[k-1]))[:,None]
    heading(z[:,3:])
    z[:,3:]/=np.linalg.norm(z[:,3:],axis=1)[:,None]
    return z[:,:3],z[:,3:]

def integrate(t,rates,bounds):
    if (not np.all(np.diff(t)>0) or not np.all(np.diff(bounds)>0)
            or t[0]>bounds[0] or t[-1]<bounds[-1] or len(t)!=len(rates)):
        raise ValueError('clock')
    idx=np.flatnonzero((t[1:]>bounds[0])&(t[:-1]<bounds[-1]))
    a=np.maximum(t[idx],bounds[0])
    b=np.minimum(t[idx+1],bounds[-1])
    weight=.5*((a-t[idx])+(b-t[idx]))/(t[idx+1]-t[idx])
    valid=np.isfinite(rates[idx])&np.isfinite(rates[idx+1])
    v=weight*rates[idx+1]+(1-weight)*rates[idx]
    covered=(b-a)[valid].sum()
    return (np.degrees(v[valid]@((b-a)[valid]*1e-9)) if covered else None),covered/MS

def by_axis(J,vel,axes,q):
    angular=J[:,:,:,5]
    negative=-J[:,:,:,axes]*vel[:,None,None,axes]
    c,_=heading(q)
    return c[:,None]*solve(angular,negative,np.ones((len(J),4)))
