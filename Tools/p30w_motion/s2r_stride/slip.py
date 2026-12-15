"""Offline estimates of wheel rolling consistency. No device transport."""
import numpy as np


def solve(v,near):
    """Unknown base velocity minimizing horizontal residual, and RMS per eligible frame."""
    if (v.ndim!=3 or v.shape[1:]!=(4,2) or not np.isfinite(v).all()
            or near.shape!=v.shape[:2] or near.dtype.kind!='b'):
        raise ValueError('expected finite wheel velocities and four support flags')
    n=near.sum(axis=1)
    denom=np.maximum(n,1)
    mean=(v*near[:,:,None]).sum(axis=1)/denom[:,None]
    residual=np.linalg.norm(v-mean[:,None],axis=-1)
    lower=np.sqrt((residual**2*near).sum(axis=1)/denom)
    lower[n<2]=np.nan
    mean[n<2]=np.nan
    return mean,lower


def estimate(v,near):
    return solve(v,near)[1]

def gaps(z,walk,calibrated):
    if z.ndim!=2 or z.shape[1]!=4 or not np.isfinite(z).all():
        raise ValueError('wheel heights')
    if calibrated:
        if z.shape[0]<10 or np.any(walk[:10]):
            raise ValueError('standing prefix missing')
        z=z-np.median(z[:10],axis=0)
    return z-z.min(axis=1)[:,None]


def stamp(raw,t,key,ms):
    clock=raw[key]
    if np.any(np.diff(clock)<=0) or np.any(np.diff(t)<=0):
        raise ValueError('non-monotone board clock')
    i=clock.searchsorted(t,'right')-1
    if i[0]<0 or np.max(t-clock[i])>ms*1_000_000 or np.max(np.diff(clock[i[0]:i[-1]+1]))>ms*1_000_000:
        raise ValueError('data gap')
    return i


def pair_bound(mid,edge):
    """Smallest half-distance of any pair of velocity segments, in the ground XY plane."""
    if mid.shape!=edge.shape or mid.ndim!=3 or mid.shape[1:]!=(4,2) or not np.isfinite([mid,edge]).all():
        raise ValueError('invalid tread')
    i,j=np.triu_indices(4,1)
    a,b=mid[:,i],mid[:,j]
    da,db=edge[:,i]-a,edge[:,j]-b
    def endpoint(delta,direction):
        p=(direction*direction).sum(2)
        t=(direction*delta).sum(2)
        x=np.clip(t/np.where(p==0,1,p),-1,1)
        return np.linalg.norm(delta-x[:,:,None]*direction,axis=2)
    def cross(x,y):
        return x[:,:,0]*y[:,:,1]-x[:,:,1]*y[:,:,0]
    # Segment interiors can only beat all four endpoints by intersecting.
    d=np.minimum.reduce([endpoint(a+s*da-b,db) for s in (-1,1)]+
                        [endpoint(b+s*db-a,da) for s in (-1,1)])
    det=np.abs(cross(da,db))
    through=(det>0)&(np.abs(cross(b-a,db))<=det)&(np.abs(cross(b-a,da))<=det)
    return np.min(np.where(through,0.,d),axis=1)/2
