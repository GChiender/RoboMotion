"""No-slip alternatives. Force, base velocity and commanded direction cannot enter these rules."""
import numpy as np
MS=1_000_000

def mean(v,mask):
    den=mask.sum(1)
    y=(v*mask[:,:,None]).sum(1)/np.maximum(den,1)[:,None]
    y[den==0]=np.nan
    return y

def hypotheses(height,v):
    n=len(height)
    if not n or height.shape!=(n,4) or not np.isfinite(height).all() or any(
            v[k].shape!=(n,4,2) or not np.isfinite(v[k]).all()
            for k in ('edge','centre','wheel','no_leg','no_gyro')):
        raise ValueError('wheel observations')
    low=height<=height.min(1,keepdims=True)+.005
    j,i=np.triu_indices(4,1)
    a=v['edge']
    residual=np.linalg.norm(a[:,j]-a[:,i],axis=2)
    pair=(a[:,i]+a[:,j])/2
    rows=np.arange(n)
    best=pair[rows,residual.argmin(1)]
    feasible=np.where(low[:,i]&low[:,j],residual,np.inf)
    d=feasible.min(1)
    screened=pair[rows,feasible.argmin(1)]
    screened[d>.10]=np.nan
    order=height.argsort(1,kind='stable')
    return dict(mid=np.median(v['centre'],1),low=mean(a,low),lowest=a[rows,order[:,0]],
                two=a[rows[:,None],order[:,:2]].mean(1),pair=best,screened=screened,
                **{k:mean(v[k],low) for k in ('wheel','no_leg','no_gyro')}),low,d

def clock(t):
    return t.ndim==1 and t.dtype.kind=='i' and len(t)>0 and np.all(np.diff(t)>0)

def integral(t,a,query):
    """Offline trapezoidal primitive of linearly interpolated horizontal specific force."""
    if (not clock(t) or len(t)<2 or np.diff(t).max()>10*MS or not clock(query)
            or query[0]<t[0] or query[-1]>t[-1] or a.shape!=(len(t),2) or not np.isfinite(a).all()):
        raise ValueError('time/force')
    dt=np.diff(t)*1e-9
    full=np.vstack([np.zeros(2),np.cumsum(dt[:,None]*(a[1:]+a[:-1])*.5,axis=0)])
    k=np.minimum(len(t)-2,t.searchsorted(query,'right')-1)
    tau=(query-t[k])[:,None]*1e-9
    return full[k]+tau*(a[k]+.5*tau*(a[k+1]-a[k])/dt[k,None])

def heading(q,v):
    if q.shape!=(len(v),4) or not (abs(np.linalg.norm(q,axis=1)-1)<.01).all():
        raise ValueError('quaternion')
    w,x,y,z=(q/np.linalg.norm(q,axis=1)[:,None]).T
    co=1-2*(y*y+z*z);si=2*(x*y+w*z)
    n=np.hypot(co,si)
    if n.min()<.8:raise ValueError('tilt')
    return np.column_stack([co*v[:,0]+si*v[:,1],-si*v[:,0]+co*v[:,1]])/n[:,None]

def block(t,on,off,dur):
    if not clock(t) or np.diff(t).max()>4*MS or dur not in (40,120,240):
        raise ValueError('interval')
    a=t.searchsorted(np.arange(on,off,dur*MS,dtype=np.int64))
    i,j=a[:-1],a[1:]
    ok=j<t.searchsorted(off)
    return i[ok],j[ok]

def flow(rot,omega):
    # Horizontal velocity of the IMU relative to its base, per metre lever arm.
    n=len(rot)
    if (rot.shape!=(n,3,3) or omega.shape!=(n,3) or not np.isfinite(omega).all() or
        not np.allclose(rot@rot.transpose(0,2,1),np.eye(3)) or not np.allclose(np.linalg.det(rot),1.)):
        raise ValueError('pose or gyro')
    # Column i = [omega x e_i] projected to the horizontal world coordinates.
    return rot[:,:2]@np.cross(omega[:,None,:],np.eye(3)).transpose(0,2,1)

def trail(z,ix):
    if len(ix)==0 or min(ix)<9 or max(ix)>=len(z):
        raise ValueError('tail')
    return z[ix[:,None]-np.arange(10)].mean(1)
