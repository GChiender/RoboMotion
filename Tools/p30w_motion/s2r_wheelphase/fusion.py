"""Short inertial propagation in world coordinates. Only seed-time measurements enter."""
import numpy as np
def support(h,v,method):
    if (h.ndim!=2 or h.shape[1]!=4 or not h.size or v.shape!=(*h.shape,3)
          or not np.isfinite(h).all() or not np.isfinite(v).all()):raise ValueError('kinematics')
    if method=='four':return np.median(v,axis=1)
    if method=='two':return np.take_along_axis(v,np.argsort(h,axis=1,kind='stable')[:,:2,None],1).mean(1)
    if method!='gap':raise ValueError(method)
    w=np.exp(-(h-h.min(1,keepdims=True))/.004)
    return (v*w[:,:,None]).sum(1)/w.sum(1,keepdims=True)
def increment(t,imu):
    if (t.ndim!=1 or t.dtype.kind!='i' or len(t)<2 or imu.ndim!=2 or imu.shape[1]<10 or
         len(imu)!=len(t) or not np.isfinite(imu).all() or not (0<np.diff(t).min()<=np.diff(t).max()<=10000000)):
        raise ValueError('bad IMU stream')
    n=np.linalg.norm(imu[:,6:10],axis=1,keepdims=True)
    if np.max(abs(n-1))>.02:raise ValueError('quaternion')
    q=imu[:,6:10]/n
    u=q[:,:3]
    a=imu[:,:3]
    world=a+2*np.cross(u,q[:,3:]*a+np.cross(u,a))-[0.,0.,9.81]
    dv=.5*(world[1:]+world[:-1])*np.diff(t)[:,None]*1.e-9
    return np.vstack([np.cumsum(dv[::-1],axis=0)[::-1],np.zeros(3)])
def estimate(t,imu,h,v):
    dv=increment(t,imu)
    if not (len(t)==len(h)==25 and 110000000<=t[-1]-t[0]<=130000000):
        raise ValueError('history')
    four=support(h,v,'four')
    two=support(h,v,'two')
    gaps=support(h,v,'gap')
    pred=np.median(gaps+dv,axis=0)
    return dict(four=four[-1],zero=np.zeros(3),two=two[-1],gap=gaps[-1],
        smooth=np.median(gaps,axis=0),gap40=np.median((gaps+dv)[-9:],axis=0),gap120=pred,
        pair120=np.median(two+dv,axis=0),four120=np.median(four+dv,axis=0),
        planar=np.r_[pred[:2],0.],vertical=np.r_[four[-1,:2],pred[2]])
def combine(a,b,k):
    if not (0<=k<8 and a.shape==b.shape and a.shape[1:]==(16,6) and len(a)):raise ValueError('mask')
    out=a.copy()
    for i,part in enumerate([slice(4),slice(4,12),slice(12,16)]):
        if k&(1<<i):out[:,part]=b[:,part]
    return out
