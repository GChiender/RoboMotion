"""Causal vertical initial-state estimate with piecewise-linear accelerations."""
import numpy as np
def speed(times,height,accel):
    t,z,a=map(np.asarray,(times,height,accel))
    if (t.ndim!=1 or len(t)<5 or t.dtype.kind!='i' or t[0]<=0 or z.shape!=t.shape
        or a.shape!=t.shape or not np.isfinite(a).all() or not np.all((z>.30)&(z<.9))
        or not np.all((np.diff(t)>0)&(np.diff(t)<=10_000_000))):
        raise ValueError('historical envelope')
    x=(t-t[-1])*1.e-9
    # Integrate backward from (s,v)=(0,0) at the seed. Signed dt matters.
    shift=np.zeros_like(x)
    velocity=0.
    for i in range(len(x)-2,-1,-1):
        dt=x[i]-x[i+1]
        shift[i]=shift[i+1]+velocity*dt+dt*dt*(2*a[i+1]+a[i])/6
        velocity+=.5*dt*(a[i+1]+a[i])
    u=x-x.mean()
    y=z-shift
    v=u@(y-y.mean())/(u@u)
    diff=y-y.mean()-u*v
    return v,np.sqrt(np.mean(diff*diff)),np.ptp(diff)
