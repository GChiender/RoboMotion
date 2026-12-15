"""One-sided IMU diagnostics, no control, packet rescheduling, or backfill."""
import numpy as np

MS=1_000_000

def extract(t,imu):
    if (t.ndim!=1 or len(t)<2 or t.dtype!=np.int64 or imu.shape!=(len(t),10)
        or not np.isfinite(imu).all()):raise ValueError('IMU packets')
    dt=np.diff(t)/MS
    good=(dt>=4)&(dt<=6)
    q=imu[:,6:10]
    norms=np.linalg.norm(q,axis=1)
    if np.max(abs(norms-1))>.05:raise ValueError('orientation')
    a=q[:-1]/norms[:-1,None]
    b=q[1:]/norms[1:,None]
    # Log of conjugate(previous) times current, shortest arc in the previous body frame.
    v=a[:,3:]*b[:,:3]-b[:,3:]*a[:,:3]-np.cross(a[:,:3],b[:,:3])
    c=np.sum(a*b,axis=1)
    norm=np.linalg.norm(v,axis=1)
    rot=2*np.arctan2(norm,abs(c))
    z=np.divide(rot,norm,out=np.zeros_like(norm),where=norm>0)*v[:,2]*np.sign(c)
    w=(imu[:-1,5]+imu[1:,5])*.5
    eq=np.divide(1000*z,w,out=np.full(len(z),np.nan),where=abs(w)>=.12)
    code=(abs(eq-7.5)<.25).astype('i1')-(abs(eq-2.5)<.25).astype('i1')
    slow=code*good
    flag=slow*(abs(w)>=.4)
    raw=np.divide(1000*z,dt,out=np.full(len(z),np.nan),where=good)
    return dict(dt=dt,good=good,w=w,eq=eq,raw=raw,z=z,flag=flag,slow=slow)

def streaks(code):
    """Marks only the third and subsequent intervals of a continuous alternation."""
    result=np.zeros(len(code),bool)
    result[2:]=(code[:-2]!=0)&(code[1:-1]==-code[:-2])&(code[2:]==code[:-2])
    return result

def paired(s):
    f=s['flag']
    return np.r_[False,(f[1:]*f[:-1]<0)&(s['w'][1:]*s['w'][:-1]>0)]

def mark(s):
    """Output indexed by the right edge of each interval. NaN means unusable."""
    result=s['raw'].copy()
    result[s['flag']!=0]=np.nan
    i=np.flatnonzero(paired(s))
    result[i]=1000*(s['z'][i-1]+s['z'][i])/(s['dt'][i-1]+s['dt'][i])
    return result

def edge(v,sign,threshold=.4):
    if sign not in (-1,1):raise ValueError('direction')
    ok=np.isfinite(v)&(sign*v>threshold)
    hit=np.flatnonzero(ok[:-2]&ok[1:-1]&ok[2:])
    if not len(hit):return None
    return int(hit[0]),int(hit[0]+2)

def turn_rate(x):
    """Wheel-speed contrast R-L. Input order FL FR RL RR. Not chassis yaw."""
    if x.ndim!=2 or x.shape[1]!=4 or not np.isfinite(x).all():raise ValueError('wheels')
    return .5*(x[:,1]+x[:,3]-x[:,0]-x[:,2])

def counter(t,imu,flags):
    """Sensitivity only. Compose gyro increments at marked intervals, native rotations elsewhere."""
    import mujoco as mj
    q=imu[:,[9,6,7,8]].copy()
    q/=np.linalg.norm(q,axis=1,keepdims=True)
    y=q.copy()
    d=None
    for i in range(1,len(t)):
        if flags[i-1]:
            y[i]=y[i-1]
            mj.mju_quatIntegrate(y[i],.5*(imu[i-1,3:6]+imu[i,3:6]),(t[i]-t[i-1])*1e-9)
            d=np.zeros(4)
            mj.mju_mulQuat(d,y[i],q[i]*[1.,-1.,-1.,-1.])
        elif d is not None:
            mj.mju_mulQuat(y[i],d,q[i])
        if y[i-1]@y[i]<0:y[i]*=-1.
    return y[:,[1,2,3,0]]
