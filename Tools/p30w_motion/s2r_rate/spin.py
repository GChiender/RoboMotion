"""D board-clock angular displacement. No sensors, device interfaces or commands."""
from math import degrees
import numpy as np
from s2r_linkbudget.budget import MS


class Motion:
    """Piecewise-linear continuous yaw. Integrate linear rates on partial intervals."""
    def __init__(self, ts, imu):
        if (ts.dtype.kind!='i' or ts.ndim!=1 or len(ts)<2 or np.any(np.diff(ts)<=0)
                or imu.shape!=(len(ts),10) or not np.isfinite(imu).all()):
            raise ValueError('invalid IMU series')
        norm=np.linalg.norm(imu[:,6:],axis=1)
        if np.any(np.abs(norm-1)>.001):
            raise ValueError('quaternion')
        x,y,z,w=(imu[:,6:]/norm[:,None]).T
        self.t=ts
        self.yaw=np.degrees(np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))))
        # Z-Y-X yaw derivative uses body rates, including instantaneous roll and pitch.
        sr,cr=2*(w*x+y*z),1-2*(x*x+y*y)
        cp2=sr*sr+cr*cr
        if np.any(cp2<1e-6):
            raise ValueError('Euler singularity')
        self.omega=(sr*imu[:,4]+cr*imu[:,5])/cp2

    def measure(self,a,b):
        if b<a:
            raise ValueError('reversed')
        t=self.t
        if a<t[0] or b>t[-1]:
            return None
        i=t.searchsorted(a,side='right')-1
        j=t.searchsorted(b)
        if a==b:
            return (0.,0.,0.)
        x=t[i:j+1]-a
        if np.any(np.diff(x)>10*MS):
            return None
        cut=np.clip(x,0,b-a)
        y=np.interp(cut,x,self.yaw[i:j+1])
        rate=np.interp(cut,x,self.omega[i:j+1])
        gyro=degrees(float((rate[1:]+rate[:-1])@np.diff(cut))*5e-10)
        return float(y[-1]-y[0]),gyro,float(np.abs(np.diff(y)).sum())


def cap_degrees(rate,ns):
    if not np.isfinite(rate) or rate<0 or type(ns) is not int or ns<0:
        raise ValueError("nonnegative rate and integer duration")
    return degrees(rate*ns*1e-9)


def latest(ts,t,ttl):
    i=int(ts.searchsorted(t,side='right'))-1
    return i if i>=0 and t-ts[i]<=ttl else None

def seen_at(clocks, deadline):
    """Last board instant evidenced by packets delivered by the host deadline."""
    latest_ns=None
    for b,h in clocks:
        i=h.searchsorted(deadline,side='right')-1
        if i>=0:
            stamp=int(b[i])
            latest_ns=stamp if latest_ns is None else max(stamp,latest_ns)
    return latest_ns

def forecast(sensor, host_ns, begin, deadline, horizon_ns):
    """Heading change through available IMU report time plus prediction horizon."""
    j=host_ns.searchsorted(deadline,'right')-1
    if j<0 or deadline-host_ns[j]>20*MS or sensor.t[j]<=begin:
        return None
    i=sensor.t.searchsorted(begin,'right')-1
    if i<0 or np.any(np.diff(host_ns[i:j+1])>20*MS):
        return None
    when=int(sensor.t[j])
    report=sensor.measure(begin,when)
    if report is None:return None
    return when,report[1]+degrees(float(sensor.omega[j])*horizon_ns*1e-9),report[2]
