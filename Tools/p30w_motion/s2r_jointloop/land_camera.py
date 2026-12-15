"""Two simulated horizon depth strips. This is the only interface between truth and camera output."""
from numbers import Integral
import math
import numpy as np
from .land import AXIS,SLOPES,OFFSET,MAX_D,WIDTH,CALIBRATION,borders


def render(scene,stamp_ms,qpos7,*,noise=True,seed=0):
    a=np.asarray(qpos7,dtype=float)
    if (not isinstance(stamp_ms,Integral) or isinstance(stamp_ms,bool) or a.shape!=(7,) or
        not np.isfinite(a).all() or abs(np.linalg.norm(a[3:])-1.)>.0001):raise ValueError('bad camera state')
    w,x,y,z=a[3:7]
    # Horizon stabilization. True optical centers are offset along body X, possibly pitched.
    forward=np.array([1.-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])
    yaw=math.atan2(forward[1],forward[0])
    c,s=math.cos(yaw),math.sin(yaw)
    origin=a[:3]+OFFSET*AXIS*forward
    dx=AXIS*(c-s*SLOPES);dy=AXIS*(s+c*SLOPES)
    ray=(dx,dy)
    depth=np.full((2,WIDTH),np.inf)
    for axis,position,left,right,sign,height in borders(scene):
        k=int(axis)
        direction=ray[k]
        ok=(direction*sign< -1e-9)&(origin[:,2,None]<height)&(origin[:,2,None]>=0)
        d=np.divide(position-origin[:,k,None],direction,out=np.zeros_like(depth),where=ok)
        lateral=origin[:,1-k,None]+d*ray[1-k]
        valid=ok&(d>0)&(lateral>=left)&(lateral<=right)
        depth=np.where(valid,np.minimum(depth,d),depth)
    ok=(depth>=.20)&(depth<=MAX_D)
    d=np.where(ok,depth,0.)
    if noise:
        rng=np.random.default_rng((int(stamp_ms)*1009+int(seed))%(2**63))
        d+=rng.normal(0.,.001+.0002*d*d,d.shape)
        ok&=rng.random(d.shape)>.03
    z=np.where(ok&(d>=.2)&(d<=MAX_D),np.rint(1000*d),0).astype(np.uint16)
    return dict(stamp_ms=int(stamp_ms),depth_mm=z,calibration=CALIBRATION)
