"""Offline 360-degree virtual range scans with self-occlusion from the P30W collision model.

Neither the live MuJoCo state nor the model is changed. Distances are relative to
the actual scanner XY origin. Angles remain body-heading relative in degrees.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import mujoco as mj
import numpy as np
from s2r_contactbias.scan import C,S,sweep

DIRECTIONS=np.stack((C,S,np.zeros(360)),axis=1)
FRONT=(np.arange(360)<=60)|(np.arange(360)>=300)
GROUP=np.array([0,0,0,1,0,0],dtype=np.uint8)

def offset(mount):
    if np.isscalar(mount):return float(mount),0.
    a,b=mount
    return float(a),float(b)

def origin(pose,mount):
    a,b=offset(mount)
    x,y,h=pose
    co,si=math.cos(h),math.sin(h)
    return x+a*co-b*si,y+a*si+b*co,h

def scan(pose,scene,boxes,z,mount):
    if not (z>0 and np.isfinite(z)):raise ValueError('plane')
    # sweep expects a fixed .45 m plane. Keep exactly those solids taller than z.
    return sweep(origin(pose,mount),scene,[(l,b,r,t,1.) for l,b,r,t,top in boxes if top>z])

@lru_cache(maxsize=2)
def _scratch(m):
    if not np.all(m.geom_group[m.geom_bodyid!=0]==3):
        raise ValueError('unexpected dynamic geom group')
    return mj.MjData(m)

def cast(m,d,pose,z,mount):
    """Use transformed group-3 dynamic geoms only. Static room geometry is excluded."""
    x,y,h=origin(pose,mount)
    c,s=math.cos(h),math.sin(h)
    vec=np.empty((360,3))
    vec[:,0]=C*c-S*s
    vec[:,1]=S*c+C*s
    vec[:,2]=0.
    ids=np.empty(360,np.int32)
    distances=np.empty(360,np.float64)
    mj.mj_multiRay(m,d,np.array([x,y,z]),vec.ravel(),GROUP,False,-1,ids,distances,360,3.)
    return distances,ids

def body(w,pose,z,mount):
    # Per-process scratch for single-writer simulation workers. Re-establish FK
    # from current qpos rather than using the previous integration step's caches.
    m=w.model
    d=_scratch(m)
    d.qpos[:]=w.data.qpos
    mj.mj_fwdPosition(m,d)
    return cast(m,d,pose,z,mount)

@dataclass
class Frame:
    alarm:bool
    blind:bool
    strict:bool
    blocked:np.ndarray
    lost:np.ndarray
    short:np.ndarray

def evaluate(d,expected,self_dist,mount,bias,loss):
    if (any(x.shape!=(360,) or not np.isfinite(x).all() for x in (d,expected,self_dist))
            or min(d.min(),expected.min())<=0 or not np.isfinite(bias)):
        raise ValueError('range')
    if loss is None:loss=np.zeros(360,dtype=bool)
    if type(loss) is not np.ndarray or loss.dtype!=bool or loss.shape!=(360,):
        raise ValueError('loss must be a length-360 bool array')
    # Optical occlusion is decided before simulated measurement error.
    blocked=(self_dist>=0)&(self_dist<=d+1e-10)
    measured=d+bias
    a,b=offset(mount)
    edge=np.hypot(np.maximum(0.,np.abs(a+C*measured)-.497),np.maximum(0.,np.abs(b+S*measured)-.308))
    lost=loss|(measured<=0)
    short=(~(blocked|lost))&(expected-measured>.16)&(edge<=.31)
    alarm=bool((short&np.roll(short,1)).any())
    blind=bool(((lost|blocked)&FRONT).any())
    return Frame(alarm,blind,blind or alarm,blocked,lost,short)

def frame(w,pose,local,scene,boxes,z=.12,mount=.40,bias=.05,loss=None):
    """One level virtual scan. w is the worker's World, pose and local are (x,y,yaw)."""
    measured=scan(pose,scene,boxes,z,mount)
    expected=scan(local,scene,scene['boxes'],z,mount)
    self_dist,_=body(w,pose,z,mount)
    return evaluate(measured,expected,self_dist,mount,bias,loss)
