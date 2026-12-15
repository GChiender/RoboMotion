"""Ideal, horizontal virtual range sensor and separate decision logic."""
import numpy as np
ANGLE=np.deg2rad(np.arange(360))
C,S=np.cos(ANGLE),np.sin(ANGLE)
def sweep(pose,room,boxes):
    x,y,h=pose
    dx,dy=np.cos(ANGLE+h),np.sin(ANGLE+h)
    u,v=room['size']
    if not (0<x<u and 0<y<v):raise ValueError('sensor pose')
    dx=np.where(abs(dx)<1.e-12,1.e-12,dx)
    dy=np.where(abs(dy)<1.e-12,1.e-12,dy)
    d=np.minimum(np.where(dx>0,u-x,-x)/dx,np.where(dy>0,v-y,-y)/dy)
    for l,b,r,t,z in boxes:
        if z<=.45:continue
        x1,x2=(l-x)/dx,(r-x)/dx
        y1,y2=(b-y)/dy,(t-y)/dy
        lo=np.maximum(np.minimum(x1,x2),np.minimum(y1,y2))
        hi=np.minimum(np.maximum(x1,x2),np.maximum(y1,y2))
        d=np.where((lo>0)&(hi>=lo),np.minimum(d,lo),d)
    return d
def vote(d,expected):
    for a in (d,expected):
        if a.shape!=(360,) or not np.isfinite(a).all() or a.min()<=0:raise ValueError('scan')
    edge=np.hypot(np.maximum(0,abs(C*d)-.497),np.maximum(0,abs(S*d)-.308))
    mask=(expected-d>.16)&(edge<=.31)
    return bool((mask&np.roll(mask,1)).any())
class Guard:
    def __init__(self):
        self.last=-20
        self.queue={}
        self.time=None
    def step(self,t,d=None,expected=None):
        if self.last+20!=t:raise ValueError('scan clock')
        self.last=t
        if t%100==0:
            if d is None or expected is None:raise ValueError('missing')
            self.queue[t+40]=vote(d,expected)
        if self.queue.pop(t,False) and self.time is None:self.time=t
        return self.time is not None
