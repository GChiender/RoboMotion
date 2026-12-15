"""Per-camera, causal image-content cross-check. Diagnostic only, no actuator interface."""
from collections import deque
import math
import numpy as np

MS=1_000_000
LIMIT=1.
MIN_STD=8.
MIN_NCC=.990
MIN_RICH=6
N=4
AGE=250*MS
PERIOD=150*MS

def rate(t,g,h,a,b,now):
    """ZOH of gyro z in degrees, never using either later camera time or later arrival."""
    if not 0<b-a<=PERIOD:return None
    j=min(int(t.searchsorted(b,side='right')),int(h.searchsorted(now,side='right')))
    i=int(t[:j].searchsorted(a,side='right'))-1
    if i<0 or j<=i or b-int(t[j-1])>10*MS or a-int(t[i])>10*MS:return None
    tt=t[i:j];hh=h[i:j];ww=g[i:j]
    if (not np.isfinite(ww).all() or np.any(np.diff(tt)>10*MS) or np.any(np.diff(hh)>20*MS)
        or np.any(np.diff(tt)<=0) or np.any(np.diff(hh)<=0)):return None
    edges=np.r_[a,tt[1:],b]
    return math.degrees(float(np.dot(ww,np.diff(edges)))*1.e-9)

def classify(v):
    if v is None or not math.isfinite(v):return 'unknown'
    return 'still' if abs(v)<.02 else 'slow' if abs(v)<.35 else 'turn'

def patches(a):
    if a.shape!=(180,320) or a.dtype!=np.uint8:raise ValueError('expected uint8 gray 320x180')
    f=a[10:-10,16:-16].reshape(4,40,6,48).transpose(0,2,1,3).reshape(24,-1).astype(np.float32)
    f-=f.mean(1,keepdims=True)
    return f

def similarity(x,y):
    """Median contrast-invariant similarity over sufficiently textured patches."""
    a,b=patches(x),patches(y)
    sx=np.mean(a*a,1);sy=np.mean(b*b,1)
    keep=np.minimum(sx,sy)>=MIN_STD*MIN_STD
    count=int(np.sum(keep))
    ncc=float(np.median(np.mean(a*b,1)[keep]/np.sqrt(sx[keep]*sy[keep]))) if count else None
    return count>=MIN_RICH and ncc>=MIN_NCC,count,ncc

class Check:
    def __init__(self):
        self.prev=None
        self.recent=deque(maxlen=N)

    def step(self,t,host,pixels,raw,delta,age):
        """One observation only. A blank result never implies permission to move."""
        before=self.prev
        status='ok'
        if before and (t<=before[0] or host<=before[1]):status='clock'
        elif age<0 or age>AGE:status='old_image'
        elif before is None:status='start'
        elif t-before[0]>PERIOD:status='frame_gap'
        elif delta is None or not math.isfinite(delta):status='imu_unknown'
        if pixels.shape!=(180,320) or pixels.dtype!=np.uint8 or not raw:raise ValueError('image missing')
        cause='none';motion=0.;support=0;ncc=None;span=0
        if before is not None:
            if raw==before[3]:cause='payload'
            elif np.array_equal(before[2],pixels):cause='pixels'
        if status=='ok':
            close,support,ncc=similarity(before[2],pixels)
            if close:
                self.recent.append(delta)
                motion=sum(self.recent);span=len(self.recent)
                if abs(motion)>=LIMIT and cause=='none':cause='inconsistent'
            else:self.recent.clear()
        else:self.recent.clear()
        self.prev=None if status in ('old_image','clock') else (int(t),int(host),pixels.copy(),raw)
        return dict(cause=cause,status=status,motion=motion,support=support,ncc=ncc,span=span)
