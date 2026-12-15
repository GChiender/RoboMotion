"""Reconstruct a 10 ms mode check and its alternating action schedule from previous timestamps."""
import numpy as np
from s2r_rgb.inputs import MS,require

STEP=500000
FRAME=20*MS
PHASE=1500000
MODES=('fixed','ten','parity','both')


def anchor(y,t):
    require(len(y)>=5 and np.all(np.diff(y)>0) and 0<t-y[-1]<=FRAME,'target age')
    x=y[-12:]-t
    gaps=np.flatnonzero(abs(np.diff(x)-FRAME)>STEP)
    if len(gaps):x=x[gaps[-1]+1:]
    require(len(x)>=5,'short clock tail')
    first=int(np.rint(np.median(x+np.arange(len(x),0,-1)*FRAME)))
    require(0<first<=FRAME,'ambiguous phase')
    slot=(first-PHASE+STEP//2)%(10*MS)-STEP//2
    require(first in (slot+PHASE,slot+PHASE+10*MS),'unsupported offset, cannot round across frame')
    return slot,first==slot+PHASE


def observed(raw,t):
    stamps=raw['target_board_ns']
    j=stamps.searchsorted(t)
    require(j>=60 and 0<t-stamps[j-1]<=4*MS,'missing clock')
    start=max(0,j-145)
    u=stamps[start:j]
    values=raw['target'][start:j]
    require(np.all(np.diff(u)>0) and np.max(np.diff(u))<=4*MS and
            np.all(np.diff(values[:,0,6])%200==1) and np.isfinite(values).all(),'gap')
    return u[1:][np.diff(values[:,:,:2],axis=0).any(axis=(1,2))]


def cycle(walk,first):
    require(len(walk)>0,'empty phase')
    out=np.empty(len(walk),bool)
    out[0]=first
    for j in range(1,len(out)):out[j]=not out[j-1] or walk[j]!=walk[j-1]
    return out


def pair(truth,sim):
    require(all((np.diff(v)>0).all() for v in (truth,sim)),'order')
    # Mutual nearest neighbours. Reject ties and offsets of at least half a 20-ms update.
    def nearest(x,y):
        j=y.searchsorted(x)
        left=np.maximum(0,j-1)
        right=np.minimum(j,len(y)-1)
        a,b=abs(x-y[left]),abs(x-y[right])
        return np.where(a<b,left,right),((a!=b)|(left==right))&(np.minimum(a,b)<10*MS)
    d=np.array([])
    if len(truth) and len(sim):
        j,keep=nearest(truth,sim)
        k,back=nearest(sim,truth)
        ok=keep&back[j]&(k[j]==np.arange(len(truth)))
        d=(truth[ok]-sim[j[ok]])/MS
    return dict(expected=len(truth),produced=len(sim),paired=len(d),miss=len(truth)-len(d),extra=len(sim)-len(d),
                mae=float(np.mean(abs(d))) if len(d) else None,p95=float(np.percentile(abs(d),95)) if len(d) else None,
                within_half=int(sum(abs(d)<=.5)),within_four=int(sum(abs(d)<=4)))
