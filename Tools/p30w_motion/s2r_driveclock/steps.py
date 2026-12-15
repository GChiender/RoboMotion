"""Board-clock observations. Never shift the measured response to the prediction."""
import numpy as np
MS=1_000_000

def _ordered(t,values):
    if t.dtype!=np.int64 or t.ndim!=1 or len(t)!=len(values) or len(t)<4 or not np.isfinite(values).all():
        raise ValueError('invalid time or samples')
    dt=np.diff(t)
    if dt.min()<=0 or dt.max()>4*MS:raise ValueError('unordered or interrupted')

def detect(t,v,start,direction,horizon=16,threshold=.05):
    """Extrapolate from the three preceding packets. Preserve crossing and confirmation."""
    _ordered(t,v)
    if v.ndim!=1 or direction not in (-1,1) or threshold<=0:raise ValueError('detector')
    i,j=t.searchsorted([start,start+horizon*MS])
    if i<3 or j>=len(t):raise ValueError('missing support')
    t=(t[i-3:j]-start)/MS
    y=v[i-3:j]
    x=t[:3]-np.mean(t[:3])
    prediction=y[:3].mean()+x.dot(y[:3])/x.dot(x)*(t[3:]-t[:3].mean())
    hit=direction*(y[3:]-prediction)>threshold
    k=np.flatnonzero(hit[:-1]&hit[1:])
    if not len(k):return None
    return tuple(float(x) for x in t[2+k[0]:5+k[0]])

def steps(t,u,on,off):
    """Stable local target history, per wheel. Neighbouring axes may change."""
    _ordered(t,u)
    if u.shape!=(len(t),4,6) or off<=on:raise ValueError('MIT')
    events=[]
    for k,j in zip(*np.where(abs(np.diff(u[:,:,1],axis=0))>=.5)):
        k=int(k+1)
        if not on<=t[k]<off or t[k]-18*MS<t[0] or t[k]+18*MS>t[-1]:continue
        a=t.searchsorted(t[k]-18*MS,'right')-1
        b=t.searchsorted(t[k]+18*MS)
        w=u[a:b,j]
        if (w[:,3]!=0).any() or (w[:,4]!=3).any():continue
        fixed=u[:,j,1:6]
        if np.all(fixed[a:k]==fixed[k-1]) and np.all(fixed[k:b]==fixed[k]):
            events.append((k,int(j)))
    return events

def compare(x,y):
    if x is None or y is None:return None
    lo,hi=y[0]-x[1],y[1]-x[0]
    mark='within' if lo>=-4 and hi<=4 else 'outside' if hi< -4 or lo>4 else 'uncertain'
    return y[1]-x[1],lo,hi,mark
