"""Native time in integer nanoseconds. Windows never cross a new velocity request."""
import numpy as np
M=1_000_000

def need(ok,msg):
    if not ok:raise ValueError(msg)

def check(t,x):
    need(len(t)==len(x) and t.ndim==1 and t.dtype.kind=='i' and len(t)>2 and
         np.all(np.diff(t)>0) and np.isfinite(x).all(),'clock, values')

def changed(t,m,off,limit):
    check(t,m)
    need(m.shape[1:]==(16,m.shape[-1]) and m.shape[-1]>=5,'axis')
    i=np.searchsorted(t,off)-1
    need(i>=0,'missing prefix')
    w=m[:,12:]
    hold=(w[:,:,4]==5).all(axis=1)&(w[:,:,1]==0).all(axis=1)
    walk=(w[:,:,4]==3).all(axis=1)
    hits=np.flatnonzero(walk[:-1]&hold[1:]&(t[1:]>=off)&(t[1:]<off+420*M))+1
    need(len(hits)==1,'missing or multiple changes')
    j=hits[0]
    end=t.searchsorted(t[j]+150*M)
    need(end<len(t) and np.diff(t[i:end+1]).max()<=limit,'gap or missing tail')
    need(hold[j:end+1].all(),'inconsistent hold')
    return int(t[j])

def sealed(t,c,on,off,end):
    check(t,c)
    i,j=t.searchsorted([on,off])
    active=(c!=0).any(axis=1)
    need(c.shape[1:]==(3,) and 0<i<j<len(t) and t[i]==on and t[j]==off and
         active[i:j].all() and not active[i-1] and not active[j] and t[-1]>=end>=off,'invalid pulse')
    k=t.searchsorted(end)
    need(np.max(np.diff(t[i-1:k+1]))<=50*M,'missing command')
    later=np.flatnonzero(active[j+1:])
    next_on=int(t[j+1+later[0]]) if len(later) else None
    need(next_on is None or end<next_on,'censored')
    return next_on

def crest(t,x):
    check(t,x)
    need(x.ndim==1 and t[0]>=0 and t[-1]<=150*M and t[0]<10*M and
         t[-1]>=140*M and np.diff(t).max()<=10*M,'insufficient window')
    # Three-point centered median on the interior only. No extrapolation at edges.
    x=np.abs(x)
    mid=np.median(np.lib.stride_tricks.sliding_window_view(x,3),axis=1)
    a=t[1:-1]
    lo,hi=a.searchsorted(20*M),a.searchsorted(80*M,'right')
    j=lo+np.argmin(mid[lo:hi]);start=int(a.searchsorted(a[j]+20*M))
    k=start+np.argmax(mid[start:])
    return dict(first=x[0],raw_peak=x.max(),raw_at_ms=t[x.argmax()]/M,
        trough=mid[j],trough_ms=a[j]/M,peak=mid[k],peak_ms=a[k]/M,increase=mid[k]-mid[j])

def yaw_delta(q):
    q=q[[0,-1]].astype(float)
    n=np.linalg.norm(q,axis=1)
    need(np.isfinite(q).all() and np.max(abs(n-1))<.01,'orientation')
    x,y,z,w=(q/n[:,None]).T
    h=np.arctan2(2*(x*y+w*z),1-2*(y*y+z*z))
    return float(np.rad2deg(np.unwrap(h)[1]-h[0]))

def intervene(t,u,at,lag):
    check(t,u)
    w=u.copy();change=t>=at+lag
    need(change.any() and (w[change,12:,4]==5).all() and (w[change,12:,1]==0).all(),'not hold')
    w[change,12:,4]=12
    return w

def tail(b,next_cmd,streams):
    end=b+750*M
    if next_cmd is not None and next_cmd<=end:return 'next_command'
    for key,(t,x,lim) in streams.items():
        i,j=t.searchsorted([b,end])
        if i<=0 or j>=len(t):return 'short_'+key
        delta=np.diff(t[i-1:j+1])
        if delta.min()<=0 or delta.max()>lim*M:return 'gap_'+key
        if key=='target':
            u=x[i:j,-4:]
            if t[i]!=b or (u[:,:,4]!=5).any() or (u[:,:,1]!=0).any():return 'invalid_hold'
    return 'ok'

def bracket(prev,present,sim):
    need(prev<present,'invalid sample bracket')
    return (sim-present)/M,(sim-prev)/M

def orient_delta(q,t,w):
    import mujoco
    check(t,w)
    need(q.shape==(len(t),4) and w.shape==(len(t),3) and np.diff(t).max()<=10*M,'orientation support')
    need(np.max(abs(np.linalg.norm(q,axis=1)-1))<.01,'bad quaternion')
    a=np.asarray(q[0,[3,0,1,2]],dtype=float)
    b=np.asarray(q[-1,[3,0,1,2]],dtype=float)
    a/=np.linalg.norm(a);b/=np.linalg.norm(b)
    for dt,u,v in zip(np.diff(t),w[:-1],w[1:],strict=True):
        mujoco.mju_quatIntegrate(a,(u+v)*.5,dt*1e-9)
    return np.rad2deg(2*np.arccos(np.clip(abs(a@b),0,1)))
