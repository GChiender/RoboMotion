"""Spin about a symmetric rotor axis during low apparent load. Offline, no external I/O."""
import numpy as np

def runs(mask,minimum=11,trim=2):
    if minimum<2 or trim<0 or mask.ndim!=1:raise ValueError('segment')
    edges=np.diff(np.r_[0,mask,0].astype(int))
    return [(int(a)+trim,int(b)-trim) for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))
            if b-a>=minimum+2*trim]


def step(v,ref,dt,slope,inertia,arm,gain,drag,friction):
    # Exponential viscous response. Proximal dry friction in the same substep.
    k=3.*gain+drag
    w=-np.expm1(-k*dt/(inertia+arm))/k
    y=v+w*(3.*gain*ref-inertia*slope-k*v)
    return np.sign(y)*np.maximum(0.,np.abs(y)-w*friction)


def changes(ts,t,u,delay):
    if (len(ts)<2 or len(t)!=len(u) or len(t)==0 or np.any(np.diff(ts)<=0) or
        np.any(np.diff(t)<=0) or delay<0 or t[0]+delay>ts[0]):raise ValueError('clock or history')
    take=np.r_[True,u[1:]!=u[:-1]]
    edges=t[take]+delay
    state=u[take]
    i=edges.searchsorted(ts[:-1],'right')-1
    j=edges.searchsorted(ts[1:],'left')-1
    if np.any(j-i>1):raise ValueError('multiple edges in interval')
    return state[i],state[j],np.where(i==j,np.diff(ts),edges[j]-ts[:-1])


def forecast(initial,dt,a,b,first,slope,I,params):
    """Rows are consecutive intervals. No measured wheel speed except the initial observation."""
    gain,arm,drag,friction=np.asarray(params,float).reshape(-1,4).T[:,:,None]
    if (np.any(first>dt) or np.any(first<0) or np.any(dt<=0) or np.any(gain<=0)
        or np.any(np.minimum(np.minimum(arm,drag),friction)<0) or I<=0):raise ValueError('range')
    v=initial[None,:]
    result=[]
    for h,x,y,k,w in zip(dt,a,b,first,slope,strict=True):
        v=step(v,x,k,w,I,arm,gain,drag,friction)
        if (k<h).any():v=step(v,y,h-k,w,I,arm,gain,drag,friction)
        result.append(v)
    a=np.stack(result,axis=1)
    if not np.isfinite(a).all():raise ValueError('forecast')
    return a
