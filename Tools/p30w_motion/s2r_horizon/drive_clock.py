"""Packet response curves. The effort channel isn't an independent torque sensor."""
import numpy as np


def peak(g):
    g=np.asarray(g)
    if g.shape!=(7,) or not np.isfinite(g).all():raise ValueError('curve')
    i=int(np.argmax(g))
    return i if g[i]>=.3 and g[i]-np.max(np.delete(g,i))>.10+1e-12 else None


def response(change,outputs,partial=False):
    x,y=np.asarray(change),np.asarray(outputs)
    if (x.ndim!=2 or y.shape!=(len(x),7,x.shape[1]) or not np.isfinite(y).all()
            or not np.isfinite(x).all() or (np.linalg.norm(x,axis=0)<1.e-9).any()):
        raise ValueError('support')
    if partial:
        if np.linalg.matrix_rank(x)!=x.shape[1]:raise ValueError('rank')
        return np.einsum('jn,nij->ij',np.linalg.pinv(x),y)
    return np.sum(x[:,None]*y,axis=0)/np.sum(x**2,axis=0)


def support(t,event):
    a=np.searchsorted(t,event)[:,None]+np.arange(-1,7)
    if (not len(a) or a.min()<0 or a.max()>=len(t) or (np.diff(t)<=0).any() or
            (np.diff(t[a],axis=1)>4_000_000).any()):raise ValueError('invalid bracket')
    return a


def extract(d,order,left,right):
    t=d['state_board_ns']
    q=d['target_board_ns']
    x=d['state'][:,order]
    u=d['target'][:,order,:6]
    # Every reported change has one complete pre-publication packet and seven
    # post-publication packets at their original board times.
    ids=np.flatnonzero(np.diff(u[:,:,:2],axis=0).any((1,2)))+1
    ids=ids[(q[ids]>=left)&(q[ids]<right)]
    if (not len(ids) or (np.diff(ids)!=10).any() or (np.diff(q)<=0).any()
            or not np.isfinite(u[ids]).all() or (u[ids,:,3:]!=u[ids-1,:,3:]).any()):
        raise ValueError('MIT timing or gains')
    k=support(t,q[ids])
    kept=t[k[:,-1]]<right
    if not kept.any():raise ValueError("short interval")
    ids,k=ids[kept],k[kept]
    if ((x[k,:,5]!=4096).any() or x[k,:,6].any() or not np.isfinite(x[k,:,:3]).all()
            or (np.diff(q[ids])<=14_000_000).any() or t[k[-1,-1]]>=right):
        raise ValueError('health or overlap')
    def command(a):return a[:,:,0]*a[:,:,3]+a[:,:,1]*a[:,:,4]+a[:,:,2]
    change=command(u[ids])-command(u[ids-1])
    feedback=x[k]
    wash=(feedback[:,:,:,:2]*u[ids,None,:,3:5]).sum(-1)
    tau=feedback[:,:,:,2]*np.repeat([1.,1.,1.,2.],4)
    demand=np.stack([command(u[ids-1]),command(u[ids])],1)-wash[:,:1]
    if (abs(demand)>=u[ids,None,:,5]).any():raise ValueError('nominal limit')
    return dict(edges=q[ids],times=t[k],delta=change,y=np.diff(tau+wash,axis=1),
        effort=np.diff(tau,axis=1),dv=np.diff(feedback[:,:,:,1],axis=1))
