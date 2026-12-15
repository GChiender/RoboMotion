"""Terminal-coordinate lift from irregular, board-timed vertical acceleration."""
import numpy as np
from s2r_endtour.motion import MS,check

def delta(t):
    check(t.ndim==1 and t.dtype==np.int64 and len(t)>=2 and t[0]>0 and
          np.all((np.diff(t)>0)&(np.diff(t)<=10*MS)),'board clock')
    return np.diff(t)*1e-9

def backward(t,a):
    """Exact backward P1 quadrature. End velocity and height both zero."""
    dt=delta(t)
    check(a.shape==t.shape and np.isfinite(a).all(),'specific force')
    v=np.zeros(len(t));h=v.copy()
    for i in range(len(t)-2,-1,-1):
        v[i]=v[i+1]-.5*dt[i]*(a[i]+a[i+1])
        h[i]=h[i+1]-dt[i]*v[i+1]+dt[i]**2*(a[i]+2*a[i+1])/6
    return h,v

def fit(t,a,h,c):
    """Rows of c are nonnegative first and last compression, in metres."""
    y,v=backward(t,a)
    check(h.shape==t.shape and c.ndim==2 and c.shape[1]==2 and len(c) and
          np.min(c)>=0 and np.isfinite(c).all() and np.isfinite(h).all(),'geometry')
    rel=(t-t[-1])*1.e-9
    end=h[-1]-c[:,1:]
    rate=(h[0]-c[:,:1]-y[0]-end)/rel[0]
    return end+rate*rel+y,rate+v

def windows(t):
    dt=delta(t)
    check(t.shape==(9,) and np.all(np.abs(dt.reshape(2,4).sum(1)-.020)<.0005),'history window')
    p=np.zeros((2,9))
    for k,d in enumerate(dt):p[k//4,k:k+2]+=d/2
    return p

def choose(y,target):
    check(y.ndim==2 and y.shape[1]==2 and len(y)>1 and target.shape==(2,) and
          np.isfinite(y).all() and np.isfinite(target).all(),'impulses')
    residual=((y-target)**2).sum(1)
    return int(np.argmin(residual)),residual

def clipping(it,jt,mt,seed):
    """Nine board observations. Older commands are used on the delayed hip axes."""
    check(isinstance(seed,(int,np.integer)),'integer seed')
    for t in (it,jt,mt):
        check(t.ndim==1 and t.dtype==np.int64 and len(t) and t[0]>0 and np.all(np.diff(t)>0),'clock')
    last=it.searchsorted(seed)
    check(8<=last<len(it) and it[last]==seed,'missing start')
    ii=np.arange(last-8,last+1)
    windows(it[ii])
    jj=jt.searchsorted(it[ii],'right')-1
    ask=it[ii,None]-np.repeat(np.array([4*MS,0],dtype=np.int64),[4,12])
    kk=mt.searchsorted(ask,'right')-1
    for slots,clock,stamp in ((jj,jt,it[ii]),(kk,mt,ask)):
        check(np.min(slots)>=0 and np.all((stamp-clock[slots])<=4*MS) and
             np.all(np.diff(clock[slots.min():slots.max()+1])<=4*MS),'history gap')
    return ii,jj,kk

def episode(q,age,advanced):
    check(age.shape==(9,) and age.dtype==np.int64 and (0<=age).all() and (age<=4*MS).all() and
         q.shape[0:2]==(9,16) and q.ndim==3 and q.shape[2]>=2 and np.isfinite(q).all(),'age or state')
    y=q[:,:,:2].astype(float)
    if advanced:y[:,:12,0]+=age[:,None]*1.e-9*y[:,:12,1]
    return y
