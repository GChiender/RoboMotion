"""Compare q increments with integrated velocity on equal support, including fractional shifts."""
import numpy as np
from .vel_hold import MS,timeline,check
GRID=np.arange(-32,33)/4
MID=len(GRID)//2
RADIUS=8*MS
QCODE=25/65536
WINDOWS=(1,4,10,20)

def duration(t,i,j):
    return (t[j]-t[i])/MS

def integrated(t,v):
    """Integral of the piecewise linear dq interpolant in (rad/s) ms.

    Clamp the scratch slots beyond support. usable() removes all such rows.
    Subtract integer stamps before conversion to preserve the nanoseconds.
    """
    timeline(t)
    check(len(t)==len(v) and v.ndim==2 and np.isfinite(v).all(),'velocities')
    dt=np.diff(t)[:,None]/MS
    c=np.vstack((np.zeros(v.shape[1]),np.cumsum(.5*(v[1:]+v[:-1])*dt,0)))
    acc=np.diff(v,axis=0)/dt
    z=np.empty((len(GRID),*v.shape),float)
    for k,d in enumerate(GRID):
        at=np.clip(t+int(d*MS),t[0],t[-1])
        ix=np.minimum(t.searchsorted(at,'right')-1,len(t)-2)
        h=(at-t[ix])[:,None]/MS
        z[k]=c[ix]+h*(v[ix]+.5*h*acc[ix])
    return z

def usable(t,q,repeated,n):
    """Every candidate sees identical bracketed support including the ±8 ms guards."""
    timeline(t)
    check(len(t)==len(q) and q.shape==repeated.shape and q.ndim==2 and np.isfinite(q).all() and
          n in WINDOWS and repeated.dtype.kind=='b','coverage')
    i=np.arange(t.searchsorted(t[0]+RADIUS),t.searchsorted(t[-1]-RADIUS,'right')-n)
    check(len(i)>0,'short')
    j=i+n
    low=t.searchsorted(t[i]-RADIUS,'right')-1
    high=t.searchsorted(t[j]+RADIUS)
    check(low.min()>=0 and high.max()<len(t),'support')
    def clean(flags):
        prefix=np.vstack([np.zeros(q.shape[1],dtype='i8'),np.cumsum(flags,axis=0)])
        return prefix[high+1]==prefix[low]
    sat=(np.abs(q)>=12.5-QCODE)
    sat[1:]|=np.abs(np.diff(q,axis=0))>np.pi
    full=clean(sat)
    return i,j,full,full&clean(repeated)

def rms(z):
    return float(np.sqrt(np.mean(np.square(z))))

def fit(y,z,a):
    """Mean angle rate = s * integrated dq / dt + s * tau_ms * delta dq / dt_ms."""
    if len(y)==0:return dict(s=None,tau_ms=None,unit_ms=None)
    ab,_,rank,_=np.linalg.lstsq(np.column_stack((z,a)),y,rcond=None)
    unit=float(a@(y-z)/(a@a)) if np.any(a) else None
    if rank<2 or abs(ab[0])<=1e-12:return dict(s=None,tau_ms=None,unit_ms=unit)
    return dict(s=ab[0],tau_ms=ab[1]/ab[0],unit_ms=unit)

def scores(y,c,a,dt,wheel):
    """The quantization band is deterministic sensitivity, not a statistical interval."""
    check(c.shape==(len(GRID),len(y)) and a.shape==dt.shape==y.shape and
          np.all(dt>0) and np.isfinite(c).all() and np.isfinite(y+a+dt).all(),'values')
    row=dict(n=len(y),status='short')
    if not len(y):return row,[]
    z=c[MID]
    row.update(y_rms=rms(y),v_rms=rms(z),dynamic=rms(a),zero=rms(y-z),**fit(y,z,a))
    e=c-y
    err=np.mean(e*e,axis=1)
    k=int(err.argmin())
    # Bound the effect of a common q error and candidate-specific dq errors on SSE differences.
    # Half a q code at each endpoint, half a velocity code over the interval.
    u=(520 if wheel else 30)/131072
    budget=2*np.mean(np.abs(e-e[k])*(1000*QCODE/dt),axis=1)+2*u*(np.mean(abs(e)+abs(e[k]),axis=1)+
                      2*np.mean(1000*QCODE/dt))+u*u
    near=err-err[k]<=budget
    q=GRID[near]
    row.update(delay_ms=GRID[k],lo=q[0],hi=q[-1],choices=len(q),min_rms=np.sqrt(err[k]),
               shift_gain=1-np.sqrt(err[k])/row['zero'] if row['zero']>0 else None,
               strict_0=int(not near[MID]),strict_4=int(not near[MID+16]))
    if row['unit_ms'] is not None:row['unit_rms']=rms(y-z-row['unit_ms']*a)
    if row['s'] is not None:row['joint_rms']=rms(y-row['s']*(z+row['tau_ms']*a))
    if len(y)>=60:
        row['status']=('slow' if row['y_rms']<.1 else 'flat' if row['dynamic']<.003 else
                       'grid_edge' if k in (0,len(GRID)-1) else 'rank' if row['s'] is None else 'ok')
    return row,[dict(delay_ms=d,rms=np.sqrt(r),possible=int(ok)) for d,r,ok in zip(GRID,err,near)]

def predict(y,c,a,b):
    z=c[MID]
    k,=np.flatnonzero(GRID==b['delay_ms'])
    return dict(zero=rms(y-z),shift_only=rms(y-c[k]),unit_model=rms(y-z-b['unit_ms']*a),
        scale_only=rms(y-b['s']*z),joint_model=rms(y-b['s']*(z+b['tau_ms']*a)),
        **{'shift_'+str(i):rms(y-c[MID+i*4]) for i in (1,2,4,8)})

def measured(t,q,v,repeated,mode):
    check(v.shape==q.shape and mode in ('ordinal','board'),'alignment')
    timeline(t)
    if mode=='ordinal':t=np.arange(len(t))*2*MS
    c=integrated(t,v)
    for n in WINDOWS:
        i,j,full,clean=usable(t,q,repeated,n)
        dt=duration(t,i,j)
        for k in range(q.shape[1]):
            y=(q[j,k]-q[i,k])*1000/dt
            a=(v[j,k]-v[i,k])/dt
            shifted=(c[:,j,k]-c[:,i,k])/dt
            for tag,mask in [('full',full[:,k]),('clean',clean[:,k])]:
                if mode=='ordinal' and (n!=10 or tag=='full'):continue
                vals=y[mask],shifted[:,mask],a[mask],dt[mask]
                fields,curve=scores(*vals,k%4==3)
                yield k,mode,n*2,tag,len(i),fields,curve,vals
