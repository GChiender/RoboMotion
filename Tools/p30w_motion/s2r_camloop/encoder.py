"""Observation diagnostics on a nonuniform nanosecond clock, outside the controller."""
import numpy as np

FIT=('左横移_003','左横移_005')
MS=1_000_000
SHIFTS=(-10,-8,-6,-4,-2,-1,-.5,0,.5,1,2,4,6,8,10)
Q=25./65536
V=np.repeat([30.,130.],[12,4])/65536

def quant(x,step,origin=0.):
    return origin+np.rint((x-origin)/step)*step

def valid(q,n):
    """Both edges and every intervening packet must be off the stops."""
    if n<1 or n>=len(q) or not np.isfinite(q).all():raise ValueError('coverage')
    count=np.vstack((np.zeros(q.shape[1],int),np.cumsum(abs(q)>=12.49,axis=0)))
    return count[n+1:]==count[:-n-1]

def cumulative(t,x,limit=4):
    dt=np.diff(t)
    if not (len(t)==len(x) and len(t)>1 and np.all((dt>0)&(dt<=limit*MS))
            and np.isfinite(x).all()):raise ValueError('support')
    return np.vstack((np.zeros(x.shape[1]),np.cumsum((x[:-1]+x[1:])*.5e-9*dt[:,None],axis=0)))

def shifted(t,x,ms):
    """Offline diagnostic only. Positive lag looks at later reads, no edge padding."""
    target=t+int(ms*MS)
    j=np.clip(t.searchsorted(target),1,len(t)-1)
    alpha=((target-t[j-1])/(t[j]-t[j-1]))[:,None]
    y=x[j-1]*(1-alpha)+x[j]*alpha
    y[(target<t[0])|(target>t[-1])]=np.nan
    return y

def smooth(x,n):
    if n==1:return x.copy()
    if n<1 or n>len(x):raise ValueError('filter')
    c=np.vstack((np.zeros(x.shape[1]),np.cumsum(x,axis=0)))
    return np.vstack((np.full((n-1,x.shape[1]),np.nan),(c[n:]-c[:-n])/n))

def angles(rot):
    """Sum per-increment log vectors expressed in successive body frames."""
    m=rot[:-1].transpose(0,2,1)@rot[1:]
    v=.5*(m-m.transpose(0,2,1))[:,[2,0,1],[1,2,0]]
    if not np.isfinite(v).all() or (np.trace(m,axis1=1,axis2=2)<2.9).any():raise ValueError('attitude jump')
    n=np.linalg.norm(v,axis=1)
    w=v*np.divide(np.arcsin(n),n,out=np.ones_like(n),where=n>0)[:,None]
    return np.vstack((np.zeros(3),np.cumsum(w,axis=0)))

def choose(fit,shifts=SHIFTS):
    if set(fit)!=set(FIT):raise ValueError('split leakage')
    score=np.array([fit[k] for k in FIT])
    if score.shape!=(2,len(shifts)) or not np.isfinite(score).all():raise ValueError('scores')
    return min(zip(score.mean(0),map(abs,shifts),shifts))[2]

def thin(t,x,n):
    if len(t)!=len(x) or len(t)<2 or n<1 or (np.diff(t)<=0).any():raise ValueError('thin support')
    idx=np.unique(np.r_[np.arange(0,len(t),n),len(t)-1])
    stamp=t-t[0]
    return np.column_stack([np.interp(stamp,stamp[idx],y[idx]) for y in x.T])

def implied(angle,rate):
    return np.divide(1e3*angle,rate,out=np.full(len(rate),np.nan),where=abs(rate)>=.4)
