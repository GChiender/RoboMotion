"""Read-only feedback freshness. The predictor uses completed runs before the cut."""
import numpy as np
MS=10**6
LEG=np.arange(16)%4!=3
CYCLE=256
LENGTH=3
PREFIX=4*CYCLE

def check(ok,name):
    if not ok:raise ValueError(name)

def timeline(t):
    check(t.ndim==1 and t.dtype.kind=='i' and len(t)>1 and np.all((np.diff(t)>0)&(np.diff(t)<=4*MS)),'gap')

def held(x):
    check(x.ndim==3 and x.shape[1]==16 and x.shape[2]>=3 and len(x)>1 and np.isfinite(x[:,:,:3]).all(),'state')
    return np.vstack([np.zeros((1,16),bool),np.all(x[1:,:,:3]==x[:-1,:,:3],axis=2)])

def runs(s):
    e=np.diff(np.r_[False,s,False].astype(int))
    return np.where(e==1)[0],np.where(e==-1)[0]

def forecast(t,x,cut):
    """At packet cut, predict first duplicate ordinal modulo 256, using raw rows <cut only."""
    check(PREFIX<=cut<=min(len(x),len(t)),'sequence')
    start=cut-PREFIX
    timeline(t[start:cut])
    a,b=runs(held(x[start:cut])[:,LEG].all(1))
    full=start+a[(a>1)&(b<PREFIX)&(b-a==LENGTH)]
    check(len(full)>=2 and np.all(np.diff(full)==CYCLE),'phase')
    return int((full[-1]-cut)%CYCLE),full

def profile(n,first):
    check(n>0 and 0<=first<CYCLE,'phase')
    return ((np.arange(n)-first)%CYCLE)<LENGTH

def lattice(x):
    values=np.unique(x)
    if len(values)==1:return 1,None,None
    b=np.diff(values)*65536
    codes=np.rint(b).astype('i8')
    check(len(b)>0 and codes.min()>0 and np.max(np.abs(b-codes))<=1e-7,'lattice')
    return len(values),int(codes.min()),int(np.gcd.reduce(codes))
