"""Causal anchors and discrete, strictly-before selection. No robot or policy IO."""
import numpy as np
from s2r_sweep.clock_math import jumps
MS=10**6
LEG=np.arange(16)%4!=3

def check(cond,name):
    if not cond:raise ValueError(name)

def valid(t):
    return t.ndim==1 and t.dtype.kind=='i' and len(t)>0 and (np.diff(t)>0).all()

def arrival(t,x,q,guard):
    """Closed integer interval of a uniform clock offset preserving every selected value run."""
    check(valid(t) and valid(q) and guard>=0 and x.ndim==2 and len(x)==len(t) and np.isfinite(x).all(),'clock')
    target=q-guard
    idx=t.searchsorted(target)-1
    check(idx[0]>=0 and target[-1]<=t[-1] and np.max(target-t[idx])<=52*MS,'SE2 support')
    changed=np.r_[0,1+np.flatnonzero(np.any(x[1:]!=x[:-1],axis=1))]
    cuts=t[changed]
    run=cuts.searchsorted(target)-1
    left=cuts[run]-target+1
    right=np.r_[cuts,t[-1]][run+1]-target
    return idx,int(left.max()),int(right.min())

def detected(x):
    check(x.ndim==3 and x.shape[1:]==(16,7) and len(x)>1 and np.isfinite(x).all(),'MIT')
    d=np.zeros_like(x[:,:,:6],bool)
    d[1:]=x[1:,:,:6]!=x[:-1,:,:6]
    ff=d[:,~LEG,2].any(1)
    leg=d[:,LEG,0].any(1)
    wheel=d[:,~LEG,1].any(1)
    rest=d.sum((1,2))-d[:,~LEG,2].sum(1)
    return dict(leg=leg,wheel=wheel,ff=ff,ff_only=ff&(rest==0),
                gain=d[:,:,3:].any((1,2)),changed=d.any((1,2)),mit_count=d.any(2).sum(1))

def phase(t,x,b):
    """Use the preceding two seconds of leg changes only. Return next update and packet ordinal."""
    i,j=t.searchsorted([b-2000*MS,b])
    a,m=t[i:j],x[i:j]
    check(valid(a) and a[0]<=b-1996*MS and a[-1]>=b-4*MS and
        np.diff(a).max()<=4*MS and jumps(m)==0,'coverage')
    changes=np.flatnonzero(detected(m)['leg'])
    recent=changes[a[changes]>=b-1000*MS]
    check(len(changes)>=75 and len(recent)>=40 and np.all(np.diff(recent)==10),'leg cadence')
    check(b-a[recent[-1]]<=21*MS,'no tail')
    ref=a[recent]-b+np.arange(len(recent),0,-1)*20*MS
    base=int(np.rint(np.median(ref)))
    check(np.max(abs(ref-base))<=MS//2,'clock spread')
    return int(b+base%(20*MS)),int(i+recent[-1]+10-(10 if base>=20*MS else 0)+(10 if base<0 else 0))

def slot(t,g,i):
    check(valid(g) and valid(t) and np.all(np.diff(g)==10*MS),'schedule')
    idx=i+np.arange(len(g))*5
    check(idx[0]>=0 and idx[-1]<len(t) and np.max(np.abs(t[idx]-g))<5*MS,'wrong phase')
    return idx

def fire(mask,method):
    check(mask.dtype.kind=='b' and mask.ndim==1 and len(mask)>0,'mode')
    seq=np.arange(len(mask))%2==0
    if method=='even':return seq
    change=np.r_[False,mask[1:]!=mask[:-1]]
    if method=='extra':return seq|change
    check(method=='reset','unknown schedule')
    for i in range(1,len(mask)):seq[i]=not seq[i-1] or change[i]
    return seq
