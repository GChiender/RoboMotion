"""Physical initial-state hypotheses and fixed historical study design. No I/O."""
import numpy as np

MODES=('sr9','zero','xyz','roll','mid','level','high','load','warm20','warm60','warm120',
       'speed60','depth60','blend60','depth20','depth120','depthload',
       'half20','half60','half120','halfload','weight','accel','momentum','balance')
TRAIN=('D1','CL2','CR1')
REVIEW=('D2','CL3','CR2')
MS=1_000_000
WEIGHTS=(.45,.45,.10)
GUARD=(1.02,1.02,1.03)
SEED=601222


def strict(t,v,at,query,max_ms):
    """Linear interpolation of a strict prefix; last observation held through the cut."""
    b=t.searchsorted(at)
    a=max(0,t.searchsorted(query.min())-1)
    stamps=t[a:b]
    x=v[a:b]
    if (not len(stamps) or stamps[0]>query.min() or query.max()>=at or
        np.any(np.diff(stamps)<=0) or np.diff(np.r_[stamps,at]).max()>max_ms*MS or
        not np.all(np.isfinite(x))):raise ValueError('unsupported history')
    return np.stack([np.interp(query-at,stamps-at,c) for c in x.reshape(len(x),-1).T],1).reshape((len(query),*v.shape[1:]))


def elevation(accel,target):
    """Bounded first vertical acceleration crossing. Report end stops in diagnostics."""
    lo,hi=-.008,0.
    if accel(lo)<=target:return lo
    if accel(hi)>=target:return hi
    for _ in range(16):
        p=.5*(lo+hi)
        if accel(p)>target:lo=p
        else:hi=p
    return .5*(lo+hi)


def choose(r):
    """Columns are wheel, body rate, leg; normalize against SR9 before passing."""
    if (r.ndim!=4 or r.shape[1:]!=(3,2,3) or np.any(r<0) or
        not np.isfinite(r).all() or not np.all(r[0]==1)):raise ValueError('dev scope')
    scores=(r@WEIGHTS).mean(axis=(1,2))
    admissible=np.all(r.mean(2)<=GUARD,axis=(1,2))
    return int(np.argmin(np.where(admissible,scores,np.inf))),int(scores.argmin()),scores,admissible


def blend(a,b,w):return a*w+b*(1.-w)


def block_weights(lengths,reps=2000):
    """Circular moving blocks, preserving each turn and paired window identity."""
    rng=np.random.default_rng(SEED)
    out=[]
    for n in lengths:
        k=min(n,5)
        start=rng.integers(n,size=(reps,(n+k-1)//k))
        ids=((start[:,:,None]+np.arange(k))%n).reshape(reps,-1)[:,:n]
        counts=np.zeros((reps,n),dtype=int)
        np.add.at(counts,(np.arange(reps)[:,None],ids),1)
        out.append(counts)
    return np.hstack(out)


def support_load(m,g,a,dv):
    return m*np.clip([g,g+a,g+a+dv/.015],0.,2*g)
