"""Clock estimates use only packets strictly preceding the beginning of each clip."""
import numpy as np

MS=1_000_000

def jumps(x):
    """Discontinuities, not number of packets lost. Counter wraps at 200 on both logs."""
    seq=x[:,:,6]
    if not (np.all(seq==seq[:,:1]) and np.all((seq>=0)&(seq<200)&(seq==np.floor(seq)))):
        raise ValueError('MIT counter')
    return int(np.count_nonzero(np.diff(seq[:,0])%200!=1))


def prefix(t,x,a):
    i,j=np.searchsorted(t,[a-2000*MS,a])
    ts=t[i:j]
    xs=x[i:j]
    if (len(ts)<2 or ts[0]>a-1996*MS or ts[-1]<a-4*MS or np.diff(ts).max()>4*MS
        or np.diff(ts).min()<=0 or not np.all(np.isfinite(xs)) or jumps(xs)):
        raise ValueError('MIT coverage')
    changes=ts[1:][np.any(np.diff(xs[:,:,:6],axis=0)!=0,axis=(1,2))]
    if len(changes)<75:
        raise ValueError('insufficient changes')
    phase=(changes-a+5*MS)%(10*MS)-5*MS
    median=int(np.rint(np.median(phase)))
    spread=np.abs((phase-median+5*MS)%(10*MS)-5*MS)
    if np.percentile(spread,95)>0.5*MS:
        raise ValueError('inconsistent timer')
    return median,len(changes),float(np.median(spread))


def switches(x):
    wheels=x[:,3::4]
    standing=np.all(wheels[:,:,4]==5,axis=1)
    turning=np.all(wheels[:,:,4]==3,axis=1)
    stopped=np.all(wheels[:,:,1]==0,axis=1)
    return (1+np.flatnonzero(standing[:-1]&turning[1:]),
            1+np.flatnonzero(turning[:-1]&standing[1:]&stopped[1:]))


def sample(t,clock,guard):
    """Strictly before t_fire − guard, like s2r_contact.policy.latest."""
    ids=t.searchsorted(clock-guard*1000)-1
    if not (0<=guard<=2000 and np.all(np.diff(t)>0) and np.all(np.diff(clock)>0)
            and ids.min()>=0 and np.all(clock-t[ids]<=52*MS)):
        raise ValueError('SE2 gap or clock')
    return ids


def parity(t,x,a,p,window_ms=1000):
    """Which 10 ms tick saw position changes in the preceding static second?"""
    i,j=np.searchsorted(t,[a-window_ms*MS,a])
    changes=t[i+1:j][np.any(np.diff(x[i:j,:,0],axis=0)!=0,axis=1)]
    phase=((changes-a-p+5*MS)//(10*MS))%2
    return tuple(map(int,np.bincount(phase,minlength=2)))


def track(t,a,ticks):
    """Predict grid times from publication times alone after an initial clock fit.

    The 5 ms lookback and 2 ms shift bound keep all used stamps in the past,
    including at the guarded SE2 sample time. A gap invalidates the result.
    """
    baseline=t.searchsorted(a)
    indices=t.searchsorted(ticks-5*MS)
    if min(baseline,indices.min())<50:
        raise ValueError('no cadence history')
    ids=indices[:,None]-np.arange(50,0,-1)
    prior=baseline-np.arange(50,0,-1)
    stamps=t[ids]
    if np.any(np.diff(stamps)<=0) or np.any(np.diff(stamps)>4*MS):
        raise ValueError('cadence discontinuity')
    origin=np.median(t[prior]-a-2*MS*(prior-baseline))
    drift=np.rint(np.median(stamps-a-2*MS*(ids-baseline),axis=1)-origin).astype('int64')
    corrected=ticks+drift
    if (np.max(abs(drift))>2*MS or np.any(stamps[:,-1]>=corrected-2*MS)
        or np.any(ticks-stamps[:,-1]>9*MS) or np.any(np.diff(corrected)<=0)):
        raise ValueError('stale or unsafe clock')
    return corrected


def equivalent(t,u,ticks,guard):
    """Maximal connected nanosecond interval preserving sampled values around guard.

    Return [low, high) before clipping to allowed guard range and checking
    freshness separately. Treat repeated, numerically identical packets as one.
    """
    ids=sample(t,ticks,guard)
    begin=np.r_[0,1+np.flatnonzero((np.diff(u,axis=0)!=0).any(axis=1))]
    run=begin.searchsorted(ids,'right')-1
    use=run<len(begin)-1
    low=int(np.max(ticks[use]-t[begin[run[use]+1]],initial=0))
    high=int(np.min(ticks-t[begin[run]]))
    return low,high
