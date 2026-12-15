"""Same-capture stereo matching and causal timing estimates. No device code."""
import numpy as np

MS=1_000_000
COUNT=31
HISTORY=64


def require(ok,what):
    if not ok:
        raise ValueError(what)


def _nearest(origin,other):
    """Return nearest indices. Both neighbours must be strictly farther on accepted pairs."""
    j=np.searchsorted(other,origin)
    before=np.maximum(0,j-1)
    after=np.minimum(len(other)-1,j)
    a=np.abs(origin-other[before])
    b=np.abs(origin-other[after])
    return np.where((a==b)&(before!=after),-1,np.where(a<=b,before,after))


def select(front,rear,left_key,right_key):
    """Input columns are sequence, driver monotone ns and dequeue monotone ns."""
    require(len(left_key)==3 and all(left_key) and left_key==right_key,'session, boot, epoch')
    for cam in (front,rear):
        require(cam.ndim==2 and cam.shape[1]==3 and len(cam)>0 and cam.dtype==np.int64 and
                (np.diff(cam,axis=0)>0).all(),'unordered stream')
    _,i,j=np.intersect1d(front[:,0],rear[:,0],assume_unique=True,return_indices=True)
    counts=dict(front_only=len(front)-len(i),rear_only=len(rear)-len(j))
    keep=np.ones(len(i),bool)

    def remove(label,reject):
        counts[label]=int(np.count_nonzero(keep&reject))
        keep[reject]=False

    remove('start',(i==0)|(j==0))
    for cam,ids in ((front,i),(rear,j)):
        prev=np.maximum(ids-1,0)
        dt=cam[ids,1]-cam[prev,1]
        bad=(cam[ids,0]-cam[prev,0]!=1)|(dt<50*MS)|(dt>150*MS)
        if cam is front:
            gap=bad
        else:
            gap|=bad
    remove('gap',gap)
    lf=front[i,2]-front[i,1]
    lr=rear[j,2]-rear[j,1]
    remove('late',(lf<0)|(lf>150*MS)|(lr<0)|(lr>150*MS))
    remove('skew',np.abs(front[i,1]-rear[j,1])>=40*MS)
    remove('neighbor',(_nearest(front[i,1],rear[:,1])!=j)|(_nearest(rear[j,1],front[:,1])!=i))
    result=np.column_stack((i[keep],j[keep]))
    require(sum(counts.values())+len(i)+len(result)==len(front)+len(rear),'match accounting')
    return result,{k:v for k,v in counts.items() if v}


def _previous_sum(v,n):
    total=np.r_[0.,np.cumsum(v)]
    return total[n:]-total[:-n]


def _local(sample,due,median,adaptive):
    """Strictly prior rolling median, with an optional causal repeated-lag competitor."""
    if len(sample)<COUNT:
        return
    window=np.lib.stride_tricks.sliding_window_view(sample,COUNT)
    med=np.median(window,axis=1)
    full=np.flatnonzero(due>=COUNT)
    median[full]=med[due[full]-COUNT]
    adaptive[full]=median[full]
    if len(full)<HISTORY:
        return
    # At frame i only indices <due[i] have been read from both cameras.
    # Compare the most recent HISTORY issued forecasts whose targets are also available.
    start=full[0]
    score_at=np.flatnonzero(due>=start+HISTORY)
    if not len(score_at):
        return
    position=due[score_at]-start-HISTORY
    best=.8*_previous_sum(np.abs(median[start:]-sample[start:]),HISTORY)[position]
    for delay in range(3,25):
        err=np.abs(sample[start-delay:-delay]-sample[start:])
        # A lag is invalid if the specified earlier pair was not yet available.
        failures=due[start:]<=np.arange(start-delay,len(sample)-delay)
        error=_previous_sum(err,HISTORY)[position]
        bad=_previous_sum(failures,HISTORY)[position]>0
        use=(~bad)&(error<best-1e-7)&(score_at-delay<due[score_at])
        ix=score_at[use]
        adaptive[ix]=sample[ix-delay]
        best[use]=error[use]


def forecast(seq,origin,ready,sample):
    """Forecast at the earlier camera tick, retaining only completed historical pairs."""
    n=len(seq)
    for col in (seq,origin,ready):
        require(col.shape==(n,) and col.dtype==np.int64 and np.all(np.diff(col)>0),'pair clocks')
    require(sample.shape==(n,) and np.isfinite(sample).all() and np.all(ready>=origin),'pair data')
    output={k:np.full(n,np.nan) for k in ('boot','median31','periodic')}
    edges=np.r_[0,np.flatnonzero(np.diff(seq)!=1)+1,n]
    for lo,hi in zip(edges,edges[1:]):
        if hi-lo>=COUNT:
            after=np.searchsorted(origin,ready[lo+COUNT-1],side='right')
            phase=float(np.median(sample[lo:lo+COUNT]))
            for estimator in output.values():
                estimator[after:]=phase
            break
    for lo,hi in zip(edges,edges[1:]):
        available=np.searchsorted(ready[lo:hi],origin[lo:hi],side='left')
        _local(sample[lo:hi],available,output['median31'][lo:hi],output['periodic'][lo:hi])
    return output


def tick(ns):
    return -np.floor_divide(-ns,20*MS)
