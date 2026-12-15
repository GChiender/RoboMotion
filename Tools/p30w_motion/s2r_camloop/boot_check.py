"""Independent small-prefix forecast audit. Never pass current outcomes to prior_only."""
from bisect import bisect_left
from collections import Counter
from statistics import median
import numpy as np
from .boot import MS,require


def prior_only(start,ready,x,target,seed):
    n=len(x)
    require(target>=n==len(start)==len(ready),'history size')
    if n<31:
        return seed,0
    fallback=median(x[-31:])
    if n<95:
        return fallback,0
    # For each previous decision, reconstruct exactly what had been read at the time.
    available=[bisect_left(ready,t) for t in start[-64:]]
    if min(available)<31:
        return fallback,0
    baseline=sum(abs(v-median(x[i-31:i])) for v,i in zip(x[-64:],available))
    options=[(.8*baseline,0)]
    for k in range(3,25):
        if target-k<n and all(i-k<d for i,d in zip(range(n-64,n),available)):
            error=sum(abs(v-u) for v,u in zip(x[-64:],x[-64-k:-k]))
            options.append((error,k))
    minimum=min(item[0] for item in options)
    k=next(k for e,k in options if e-minimum<1e-7)
    return (x[target-k],k) if k else (fallback,0)


def audit(name,data):
    early=np.minimum(data['front'][:,1],data['rear'][:,1])
    ready=np.maximum(data['front'][:,2],data['rear'][:,2])
    seq=data['seq']
    starts=np.r_[0,np.flatnonzero(np.diff(seq)!=1)+1]
    available=np.searchsorted(ready,early)
    groups=data['groups']
    later=np.flatnonzero(groups['later'])
    cases={'sample':np.unique(np.r_[later[::500],later[-1],starts[groups['later'][starts]]])}
    for label in ('exported','D8-10'):
        if label in groups:
            cases[label]=np.flatnonzero(groups[label])
    rows=[]
    for label,indices in cases.items():
        for target,vals in data['targets'].items():
            pred=data['pred'][target]
            lags=Counter()
            for i in indices:
                lo=max(int(starts[np.searchsorted(starts,i,side='right')-1]),i-125)
                hi=max(lo,int(available[i]))
                require(hi<=i and (lo==hi or ready[hi-1]<early[i]),'future target')
                value,k=prior_only(early[lo:hi],ready[lo:hi],vals[lo:hi],i-lo,pred['boot'][i])
                require(abs(value-pred['periodic'][i])<1e-8,f'causal reference {name} {target} {i}')
                lags[k]+=1
            rows.append(dict(stream=name,group=label,quantity=target,checked=len(indices),
                             prior_only_matches=len(indices),fallback=lags[0],
                             lags='|'.join(f'{k}x{n}' for k,n in sorted(lags.items()) if k)))
    return rows


def exceptions(name,data):
    out=[]
    valid=set(data['seq'].tolist())
    frames=[]
    for r in data['raw']:
        frames.append({row[0]:(i,row) for i,row in enumerate(r) if row[0] not in valid})
    for seq in sorted(set(frames[0])|set(frames[1])):
        rec=dict(stream=name,seq=seq)
        for k,cam,r in zip(('front','rear'),frames,data['raw']):
            i,row=cam.get(seq,(-1,None))
            rec[k+'_lag_ms']=None if i<0 else (int(row[2])-int(row[1]))/MS
            rec[k+'_dt_ms']=None if i<=0 else (int(row[1])-int(r[i-1,1]))/MS
            rec[k+'_jump']=None if i<=0 else int(row[0]-r[i-1,0])
        out.append(rec)
    return out


def missing(stream,front,rear):
    """Only interior sequence gaps count. Do not extrapolate before/after the stream."""
    def absent(a):
        start=np.flatnonzero(np.diff(a[:,0])>1)
        return {n for i in start for n in range(int(a[i,0])+1,int(a[i+1,0]))}
    f,r=absent(front),absent(rear)
    spans=[]
    for j in sorted(f|r):
        camera='both' if j in f&r else 'front' if j in f else 'rear'
        if spans and spans[-1]['camera']==camera and j==spans[-1]['last']+1:
            spans[-1]['last']=j
            spans[-1]['count']+=1
        else:
            spans.append(dict(stream=stream,camera=camera,first=j,last=j,count=1))
    return spans


def rejected_startup(streams):
    """Check why B is excluded. Never feed these cross-epoch diagnostics into forecasts."""
    from .boot import _nearest
    front=streams['video2',2]
    rear=streams['video0',28]
    require(front['boot']==rear['boot'] and front['epoch']!=rear['epoch'],'B identity')
    f,r=front['frames'],rear['frames']
    i=_nearest(f[:,1],r[:,1])
    j=_nearest(r[:,1],f[:,1])
    mutual=(i>=0)&(j[i]==np.arange(len(f)))
    delta=(r[i[mutual],1]-f[mutual,1])/MS
    shift=r[i[mutual],0]-f[mutual,0]
    require(np.all(shift==-9) and min(np.abs(delta))>=40,'B coverage')
    return dict(accepted=0,reason='epoch',diagnostic_only=True,mutual=len(delta),
                min_ms=float(delta.min()),max_ms=float(delta.max()),median_ms=float(np.median(delta)),
                seq_offset=int(shift[0]))
