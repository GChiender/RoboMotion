"""Causal selection by board send times. Integer nanoseconds only."""
import numpy as np
from .source import require
STEP=500000
def past(t,query,skip,limit):
    if (t.dtype.kind!='i' or query.dtype.kind!='i' or min(len(t),len(query))==0 or
        np.any(np.diff(t)<=0) or np.any(np.diff(query)<=0) or skip not in (0,1)):
        raise ValueError('bad time')
    i=t.searchsorted(query)-1-skip
    if i.min()<0 or (query-t[i]).max()>limit:raise ValueError('history gap')
    return i

def ages(t,query,skip,limit):
    i=past(t,query,skip,limit)
    n=int(np.floor(np.median(query-t[i])/STEP+.5))
    require(1<=n<20,'clock not supported')
    return n

def mix(src,actual,mask):
    if not 0<=mask<16 or src.shape!=actual.shape or src.shape!=(16,) or not np.isfinite(actual).all():
        raise ValueError('mask, dimension or state')
    x=src.copy()
    if mask&1:x[:4]=actual[:4]
    if mask&2:x[4:12]=actual[4:12]
    if mask&4:x[12:]=actual[12:]
    return x

def calibrate(r,first):
    times=first-np.arange(100,0,-1)*20*STEP
    limits=[6_000_000,16_000_000]
    out=[]
    for k,(key,gap) in enumerate([('send_ns',4_000_000),('raw_imu_send_ns',10_000_000)]):
        clock=r[key]
        pre=clock[(clock<first)&(clock>=times[0]-20_000_000)]
        require(len(pre)>90 and np.diff(pre).max()<=gap,'prefix gap')
        out.append(ages(pre,times,k,limits[k]))
    return tuple(out)

def observe(r,order,qtime):
    jt=r['send_ns'];it=r['raw_imu_send_ns'];mt=r['raw_target_send_ns']
    j=past(jt,qtime,0,4_000_000)
    k=past(it,qtime,1,16_000_000)
    # Previous policy output lies before the latest board tick, even when jitter makes it arrive just before this tick.
    u=past(mt,qtime-4_000_000,0,4_000_000)
    raw=r['raw_imu'][k]
    n=np.linalg.norm(raw[:,6:10],axis=1,keepdims=True)
    require(np.max(abs(n-1))<.02,'quat')
    a,b,c,d=(raw[:,6:10]/n).T
    down=-np.column_stack((2*(a*c-b*d),2*(b*c+a*d),1-2*(a*a+b*b)))
    return (raw[:,3:6],down,r['q'][j][:,order],r['dq'][j][:,order],r['raw_target'][u][:,order,:6],
               jt[j],it[k],mt[u])
