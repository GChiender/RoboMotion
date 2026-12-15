"""Native-clock event selection and interval comparisons for historical analysis."""
import numpy as np
from s2r_hipphase.gait_math import pairs
MS=10**6

def clock(t,gap):
    if (t.ndim!=1 or t.dtype!=np.int64 or len(t)<2 or not np.all((np.diff(t)>0)&(np.diff(t)<=gap))):
        raise ValueError('clock, cadence')

def transition(t,m,on,off):
    clock(t,4*MS)
    if (m.shape!=(len(t),16,6) or not np.isfinite(m).all() or not t[0]<on<off<=t[-1]):
        raise ValueError('invalid span')
    kd=m[:,12:,4]
    if not np.array_equal(kd,kd[:,:1].repeat(4,axis=1)):raise ValueError('wheel mode disagreement')
    i,j=t.searchsorted([on,off])
    k=np.flatnonzero(kd[i:j,0]!=5)
    if not len(k) or not np.all(kd[i+k[0]:j,0]==3) or kd[i+k[0]-1,0]!=5:
        raise ValueError('missing or ambiguous walk edge')
    return int(i+k[0])

def first(t,d,limit,gap):
    clock(t,gap)
    if d.shape!=t.shape or not np.isfinite(d).all() or not np.isfinite(limit) or limit<=0:
        raise ValueError('signal')
    sign=np.where(abs(d)>limit,np.sign(d),0)
    start=np.r_[0,np.flatnonzero(np.diff(sign))+1]
    stop=np.r_[start[1:]-1,len(t)-1]
    valid=start[(sign[start]!=0)&(t[stop]-t[start]>=40*MS)]
    return int(t[valid[0]]) if len(valid) else None

def compare(a,b):
    if not all(x['status']=='estimated' and x['channel']=='dq' for x in [a,b]):return None
    if a['command_effort_change_nm_at_baseline']*b['command_effort_change_nm_at_baseline']<=0:return None
    l,r=a['interval_ms'];j,k=b['interval_ms']
    if not (np.isfinite([l,r,j,k]).all() and 0<=l<=r and 0<=j<=k):raise ValueError('time limits')
    return k-r,j-r,k-l,bool(-4<=j-r and k-l<=4)

def relative(a,b):
    if pairs(a,b)[0]!='ok' or np.max(abs(b-a))>150:return None
    return b-a
def frozen(u,t,k,axis):
    if not (u.shape==(len(t),16,6) and np.all(np.diff(t)>0) and 0<=axis<16 and t[0]<k<=t[-1]):
        raise ValueError('extrapolated freeze')
    ix=t.searchsorted(k)
    out=u.copy()
    out[ix:,axis]=u[ix-1,axis]
    return out

def decision(y):
    if y is None:return 'unpaired'
    if y[-1]:return 'within'
    return 'outside' if y[1]>4 or y[2]<-4 else 'uncertain'

def preceding(t,d,level,at):
    clock(t,21*MS)
    i=t.searchsorted(at)
    if not 0<i<len(t) or d.shape!=t.shape or not np.isfinite(d).all():raise ValueError('support')
    if abs(d[i])<=level:return None
    sign=1 if d[i]>0 else -1
    good=(sign*d)>level
    lo=hi=i
    while lo and good[lo-1]:lo-=1
    while hi+1<len(t) and good[hi+1]:hi+=1
    return int(t[lo]) if t[hi]-t[lo]>=40*MS else None

def crossing(ms,d):
    if (not np.array_equal(ms,np.arange(-100,101,5)) or d.shape!=ms.shape
          or not np.isfinite(d).all()):raise ValueError('support')
    y=np.convolve(d,np.ones(11),'valid')
    times=ms[6:-5]
    hits=times[(abs(times)<=55)&(y[1:]>=0)&(y[:-1]<0)]
    return len(hits),int(hits[0]) if len(hits)==1 else None

def shift_wheels(g,u,mt,m,lag):
    clock(g,MS//2)
    clock(mt,4*MS)
    if (not isinstance(lag,int) or lag<0 or g[0]-lag<mt[0] or g[-1]-lag>mt[-1] or
        m.shape!=(len(mt),16,6) or u.shape!=(len(g),16,6)):
        raise ValueError('lag, coverage, dimensions')
    out=u.copy()
    out[:,12:]=m[mt.searchsorted(g-lag,'right')-1,12:]
    return out
