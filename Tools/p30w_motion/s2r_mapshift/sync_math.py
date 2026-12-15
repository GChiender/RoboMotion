"""Relative body-axis angular increments on device timestamps. No pose inference."""
import numpy as np
GRID=np.arange(-20,41,dtype=np.int64)
M=1000000
def quality(a,b):
    if a['boot']!=b['boot']:return 'boot'
    if max(a['unc'],b['unc'])>M:return 'unc'
    if b['seq']!=a['seq']+1:return 'seq'
    if not 90*M<=b['t']-a['t']<=110*M:return 'span'
    return 'ok'

def gaps(t,h,start,end):
    i=t.searchsorted(start-20*M,'right')-1
    j=t.searchsorted(end+40*M)
    if i<0 or j>=len(t):return 'outside',False
    dt=np.diff(t[i:j+1]);dh=np.diff(h[i:j+1])
    if np.any((dt<=0)|(dt>10*M)):return 'imu',False
    return 'ok',bool(np.any((dh<=0)|(dh>20*M)))

def integral(t,w,a,b):
    if (len(t)<2 or not np.all(np.diff(t)>0) or np.any(a<t[0]) or
        np.any(b>t[-1]) or np.any(a>=b)):raise ValueError('bad window')
    # Keep int64 to segment subtraction for unix epoch stamps.
    dt=np.diff(t)/1e9
    cum=np.vstack([np.zeros(3),np.cumsum((w[:-1]+w[1:])*.5*dt[:,None],axis=0)])
    slope=np.diff(w,axis=0)/dt[:,None]
    def at(u):
        j=np.clip(t.searchsorted(u,'right')-1,0,len(t)-2)
        d=((u-t[j])/1e9)[...,None]
        return cum[j]+d*(w[j]+.5*slope[j]*d)
    return at(b)-at(a)

def runs(ids,limit=None):
    result=[]
    for i,(e,a,b) in enumerate(ids):
        if not i or ids[i-1]!=(e,a-1,b-1) or (limit and len(result[-1])>=limit):
            result.append([])
        result[-1].append(i)
    return result

def choose(loss):
    if not np.isfinite(loss).all() or np.ptp(loss)<1e-12:return None
    return int(GRID[np.argmin(loss)])

def match(a,b,limit):
    # One-to-one mutual nearest, no array-index pairing through losses.
    s,t=map(np.asarray,(a,b))
    if not len(s) or not len(t):return []
    def nearest(x,y):
        i=y.searchsorted(x).clip(0,len(y)-1)
        j=np.maximum(0,i-1)
        return np.where(abs(y[j]-x)<=abs(y[i]-x),j,i)
    j=nearest(s,t);k=nearest(t,s)
    return [(int(i),int(j[i])) for i in np.flatnonzero((abs(s-t[j])<=limit)&(k[j]==np.arange(len(s))))]
