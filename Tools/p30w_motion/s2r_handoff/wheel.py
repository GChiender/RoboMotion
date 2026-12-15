"""Integrated velocity / encoder consistency and causal sensor models."""
import numpy as np
from s2r_settle.pair import integ,eligible
from s2r_rgb.inputs import require
MS=1000000
STEP=500000
OFFSETS=np.arange(-24,25)/8
WIDTHS=(2,5,10,20)
SCALE=25/65536

def valid(q,n):return eligible(q,n)
def curve(t,q,v,n):
    require(len(t)==len(q) and q.shape==v.shape and np.all(np.diff(t)>0),'clock')
    valid_rows=valid(q,n)
    valid_rows&=((t[:-n]-t[0]>=.003)&(t[-1]-t[n:]>=.003))[:,None]
    dt=(t[n:]-t[:-n])[:,None]
    y=(q[n:]-q[:-n])/dt
    out=np.zeros((len(OFFSETS),q.shape[1]))
    if valid_rows.any():
        for i,a in enumerate(OFFSETS):
            z=integ(t,v,np.clip(t+.001*a,t[0],t[-1]))
            e=(z[n:]-z[:-n])/dt-y
            out[i]=np.sqrt(np.sum(np.where(valid_rows,e,0)**2,axis=0)/np.maximum(1,valid_rows.sum(0)))
    out[:,~valid_rows.any(0)]=np.nan
    return valid_rows,out


TAPS=('raw','phase','avg','wide')
MODELS=('SR9','delay','fit1')
KINDS=(0,1,3)

def observe(v,j,mode,lag):
    require(mode in TAPS and 0<=lag<=4 and 0<=j<len(v),'tap')
    if mode=='raw':return v[j]
    if mode=='phase':return v[max(0,j-lag)]
    n=16 if mode=='wide' else 2*lag
    if not n:return v[j]
    left=max(0,j-n)
    return ((v[left]+v[j])*.5+v[left+1:j].sum(axis=0)+max(n-j,0)*v[0])/n

def forecast_age(t,at):
    require(len(t)>=50 and t[-1]<at and at-t[-1]<=4*MS and np.diff(t[-50:]).max()<=4*MS,'clock age')
    age=at-t[-50:]-2*MS*np.arange(49,-1,-1)
    return int(np.clip(np.round(np.median(age)/STEP),0,4))

def choose(label,items):
    require(label=='D1','development only')
    costs={}
    for n,col,count,score in items:
        if n!=10 or count<100:continue
        costs.setdefault(col,[]).append((count,score))
    require(len(costs)==4,'insufficient D1')
    mse=np.mean([np.average([v*v for _,v in entries],axis=0,weights=[n for n,_ in entries])
                for entries in costs.values()],axis=0)
    k=int(mse.argmin())
    lag=float(OFFSETS[k])
    return lag,int(np.clip(np.floor(2*lag+.5),0,4)),mse**.5

def curve_entries(head,count,y):
    if not count:return [dict(**head,lag_ms=None,rmse=None)]
    return [dict(**head,lag_ms=offset,rmse=score) for offset,score in zip(OFFSETS,y)]
