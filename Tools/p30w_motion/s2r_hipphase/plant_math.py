"""Timestamp handling and matched interventions for local MIT playback."""
import numpy as np
MS=10**6
STEP=MS//2
WINDOW=120*MS

def need(ok,what):
    if not ok:raise ValueError(what)

def seeds(it,jt,mt,on,off):
    need(on<off,'action order')
    for v,limit in ((it,10),(jt,4),(mt,4)):
        need(v.ndim==1 and v.dtype==np.int64 and len(v)>1 and
             0<np.diff(v).min()<=np.diff(v).max()<=limit*MS,'timing')
        need(v[0]<=on and v[-1]>=off,'edges')
    result=[]
    for n in range(on,off,200*MS):
        b=int(it[it.searchsorted(n)])
        if b+WINDOW>=off:break
        i=jt.searchsorted(b,'right')-1
        need(i>=0 and mt[0]<=b-8*MS and 0<=b-jt[i]<=4*MS,'support')
        result.append((int(n),b,int(jt[i])))
    need(len(result)>0,'short')
    return result

ARMS=('record','zero','deep','advance','mu55','mu85','hip0','hip8','wheel55','hips','free')

def arm_tape(arm,b,clock,tx,u,st,s):
    need(arm in ARMS and clock[0]==b and (np.diff(clock)==STEP).all(),'arm')
    delay=np.array([{'hip0':0,'hip8':8}.get(arm,4)*MS]*4+
                   [0]*8+[11*STEP if arm=='wheel55' else 0]*4)
    def tape(t,v):
        need(np.all(np.diff(t)>0) and v.shape==(len(t),16,6) and np.isfinite(v).all(),'series')
        ix=t.searchsorted(clock[:,None]-delay,'right')-1
        need(ix.min()>=0 and t[-1]>=clock[-1],'coverage')
        return t[ix],v[ix,np.arange(16)]
    _,raw=tape(tx,u)
    if arm not in ('hips','free'):return raw
    times,sim=tape(st,s)
    change=(times>=b)&(np.arange(16)<(4 if arm=='hips' else 16))
    return np.where(change[:,:,None],sim,raw)

def directional(bias,directions):
    need(len(bias)==4 and sorted(directions)==[-1,-1,1,1],'two each side')
    bias=[np.asarray(v) for v in bias]
    need(all(len(x) and x.ndim==1 and np.isfinite(x).all() for x in bias),'bias')
    def test(ds):
        return any(all((x*d*k).mean()>=.01 and ((x*d*k)>0).mean()>.6
                       for x,d in zip(bias,ds)) for k in (1,-1))
    return test([1]*4),test(directions)

def sample(t,start,end,grid):
    i=np.flatnonzero((t>start)&(t<end))
    k=grid.searchsorted(t[i],'right')-1
    need(len(i)>0 and k.min()>=0 and np.all(np.diff(grid)==STEP)
         and np.max(t[i]-grid[k])<STEP,'coverage or cadence')
    return i,k

def shifted(it,jt,mt,on,off):
    return seeds(it,jt,mt,on+100*MS,off)
