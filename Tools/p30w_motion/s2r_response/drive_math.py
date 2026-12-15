"""Drive-report observation tests. All quantities are recorded on the controller clock."""
import numpy as np

MS=1_000_000
LEG=np.arange(16)%4!=3
AXES={'leg':LEG,'wheel':~LEG}
RATIO=np.where(LEG,1.,.5)

def require(ok,message):
    if not ok:raise ValueError(message)

def rms(x):return float(np.sqrt(np.mean(x*x)))

def fit(p,z,e,w=None):
    arrays=[p,z] if w is None else [p,z,w]
    require(len(e)>0 and np.isfinite(e).all() and all(a.shape==e.shape and np.isfinite(a).all()
              for a in arrays),'missing samples')
    x=np.column_stack([a.ravel() for a in arrays])
    beta,_,rank,_=np.linalg.lstsq(x,e.ravel(),rcond=None)
    require(rank==len(arrays),'unidentified')
    return tuple(float(i) for i in beta)

def clock(t):
    require(t.ndim==1 and t.dtype.kind=='i' and len(t)>1 and np.all((np.diff(t)>0)&(np.diff(t)<=4*MS)),'gap')

def index(t,ts,lag):
    clock(t)
    require(0<=lag and ts.ndim==1 and ts.dtype.kind=='i' and len(ts)>0 and np.all(np.diff(ts)>0),'age')
    i=t.searchsorted(ts-lag,'right')-1
    require(min(i)>=0 and np.max(ts-lag-t[i])<=4*MS,'unsupported')
    return i

def components(u,q,v,previous):
    pos,vel,ff,kp,kd,bound=np.moveaxis(u[...,:6],-1,0)
    return np.clip(kp*(pos-q)+kd*(vel-v)+ff,-bound,bound),-kd*(v-previous)

def still(t,v):
    clock(t)
    quiet=(abs(v[:,LEG])<=.05).all(1)&(abs(v[:,~LEG])<=.03).all(1)
    start=t.searchsorted(t-100*MS)
    count=np.r_[0,np.cumsum(~quiet)]
    return (t>=t[0]+100*MS)&(count[1:]==count[start])

def phase(t,kd,quiet):
    require(kd.shape==(len(t),4) and np.isin(kd,[3.,5.]).all() and (kd==kd[:,:1]).all(),'regime')
    active=kd[:,0]==3.
    change=t[1:][np.diff(active)]
    around=np.zeros(len(t),bool)
    for moment in change:around|=(t>=moment-100*MS)&(t<moment+400*MS)
    groups=dict(walk=active&~around,switch=around,still=quiet&~active&~around,
                rest=~quiet&~active&~around)
    require((sum(x.astype(int) for x in groups.values())==1).all(),'assignment')
    return groups

def holds(fields):
    same=np.all(fields[1:]==fields[:-1],axis=-1)
    ticks=np.arange(len(fields))[:,None]
    starts=np.maximum.accumulate(np.where(np.vstack((np.zeros(fields.shape[1],bool),same)),0,ticks),axis=0)
    return np.minimum(7,ticks-starts+1)
