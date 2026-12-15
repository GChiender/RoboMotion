"""Independent 20 ms diagnostic branches. Never used as a controller."""
import math
import numpy as np

FACTORS=('position','velocity','attitude_rate','wheel')
HEIGHTS=('lowest','fixed')
MODES=('m57','a54')
STEP=500_000
NS=1_000_000
START=np.arange(20,200,20)*NS
LABELS=('FL','FR','RL','RR','wx','wy','wz')

def require(ok,why):
    if not ok:raise ValueError(why)

def gains(losses):
    """Average marginal MSE reduction across 4! replacement orders."""
    a=np.asarray(losses,float)
    require(a.shape==(16,) and np.isfinite(a).all() and min(a)>=0,'16 finite MSE')
    out=[]
    for bit in (1,2,4,8):
        out.append(sum((a[k]-a[k|bit])/(4*math.comb(3,k.bit_count())) for k in range(16) if not k&bit))
    require(math.isclose(sum(out),a[0]-a[-1],abs_tol=1e-12,rel_tol=1e-10),'closure')
    return np.array(out)

def sample(t,x,at,bound):
    t=np.asarray(t);x=np.asarray(x)
    require(t.ndim==1 and len(t)>1 and len(t)==len(x) and t[0]<=at<=t[-1]
            and np.all((np.diff(t)>0)&(np.diff(t)<=bound)) and np.isfinite(x).all(),'time support')
    i=max(t.searchsorted(at)-1,0)
    return x[i]+(x[i+1]-x[i])*((at-t[i])/(t[i+1]-t[i]))

def replace(mask,q,v,imu,obs):
    """Inputs in canonical order, root followed by motor fields in policy order."""
    require(mask in range(16) and q.shape==(23,) and v.shape==(22,) and imu.shape==(7,)
            and obs.shape==(16,2),'state layout')
    a,b=q.copy(),v.copy()
    if mask&1:a[7:19]=obs[:12,0]
    if mask&2:b[6:18]=obs[:12,1]
    if mask&4:a[3:7],b[3:6]=imu[:4],imu[4:]
    if mask&8:b[18:]=obs[12:,1]
    return a,b

def orientation(q):
    a=np.asarray(q,float).copy()
    require(a.ndim==2 and a.shape[1]==4 and (np.abs(np.linalg.norm(a,axis=1)-1)<.01).all(),'orientation')
    for j in range(1,len(a)):
        if a[j]@a[j-1]<0:a[j]*=-1
    return a
