"""Time and state definitions for short, uncorrected MIT replays."""
import numpy as np
MS=1_000_000
HORIZONS=(20,50,100,200,400,800,1200,1800,2500)
VARIANTS=('zero','rolling','near','hold')

def check_time(t):
    if t.ndim!=1 or t.dtype!=np.int64 or not len(t) or t[0]<=0 or np.any(np.diff(t)<=0):
        raise ValueError('source clock')

def seed(t,on,age):
    check_time(t)
    if not isinstance(on,(int,np.integer)):raise ValueError('integer start')
    i=int(np.searchsorted(t,on))-1
    if i<0 or not 0<on-t[i]<=age:raise ValueError('uncovered seed')
    return i

def coverage(t,on,off,limit):
    j=seed(t,on,limit)
    k=int(t.searchsorted(off))
    if not on<off or k<=j+1 or off-t[k-1]>limit or np.diff(t[j:k]).max()>limit:
        raise ValueError('gap')
    return slice(j+1,k)

def counter(a):
    if a.ndim!=3 or a.shape[1:]!=(16,7) or len(a)<2:return False
    beat=a[:,:,6]
    return bool(np.isfinite(a).all() and np.all((beat>=0)&(beat<200)&(beat==np.floor(beat))) and
                np.all(beat==beat[:,:1]) and np.all(np.diff(beat[:,0])%200==1))

def confirm(x,level):
    flags=np.asarray(x)>level
    ids=np.flatnonzero(flags[2:]&flags[1:-1]&flags[:-2])
    return int(ids[0]+2) if len(ids) else None

def axis_rmse(error):
    if error.ndim!=2 or error.shape[1]!=16 or not len(error) or not np.isfinite(error).all():
        raise ValueError('invalid error array')
    return np.sqrt((error**2).mean(axis=0))

def inverse(v,g,variant):
    if v.shape!=(4,3) or g.shape!=(4,) or not np.isfinite(v).all() or not np.isfinite(g).all() or abs(min(g))>1e-8:
        raise ValueError('support geometry')
    if variant=='zero':return np.zeros(3)
    if variant=='rolling':return np.r_[-v[:,:2].mean(axis=0),0.]
    if variant=='near':return -v[g<=.003].mean(axis=0)
    raise ValueError('unknown velocity assumption')

def multiply(a,b):
    """Hamilton product in xyzw order. Normalize only the supplied unit quaternions."""
    def checked(x):
        norm=np.linalg.norm(x,axis=-1,keepdims=True)
        if x.shape[-1]!=4 or not (abs(norm-1)<.01).all():raise ValueError('quaternion')
        return x/norm
    a,b=checked(a),checked(b)
    xyz=a[...,3:]*b[...,:3]+b[...,3:]*a[...,:3]+np.cross(a[...,:3],b[...,:3])
    w=a[...,3:]*b[...,3:]-(a[...,:3]*b[...,:3]).sum(axis=-1,keepdims=True)
    return np.concatenate([xyz,w],axis=-1)
