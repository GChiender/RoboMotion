"""Only local geometric matching. No physical state, event labels or run identities."""
import numpy as np
from s2r_foresight.localize import latest,unit

class Reject(ValueError):
    pass

def select(pairs,deadline):
    try:end=latest(pairs,deadline)
    except ValueError as e:raise Reject('delivery') from e
    rows=pairs[(pairs[:,0]>end-5)&(pairs[:,0]<=end)&(pairs[:,3]<=deadline)]
    if (rows.shape!=(10,6) or not np.isfinite(rows).all() or not np.array_equal(rows[:,1],np.tile([0,1],5))
            or not np.array_equal(rows[:,0],np.repeat(np.arange(end-4,end+1),2))):
        raise Reject('sequence')
    f,r=rows[::2],rows[1::2]
    if (np.any(r[:,4]!=0) or np.any(rows[:,5]!=1)):raise Reject('invalid')
    if (np.any(np.diff(r[:,2])!=100) or np.any(r[:,2]+4!=f[:,2])
        or np.any(r[:,3]!=f[:,3]) or np.any(np.diff(r[:,3])<=0)
        or np.any(rows[:,2]>rows[:,3]) or deadline-r[-1,2]>200):
        raise Reject('clock')
    return r

def target(images):
    if len(images)!=5:raise Reject('frames')
    if len({im.tobytes() for im in images})<5:raise Reject('duplicate')
    if any(np.asarray(im).shape!=(54,96,3) or np.max(np.std(im,axis=(0,1)))<2 for im in images):raise Reject("texture")
    try:t=np.stack([unit(im) for im in images])
    except ValueError as e:raise Reject('texture') from e
    if np.min(t@t.T)<.99:raise Reject('motion')
    return t

BOUNDS=np.array([100.,100.,5.,20.,2.,2.])
SCALE=np.array([12.,12.,.40,9.,.4,.4])

def distant(a,b):
    return np.hypot(a[0]-b[0],a[1]-b[1])>=20 or abs(a[2]-b[2])>=.5


def polish(vector,u,seed,exclude=None):
    """Joint perturbation of x,y and height (mm), yaw,pitch,roll (degrees).

    Solve the local damped first-order problem, then keep only actual
    improvements on the discrete renderer. No analytic gradients assumed.
    """
    x=np.array(seed,dtype=float)
    if np.any(abs(x)>BOUNDS) or (exclude is not None and not distant(x,exclude)):
        raise ValueError('start')
    fx=vector(x)
    for level in (.7,.4,.25,.15,.09,.05):
        offsets=np.diag(SCALE*level)
        candidates=np.clip(x+np.vstack([offsets,-offsets]),-BOUNDS,BOUNDS)
        values=np.stack([vector(v) for v in candidates])
        jac=(values[:6]-values[6:])/(2*level)
        gram=jac@jac.T
        delta=np.linalg.solve(gram+np.eye(6)*(np.trace(gram)*.003+1.e-10),jac@(u-fx))
        step=SCALE*np.clip(delta,-2*level,2*level)
        proposed=np.clip(x+np.array([1.,.5,2.])[:,None]*step,-BOUNDS,BOUNDS)
        for d,v in zip(np.vstack([candidates,proposed]),[*values,*[vector(s) for s in proposed]]):
            if exclude is not None and not distant(d,exclude):continue
            if float(v@u)>float(fx@u)+1.e-12:x,fx=d,v
    return x


def verdict(d,other,evals,relation):
    if not distant(d,other):return 'unresolved'
    if not np.isfinite([evals,relation]).all() or np.min(evals)<.98:return 'weak'
    if np.any(abs(np.asarray(d))>=BOUNDS):return 'edge'
    if np.min(relation)<=0:return 'unstable'
    if np.mean(relation)<.005:return 'ambiguous'
    return 'fit'
