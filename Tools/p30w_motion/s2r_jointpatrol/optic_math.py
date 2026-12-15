"""Paired bearing analysis. Arrays use body (forward, left, up), rotation in degrees."""
import numpy as np

GRID=np.arange(-20,41)
DELTA=np.arange(-20,21)


def fit(a,b,move=True):
    """Robust angular increment with optional shared translation / range term.

    If d=b-a and m=(a+b)/2, solve d=m cross k - P(m) t.
    Pure rotation uses the exact half-angle tangent k. Translation is first-order.
    """
    if len(a)!=2 or len(b)!=2:raise ValueError('pair')
    limits=[]
    for old,new in zip(a,b):
        if len(old)<8 or old.shape!=new.shape or old.ndim!=2 or old.shape[1]!=3:
            raise ValueError('few')
        for u in (old,new):
            if not np.isfinite(u).all() or np.max(abs(np.linalg.norm(u,axis=1)-1))>1e-6:
                raise ValueError('rays')
        limits.append(len(old))
    m=(np.vstack(a)+np.vstack(b))*.5
    d=np.vstack(b)-np.vstack(a)
    size=np.linalg.norm(m,axis=1)
    if np.min(size)<.5:raise ValueError('opposite')
    X=np.cross(m[:,None,:],np.eye(3)).transpose(0,2,1)
    if move:
        q=m/size[:,None]
        P=np.eye(3)-q[:,:,None]*q[:,None,:]
        X=np.concatenate([X,-P],axis=2)
    weight=np.ones(len(m))
    split=limits[0]
    for _ in range(5):
        for seg in (slice(None,split),slice(split,None)):
            weight[seg]/=weight[seg].sum()
        J=X.reshape(-1,X.shape[2])
        L=(X*weight[:,None,None]).reshape(-1,X.shape[2]).T
        A=L@J
        cond=np.linalg.cond(A)
        if cond>1.e4:raise ValueError('degenerate')
        k=np.linalg.solve(A,L@d.ravel())
        res=np.linalg.norm(d-(J@k).reshape(-1,3),axis=1)
        weight=1/(1+(res/max(.002,1.5*np.median(res)))**2)
    v=k[:3]
    mag=np.linalg.norm(v)
    if mag>0:v=v*(2*np.arctan(mag/2)/mag)
    return np.degrees(v),k[3:] if move else np.zeros(3),float(cond),float(np.median(res))



def profile(errors):
    """Root mean square at common phase; profile at rear-minus-front shift."""
    if (errors.shape!=(2,len(GRID)) or not np.isfinite(errors).all() or errors.min()<0):
        raise ValueError('phase losses')
    joint=errors.mean(0)
    diff=np.empty(len(DELTA))
    for j,k in enumerate(DELTA):
        start=max(0,-k)
        stop=min(len(GRID),len(GRID)-k)
        diff[j]=(errors[0,start+k:stop+k]+errors[1,start:stop]).min()*.5
    return np.sqrt(joint),np.sqrt(diff)


def best(errors):
    joint,diff=profile(errors)
    return int(GRID[np.argmin(joint)]),int(DELTA[np.argmin(diff)])


def resample(errors,blocks,seed=311):
    """Resample paired blocks, preserving their lengths and all within-block pairing."""
    if errors.shape!=(len(blocks),2,len(GRID)) or not np.isfinite(errors).all():
        raise ValueError('resampling')
    keys,groups=np.unique(blocks,return_inverse=True)
    if len(keys)<3:return dict(blocks=len(keys),common=None,diff=None)
    rng=np.random.default_rng(seed)
    weights=rng.multinomial(len(keys),np.ones(len(keys))/len(keys),size=1000)
    byblock=np.stack([errors[groups==k].sum(0) for k in range(len(keys))])
    losses=np.einsum('bg,gij->bij',weights,byblock)
    # The constant count denominator does not affect each resampled minimizer.
    common=GRID[np.argmin(losses.mean(1),axis=1)]
    curves=[]
    for k in DELTA:
        start=max(0,-k)
        stop=min(len(GRID),len(GRID)-k)
        curves.append((losses[:,0,start+k:stop+k]+losses[:,1,start:stop]).min(1))
    diff=DELTA[np.argmin(np.stack(curves,axis=1),axis=1)]
    def limits(x):return np.percentile(x,[2.5,50,97.5],method='nearest').tolist()
    return dict(blocks=len(keys),common=limits(common),diff=limits(diff))


def reason(near,points,uncertainty):
    if not np.isfinite(near).all() or np.max(abs(np.asarray(near)))>10.0:return 'offset'
    if np.min(points)<8:return 'tracks'
    if not np.isfinite(uncertainty).all():return 'history'
    return 'ok'


def gain(baseline,candidate,blocks,seed=311):
    """Paired RMSE reduction. Keep unequal block lengths when resampling."""
    keys,groups=np.unique(blocks,return_inverse=True)
    n=len(keys)
    if (baseline.shape!=(len(blocks),) or candidate.shape!=baseline.shape or n<3
            or not np.isfinite([baseline,candidate]).all()):
        raise ValueError('paired gain')
    sums=np.stack([[np.sum(baseline[groups==k]**2),np.sum(candidate[groups==k]**2),
                    np.sum(groups==k)] for k in range(n)])
    def diff(cost):
        return np.sqrt(cost[:,0]/cost[:,2])-np.sqrt(cost[:,1]/cost[:,2])
    rng=np.random.default_rng(seed)
    counts=rng.multinomial(n,np.ones(n)/n,size=1000)
    samples=diff(counts@sums)
    omitted=diff(sums.sum(0)-sums)
    return dict(blocks=n,observed=float(diff(sums.sum(0,keepdims=True))[0]),
                resampled=np.percentile(samples,[2.5,50,97.5],method='nearest').tolist(),
                positive=int((samples>0).sum()),drop_one=[float(omitted.min()),float(omitted.max())])
