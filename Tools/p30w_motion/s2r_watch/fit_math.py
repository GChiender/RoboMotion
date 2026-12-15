import numpy as np
from s2r_blind.rear_state import require

def normal(xy):
    a=np.asarray(xy,float)
    require(a.shape==(4,2) and np.isfinite(a).all(),'four wheels')
    X=np.c_[np.ones(4),a]
    u,s,_=np.linalg.svd(X,full_matrices=True)
    v=u[:,3]
    require(s[-1]>s[0]*1.e-10 and abs(v[0])>1.e-10,'singular support')
    return v*np.sign(v[0])/np.abs(v).sum()

def identify(x,y):
    a=np.asarray(x,float);z=np.asarray(y,float)
    require(a.ndim==2 and len(a)>=a.shape[1]>=2 and z.shape==(len(a),)
            and np.isfinite(a).all() and np.isfinite(z).all(),'design')
    norms=np.linalg.norm(a,axis=0)
    unit=a/np.where(norms>0,norms,1.)
    s=np.linalg.svd(unit,compute_uv=False)
    rank=np.linalg.matrix_rank(unit)
    cs=np.clip(unit[:,0]@unit[:,1],-1.,1.)
    solve=rank==a.shape[1]
    beta=np.linalg.lstsq(unit,z,rcond=None)[0]/np.where(norms>0,norms,1.)
    return dict(rank=int(rank),condition=s[0]/s[-1] if solve else None,
            angle_deg=np.rad2deg(np.arccos(cs)),coef=beta.tolist() if solve else None,
            small=s[-1],large=s[0],fit_rms=np.mean((z-a@beta)**2)**.5)
