"""Causal contact inversion for the offline P30W hold diagnostics."""
import numpy as np

MS=1000000

def check(test,name):
    if not test: raise ValueError(name)

def window(imu,joint,mit,seed,delay):
    check(all(t.ndim==1 and t.dtype==np.int64 and len(t) and t[0]>0 and np.all(np.diff(t)>0)
              for t in (imu,joint,mit)) and isinstance(seed,(int,np.integer)) and delay.shape==(16,)
           and delay.dtype==np.int64 and np.min(delay)>=0,'board clocks')
    frame=imu.searchsorted(seed)
    check(4<=frame<len(imu) and imu[frame]==seed,'seed not measured')
    ii=np.arange(frame-4,frame+1)
    jj=joint.searchsorted(imu[ii],'right')-1
    check(jj[0]>=0 and np.all(np.diff(jj)>0) and max(imu[ii]-joint[jj])<=4*MS,'joint bracket')
    ask=joint[jj,None]-delay
    kk=mit.searchsorted(ask,'right')-1
    check(kk.min()>=0 and (ask-mit[kk]).max()<=4*MS,'MIT bracket')
    for clock,indices,bound in [(imu,ii,10),(joint,jj,4),(mit,kk,4)]:
        test=np.diff(clock[indices.min():indices.max()+1])
        check(test.size and test.max()<=bound*MS,'sensor gap')
    return ii,jj,kk

def _project(f,mu):
    f=f.reshape(4,3)
    r=np.sqrt(f[:,0]**2+f[:,1]**2)
    z=f[:,2]
    z0=np.where(r<=mu*z,z,np.maximum(0,(mu*r+z)/(1+mu*mu)))
    out=f.copy()
    out[:,:2]*=np.minimum(1.,mu*z0/np.maximum(r,1.e-30))[:,None]
    out[:,2]=z0
    return out

def projection(f,mu):
    f=np.asarray(f,dtype=float)
    check(f.shape==(4,3) and np.isfinite(f).all() and 0<mu<np.inf,'cone')
    return _project(f,mu)

def invert(j,rhs,mu):
    """Constrained contact force matching. Strongly convex projected Nesterov iteration."""
    check(j.shape==(4,3,22) and rhs.shape==(22,) and 0<mu<np.inf and
          np.isfinite(j).all() and np.isfinite(rhs).all(),'wrench')
    weighted=np.r_[np.full(3,.108),np.ones(19)]
    a=j.reshape(12,22).T*weighted[:,None]
    b=rhs*weighted
    h=a.T@a
    eig=np.linalg.eigvalsh(h)
    check(eig[0]>eig[-1]*1.e-8,'rank')
    L=eig[-1]
    ratio=np.sqrt(eig[0]/L)
    beta=(1-ratio)/(1+ratio)
    v=a.T@b
    x=_project(np.linalg.solve(h,v),mu).ravel()
    y=x
    def prox(z):return _project(z-(h@z-v)/L,mu).ravel()
    for i in range(4000):
        trial=prox(y)
        if i%16==0 and np.linalg.norm(trial-prox(trial),np.inf)<1.e-8:
            return trial.reshape(4,3)
        y=trial+beta*(trial-x)
        x=trial
    raise ValueError('inverse solution not converged')

def speed(t,az,vz,weights):
    """Solve weighted vertical no-penetration velocities in the terminal time frame."""
    check(t.shape==(5,) and t.dtype==np.int64 and np.all(np.diff(t)>0) and max(np.diff(t))<=10*MS
          and az.shape==(5,) and vz.shape==weights.shape==(5,4) and
          all(np.isfinite(x).all() for x in (az,vz,weights)) and weights.min()>=0 and weights.sum()>0,'velocity inputs')
    h=np.diff(t)*.5e-9
    dv=h*(az[1:]+az[:-1])
    future=np.r_[np.cumsum(dv[::-1])[::-1],0.]
    w=weights*(np.r_[h,0.]+np.r_[0.,h])[:,None]
    return float(np.sum(w*(future[:,None]-vz))/w.sum())
