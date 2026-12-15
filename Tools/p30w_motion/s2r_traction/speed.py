"""Causal velocity hypotheses, no contact truth or future states."""
import numpy as np
import mujoco as mj
from s2r_rgb.inputs import require, MS
from s2r_rgb import contact as geom

TAU=(.02,.05,.10,.20,.50)
W=[3,7,11,15]


def rotate(q):
    norm=np.linalg.norm(q,axis=1,keepdims=True)
    require((norm>1e-8).all(),'invalid quaternion')
    x,y,z,w=(q/norm).T
    return np.stack([np.c_[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     np.c_[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     np.c_[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]],axis=1)


def causal(t,rx,clock,arrival):
    require((np.diff(t)>0).all() and (np.diff(rx)>=0).all() and (np.diff(clock)>0).all()
            and (np.diff(arrival)>=0).all(),'unordered packet')
    j=np.minimum(t.searchsorted(clock,'right'),rx.searchsorted(arrival,'right'))-1
    require((j>=0).all(),'missing past packet')
    return j


def integral(t,a,tau,averaged=False):
    """Integrate specific acceleration after subtracting gravity. No terminal correction."""
    dt=np.diff(t)*1e-9
    require(len(t)>1 and np.isfinite(a).all() and a.shape==(len(t),3)
            and (dt>0).all() and dt.max()<=.01001,'non-finite or missing IMU')
    sample=a[1:] if averaged else (a[1:]+a[:-1])*.5
    out=np.zeros_like(a,dtype=float)
    if tau is None:
        out[1:]=np.cumsum(sample*dt[:,None],axis=0)
    else:
        require(tau>0,'decay')
        beta=np.exp(-dt/tau)
        for i,k in enumerate(beta):
            out[i+1]=out[i]*k+tau*(1-k)*sample[i]
    return out


def anchor(t,imu,clock,state,a):
    """Most recent contiguous 600 ms quiet interval ending at least 100 ms before action."""
    for finish in range(int(a)-100*MS,int(max(clock[0],t[0]))+600*MS-1,-100*MS):
        start=finish-600*MS
        j=slice(*t.searchsorted([start,finish]))
        k=slice(*clock.searchsorted([start,finish]))
        i,q=imu[j],state[k]
        if (len(i)>=117 and len(q)>=295 and np.diff(t[j]).max()<=10*MS and
            np.diff(clock[k]).max()<=4*MS and (q[:,:,5]==4096).all() and not q[:,:,6].any()
            and np.max(np.abs(q[:,:,1]))<.05 and np.max(np.linalg.norm(i[:,3:6],axis=1))<.03
            and 9.5<np.linalg.norm(i[:,:3].mean(0))<10.1):
            return finish
    raise ValueError('no quiet prefix')


def bound(p,r,mask):
    """At least one wheel of any feasible pair must slide by half the relative gap."""
    ix=np.where(mask)[0]
    if len(ix)<2:
        return float('nan')
    d=p[ix,:2]
    gap=np.linalg.norm(d[:,None]-d[None,:],axis=-1)-r[ix,None]-r[ix][None,:]
    return max(0.,float(gap.max())/2.)


def wheel_observer(model,q,dq,orientation,omega):
    """Position and angular rate in body, tangential velocities in the world at zero translation."""
    n=len(q)
    d=mj.MjData(model)
    ids=geom.ids(model)
    g=list(ids)
    qi=[model.joint(nm).qposadr[0] for nm in geom.NAMES]
    vi=[model.joint(nm).dofadr[0] for nm in geom.NAMES]
    root=model.body('base_link').id
    J,K=np.empty((2,3,model.nv))
    p=np.empty((n,4,3)); rate=np.empty_like(p); axle=np.empty_like(p)
    h=np.empty((n,4)); com=np.empty((n,3))
    for j in range(n):
        d.qpos[3:7]=orientation[j]
        d.qpos[qi]=q[j]
        d.qvel[3:6]=omega[j]
        d.qvel[vi]=dq[j]
        mj.mj_kinematics(model,d)
        mj.mj_comPos(model,d)
        mj.mj_comVel(model,d)
        mj.mj_subtreeVel(model,d)
        com[j]=-d.subtree_linvel[root]
        u=d.geom_xmat[g][:,[2,5,8]]
        axle[j]=u
        normal=np.array([0.,0.,1.])-u*u[:,2:]
        foot=d.geom_xpos[g]-geom.RADIUS*normal/np.linalg.norm(normal,axis=1,keepdims=True)
        h[j]=foot[:,2]-geom.HALF*abs(u[:,2])
        for key,i in ids.items():
            mj.mj_jac(model,d,J,K,foot[i],model.geom_bodyid[key])
            p[j,i]=J@d.qvel
            rate[j,i]=K@d.qvel
    height=h-h.min(1,keepdims=True)
    near=height<=.01
    # Allow full axial half-width and another 5 mm radially / in-plane from the ideal rim.
    allowance=(geom.HALF*np.linalg.norm(np.cross(rate,axle),axis=2)
               +.005*np.linalg.norm(rate,axis=2))
    return dict(kin=p,com=com,omega=rate,axle=axle,gap=height,
                roll=-(near[:,:,None]*p).sum(1)/near.sum(1,keepdims=True),allowance=allowance)


def inertial(stamps,imu,quiet_end,g=9.81):
    quiet=(stamps>=quiet_end-600*MS)&(stamps<quiet_end)
    require(quiet.sum()>=117,'short quiet prefix')
    R=rotate(imu[:,6:])
    bias=(imu[quiet,:3]-g*R[quiet,2,:]).mean(0)
    comp=np.einsum('nij,nj->ni',R,imu[:,:3]-bias)-[0.,0.,g]
    return comp,bias


def combinations(t,acc,query,com,tau):
    hp=integral(t,acc,tau)[query]
    lag=np.exp(-np.diff(t[query])*1e-9/tau)
    lp=np.zeros_like(com)
    for i,beta in enumerate(lag):
        lp[i+1]=beta*lp[i]+(1.-beta)*com[i+1]
    return hp, hp+lp
