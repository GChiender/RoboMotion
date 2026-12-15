"""Infer statically consistent support and compute a single projected initial condition."""
import numpy as np
import mujoco as mj
from .load_math import equilibrium,drive,projection


def wheel_ids(model,axis):
    ids=np.array([model.geom(n[:2]+'_foot_0').id for n in axis[-4:]])
    if (len(set(ids))!=4 or not np.all(model.geom_type[ids]==mj.mjtGeom.mjGEOM_CYLINDER)
        or model.geom(0).name!='floor' or model.geom_pos[0,2]!=0):
        raise ValueError('wheel geometry')
    return ids


def points(m,d,ids):
    """Cylinder tread centreline and exact lowest points at the edge of the tread."""
    axis=d.geom_xmat[ids][:,[2,5,8]]
    z=np.array([0.,0.,1.])
    down=axis*axis[:,2:]-z
    mid=d.geom_xpos[ids]+m.geom_size[ids,0:1]*down/np.linalg.norm(down,axis=1)[:,None]
    edge=mid-m.geom_size[ids,1:2]*np.sign(axis[:,2:])*axis
    return mid,edge


def jac(m,d,ids,x):
    j=np.empty((4,3,m.nv))
    for i,g in enumerate(ids):
        mj.mj_jac(m,d,j[i],None,x[i],m.geom_bodyid[g])
    return j


def estimate(actor,ids,tau):
    """Static proxy at the observed pose. No fabricated current or load measurement."""
    w=actor.world
    m=w.model
    d=mj.MjData(m)
    d.qpos[:]=w.data.qpos
    mj.mj_forward(m,d)
    centre,edge=points(m,d,ids)
    a=jac(m,d,ids,centre).reshape(12,-1).T
    rhs=d.qfrc_bias-d.qfrc_passive
    rhs[w.vi]-=tau
    f=equilibrium(a,rhs)
    residual=a@f-rhs
    force=f.reshape(4,3)
    mu=np.maximum(m.geom_friction[ids,0],m.geom_friction[0,0])
    slack=mu*force[:,2]-np.linalg.norm(force[:,:2],axis=1)
    return dict(force=force,gaps=edge[:,2],residual=residual[w.vi],balance=residual[:6],slack=slack)


def normals(m,d,ids):
    """Vertical force on each wheel from contacts with the floor, in newtons."""
    result=np.zeros(4)
    f=np.empty(6)
    for i,c in enumerate(d.contact):
        a,b=c.geom
        if a!=0 and b!=0:continue
        loc=ids.get(b if a==0 else a)
        if loc is None:continue
        mj.mj_contactForce(m,d,i,f)
        result[loc]+=(1 if a==0 else -1)*(c.frame.reshape(3,3)[:,2]@f[:3])
    return result


class Seat:
    """Geometry projection and bounded per-wheel preload. Never integrates candidate states."""
    def __init__(self,actor,ids,first):
        self.w=w=actor.world
        self.m=m=w.model
        self.d=d=mj.MjData(m)
        self.origin=w.data.qpos.copy()
        d.qvel[:]=w.data.qvel
        self.ids=ids
        self.lookup={g:i for i,g in enumerate(ids)}
        self.first=first

    def pose(self,compression):
        d,m,w=self.d,self.m,self.w
        d.qpos[:]=self.origin
        for _ in range(10):
            mj.mj_fwdPosition(m,d)
            _,edge=points(m,d,self.ids)
            correction=-compression-edge[:,2]
            if max(abs(correction))<1e-9:break
            j=jac(m,d,self.ids,edge)[:,2,:][:,w.vi[:12]]
            dq,dz=projection(j,correction)
            d.qpos[w.qi[:12]]+=dq
            d.qpos[2]+=dz
        else:raise ValueError('wheel projection convergence')
        if max(abs(d.qpos[w.qi]-self.origin[w.qi]))>.06:raise ValueError('excess correction')
        d.ctrl[w.ai]=drive(self.first,d.qpos[w.qi],d.qvel[w.vi],w.limit)
        d.qacc_warmstart[:]=0.
        mj.mj_forward(m,d)
        return normals(m,d,self.lookup)

    def fit(self,target):
        """Damped finite-difference least squares, millimetres, fixed bounds and iteration count."""
        if target is None:
            # Avoid numerical sign selecting arbitrary contact pairs at exact zero.
            self.pose(np.full(4,-1e-7))
            return self.d.qpos.copy()
        def objective(p):
            return self.pose(p*.001)-target
        p=np.full(4,.12)
        for _ in range(14):
            r=objective(p)
            if max(abs(r))<.1:break
            J=np.column_stack([(objective(p+v)-r)/.002 for v in np.eye(4)*.002])
            step=np.linalg.solve(J.T@J+100*np.eye(4),-J.T@r)
            candidates=[p]+[np.clip(p+step*s,.0001,2.) for s in [1.,.5,.25,.125]]
            for i in np.flatnonzero(np.linalg.norm(J,axis=0)<1.):
                candidates.append(np.clip(p+np.eye(4)[i]*.10,.0001,2.))
            best=min(candidates,key=lambda v:float(np.linalg.norm(objective(v))))
            if np.array_equal(best,p):break
            p=best
        self.pose(p*.001)
        return self.d.qpos.copy()
