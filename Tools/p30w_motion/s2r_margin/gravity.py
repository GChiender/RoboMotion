"""Offline geometry helpers. Sensor in world <-> body in support coordinates."""
import numpy as np
import mujoco as mj
from s2r_precision.attitude import rotate


def check(h,at):
    for k in ('imu','target','state'):
        t=h[k+'_board_ns']
        if (not len(t) or t.ndim!=1 or t.dtype.kind!='i' or
                np.any(np.diff(t)<=0) or t[-1]>=at):
            raise ValueError('not a strict prefix')


def matrix(q):
    a=np.empty(9)
    mj.mju_quat2Mat(a,q)
    return a.reshape(3,3)


def mo(q,w,B,S,inverse):
    """B maps sensor into body, S maps floor into world."""
    m=matrix(q)
    r=S@m@B if inverse else S.T@m@B.T
    v=np.empty(4)
    mj.mju_mat2Quat(v,r.ravel())
    if v@q<0:v*=-1
    return v,(B.T if inverse else B)@w


def normal(v,gaps):
    if v.shape!=(4,) or gaps.shape!=(4,) or not np.isfinite([v,gaps]).all():
        raise ValueError('four normal constraints required')
    return -np.average(v,weights=np.exp((gaps.min()-gaps)/.008))


def derivative(t,q):
    if (t.ndim!=1 or len(t)<2 or np.any(np.diff(t)<=0) or q.shape!=(len(t),4)
            or not np.isfinite(q).all() or (abs(np.linalg.norm(q,axis=1)-1)>.01).any()):
        raise ValueError('bad IMU trajectory')
    rot=q/np.linalg.norm(q,axis=1)[:,None]
    rate=np.empty((len(q)-1,3))
    for i in range(len(rate)):
        mj.mju_subQuat(rate[i],rot[i+1],rot[i])
    return rate*(1.e9/np.diff(t))[:,None]


def sample(t,x,at):
    if (t.ndim!=1 or x.ndim!=2 or len(t)!=len(x) or np.any(np.diff(t)<=0)
            or len(t)<2 or at.min()<t[0] or at.max()>t[-1]):
        raise ValueError('time support')
    return np.column_stack([np.interp(at-t[0],t-t[0],z)for z in x.T])


def contact(model,d,names):
    """Lowest point of a finite cylinder and normal Jacobian, in the floor frame."""
    dz=[];gap=[];wheel=[]
    for name in names[-4:]:
        j=model.geom(name[:2]+'_foot_0').id
        if model.geom_type[j]!=mj.mjtGeom.mjGEOM_CYLINDER:
            raise ValueError('noncylinder')
        axle=d.geom_xmat[j].reshape(3,3)[:,2]
        radial=np.array([0.,0.,1.])-axle[2]*axle
        if np.linalg.norm(radial)<.1:raise ValueError('singular wheel')
        radius,half=model.geom_size[j,:2]
        rim=d.geom_xpos[j]-radius*radial/np.linalg.norm(radial)-np.sign(axle[2])*half*axle
        jac=np.empty((3,model.nv))
        mj.mj_jac(model,d,jac,None,rim,model.geom_bodyid[j])
        dz.append(jac[2]@d.qvel-d.qvel[2])
        gap.append(rim[2])
        wheel.append(j)
    return np.array(dz),np.array(gap),wheel


def momentum(model,d,up):
    """Instantaneous angular momentum about moving COM, projected on world vertical."""
    a=np.empty((3,model.nv))
    mj.mj_angmomMat(model,d,a,model.body('base_link').id)
    k=up@a
    if abs(k[:3]).max()>1e-9:raise ValueError('momentum depends on translation')
    return np.array([k[3:6]@d.qvel[3:6],k[6:]@d.qvel[6:]])


def wrench(model,d,j,up):
    c=d.contact[j]
    f=np.empty(6)
    mj.mj_contactForce(model,d,j,f)
    frame=c.frame.reshape(3,3)
    arm=c.pos-d.subtree_com[model.body('base_link').id]
    axial=frame@np.cross(up,arm)
    return f[0],np.linalg.norm(f[1:3]),axial[0]*f[0],axial[1:]@f[1:3],(frame@up)@f[3:]
