"""Fore/aft mass sensitivity in an already constructed, isolated MuJoCo world."""
import numpy as np
from contextlib import contextmanager
import mujoco as mj

@contextmanager
def shifted(m,mm):
    """Shift one inertial offset in a private model and update derived inertias."""
    i=m.body("base_link").id
    if (type(mm) is not int or mm not in OFFSETS or m.body_sameframe[i] not in
            (mj.mjtSameFrame.mjSAMEFRAME_NONE,mj.mjtSameFrame.mjSAMEFRAME_BODYROT)):
        raise ValueError("unsupported offset or compiled frame")
    x=float(m.body_ipos[i,0])
    try:
        if mm:
            m.body_ipos[i,0]=x+mm*.001
            mj.mj_setConst(m,mj.MjData(m))
        yield float(mm*m.body_mass[i]/m.body_mass.sum())
    finally:
        if mm:
            m.body_ipos[i,0]=x
            mj.mj_setConst(m,mj.MjData(m))

OFFSETS=(0,-5,5,-10,10,-20,20,-30,30)

FIELDS=("tilt_deg","yaw_deg","rear","wheel","leg")

def rear_share(load):
    """Equal-duration steps with vertical ground forces in FL, FR, RL, RR order."""
    if load.ndim!=2 or load.shape[1]!=4 or not len(load) or not np.isfinite(load).all() or (load<0).any():
        raise ValueError("invalid support")
    n=load.sum()
    return float(load[:,2:].sum()/n) if n else None

def better(ref,test):
    for row in (ref,test):
        values=[row[k] for k in (*FIELDS,'peak')]
        if not np.isfinite(values).all() or min(values)<0:raise ValueError("invalid metric")
    return bool(test['peak']<=15 and all(test[k]<ref[k] for k in FIELDS))

def best_static(residuals):
    """Require all offsets, prefer no change and then smaller perturbations on ties."""
    if set(residuals)!=set(OFFSETS) or not np.isfinite(list(residuals.values())).all() or min(residuals.values())<0:
        raise ValueError("invalid load sweep")
    return min(OFFSETS,key=lambda x:(residuals[x],abs(x)))

def pitch(xyzw):
    norm=np.linalg.norm(xyzw,axis=1,keepdims=True)
    if not (abs(norm-1)<.01).all():raise ValueError("invalid orientation")
    x,y,z,w=(xyzw/norm).T
    return np.degrees(np.arcsin(np.clip(2*(w*y-z*x),-1,1)))
