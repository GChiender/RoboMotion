"""Same measured MIT. The two short observation overrides are explicit negative controls."""
from types import SimpleNamespace
import copy
import mujoco as mj
import numpy as np
from s2r_coast.load_contact import points,normals
from .effort_math import select,drive,step_parts,override,MS,require

ARMS=('raw','lag2','lag4','lag5','lag6','pole1','pole2','soft','hard','lowmu','highmu',
      'deep','no_contact20','no_loss','J01','J03','J06','lag5_soft','lag5_J03',
      'J12','J24','J59','thigh06','calf06','lag5_J06','soft_J06','hip_half','hip_twice','read20','pd20')
GROUPS=('hip','thigh','calf','wheel')
TIMES=(20,40,120,240,480)

def request(mode,grid,tx,u,tape):
    require(mode in ARMS,'unknown intervention')
    out=tape.copy()
    if mode.startswith('lag'):
        k=select(tx,grid,int(mode[3])*MS)
        out[:,:12]=u[k,:12]
    return out

def extra(mode,current,last):
    if last is None or not mode.startswith('pole'):return current
    out=current.copy()
    out[:12]+=(last[:12]-current[:12])*np.exp(-.5/int(mode[4]))
    return out

def portion(terms,total):
    """Signed fractional contributions to squared deviation, including covariance."""
    den=total@total
    require(den>0,'zero variance')
    return (terms.T@total)/den

def model_for(w,ids,mode):
    m=copy.copy(w.model)
    require(m.opt.integrator==0 and m.opt.timestep==.0005 and not m.opt.disableflags,'Euler')
    require(np.all(m.dof_armature[w.vi[4:12]]==0) and np.all(m.dof_frictionloss[w.vi[4:12]]==4.5)
            and np.all(m.geom_solref[[0,*ids],0]==.005) and np.all(m.geom_friction[ids,0]==.7),'plant version')
    if 'soft' in mode or mode=='hard':
        m.geom_solref[[0,*ids],0]=.0025 if mode=='hard' else .010
    if mode.endswith('mu'):m.geom_friction[ids,0]=.55 if mode=='lowmu' else .85
    if mode=='no_loss':m.dof_frictionloss[w.vi[4:12]]=0.
    a=armature(mode,m.dof_armature[w.vi])
    if not np.array_equal(a,m.dof_armature[w.vi]):
        m.dof_armature[w.vi]=a
        mj.mj_setConst(m,mj.MjData(m))
    return m

def force_parts(m,d):
    contact=np.zeros(m.nv)
    if d.nefc:
        keep=d.efc_type>=int(mj.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
        mj.mj_mulJacTVec(m,d,contact,d.efc_force*keep)
    mass=np.empty((m.nv,m.nv))
    mj.mj_fullM(m,mass,d.qM)
    f=np.column_stack((d.qfrc_actuator,contact,d.qfrc_constraint-contact,d.qfrc_passive-d.qfrc_bias))
    return f,step_parts(mass,m.dof_damping,f)

def integrate(mode,w,seed,ids,tape,offset,observed):
    m=model_for(w,ids,mode)
    idx={int(g):i for i,g in enumerate(ids)}
    d=copy.copy(seed)
    if mode=='deep':d.qpos[2]-=.002
    if mode=='deep' or not np.array_equal(m.dof_armature,w.model.dof_armature):
        mj.mj_forward(m,d)
        d.qacc_warmstart[:]=0.
    require((mode in ('read20','pd20'))==(observed is not None),'explicit reading source')
    n=len(offset)
    h=np.empty((n,42))
    tau=np.empty((n,16))
    load=np.empty((n,4))
    f=np.empty((n,16,4))
    dv=np.empty_like(f)
    err=0.
    actuator_error=0.
    normal_error=0.
    capped=0
    gaps=points(m,d,ids)[1][:,2]
    bound=np.minimum(tape[:,:,5],w.limit)
    for i,u in enumerate(tape):
        h[i,:7]=d.qpos[:7]
        h[i,7:10]=d.qvel[3:6]
        h[i,10:26]=d.qpos[w.qi]
        h[i,26:]=d.qvel[w.vi]
        q,v,ff,kp,kd,_=u.T
        pd=ff+kp*(q-h[i,10:26])+kd*(v-h[i,26:])
        out=extra(mode,pd,tau[i-1] if i else None)
        if observed is not None and offset[i]<20*MS:
            out=override(mode,offset[i],pd,observed[0][i],observed[1][i])
        if mode=='no_contact20':
            m.opt.disableflags=int(mj.mjtDisableBit.mjDSBL_CONTACT) if offset[i]<20*MS else 0
        tau[i]=np.clip(out,-bound[i],bound[i])
        capped+=int(np.count_nonzero(tau[i]!=out))
        d.ctrl[w.ai]=tau[i]
        before=d.qvel.copy()
        mj.mj_step(m,d)
        load[i]=normals(m,d,idx)
        normal_error=max(normal_error,abs(load[i].sum()-d.qfrc_constraint[2]))
        actuator_error=max(actuator_error,np.max(abs(d.qfrc_actuator[w.vi]-tau[i])))
        if mode=='raw':
            force,change=force_parts(m,d)
            err=max(err,np.max(abs(change.sum(axis=1)-(d.qvel-before))))
            f[i],dv[i]=force[w.vi],change[w.vi]
    require(not any(a.number for a in d.warning) and np.isfinite(h).all() and np.isfinite(load).all(),'simulation')
    require(max(normal_error,err,actuator_error)<1.e-8,f'force budget {normal_error} {err} {actuator_error}')
    return SimpleNamespace(h=h,tau=tau,load=load,gaps=gaps,f=f if mode=='raw' else None,dv=dv if mode=='raw' else None,
                           err=err,nerr=normal_error,aerr=actuator_error,capped=capped)

def armature(mode,v):
    out=v.copy()
    if mode=='hip_half':out[:4]*=.5
    if mode=='hip_twice':out[:4]*=2.
    if mode=='calf06':out[8:12]=.06
    if mode=='thigh06':out[4:8]=.06
    if 'J' in mode:out[4:12]=int(mode[-2:])/100.
    return out
