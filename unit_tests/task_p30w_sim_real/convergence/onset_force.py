"""Reconstruct left-rear velocity increments on the two archived SR12 mid clocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import csv

import numpy as np

import initial_contact as ic
from initial_contact import (MJ, tc, dyn, MS, require, digest, ORDER, table, write)

ROOT=ic.OUT.parent/'力分歧'
VAR=['midNative','midCommon']
AXES=['RL_calf_joint','RL_foot_joint']
INTS=[dyn.JOINTS.index(j) for j in AXES]
KEYS=['motor','passive','neg_bias','RL_calf_dry','other_dry']
KEYS+=[wheel+'_'+contact for wheel in ORDER for contact in ('normal','tangent')]
KEYS+=['other_constraint']
TERMS=['setpoint','feedback','cap']+KEYS[1:]
DRY=[j for j in dyn.JOINTS if '_thigh_' in j or '_calf_' in j]


def project(m,damping,step,axes):
    require(step>0.,'nonpositive step')
    return (step*np.linalg.solve(m+step*np.diag(damping),np.eye(len(m))[:,axes])).T

def paired(t,a,u,b):
    require(t[0]==u[0] and t[-1]==u[-1] and np.all(np.diff(t)>0) and np.all(np.diff(u)>0)
            and len(a)==len(t)-1 and len(b)==len(u)-1,'nonmatching domains')
    grid,i,j=np.intersect1d(t,u,return_indices=True)
    return grid,np.add.reduceat(b,j[:-1],axis=0)-np.add.reduceat(a,i[:-1],axis=0)


def crossing(t,a,threshold):
    require(len(t)==len(a) and np.all(np.diff(t)>0) and np.isfinite(a).all(),'invalid domain')
    hits=np.flatnonzero(abs(a)>threshold)
    return int(t[hits[0]]) if hits.size else None

class Decompose(ic.Observe):
    def __init__(self,m,offset):
        super().__init__(m)
        self.offset=offset
        self.vi=[m.joint(j).dofadr[0] for j in dyn.JOINTS]
        self.sel=[self.vi[i] for i in INTS]
        self.loss=np.array([m.joint(j).dofadr[0] for j in DRY])
        self.mass=np.empty((m.nv,m.nv))
        self.output=[]
        require(not MJ.mj_isSparse(m) and m.opt.cone==MJ.mjtCone.mjCONE_ELLIPTIC,'unsupported solver')

    def mj_step(self,m,d):
        before=round(d.time*1.e9)
        velocity=d.qvel.copy()
        super().mj_step(m,d)
        if before<self.offset:
            return
        dt=m.opt.timestep
        MJ.mj_fullM(m,self.mass,d.qM)
        jac=d.efc_J.reshape(-1,m.nv)
        # Generalized forces, each component in the full 22-dof tangent space.
        q=np.zeros((len(KEYS),m.nv))
        q[:3]=d.qfrc_actuator,d.qfrc_passive,-d.qfrc_bias
        loss=d.efc_type==MJ.mjtConstraint.mjCNSTR_FRICTION_DOF
        require(np.array_equal(d.efc_id[loss],self.loss),'unexpected dry friction')
        focal=loss&(d.efc_id==self.sel[0])
        q[3]=d.efc_force[focal]@jac[focal]
        q[4]=d.efc_force[loss&~focal]@jac[loss&~focal]
        count=np.zeros(4,int)
        cone=np.zeros(4,int)
        axial=np.zeros(4)
        for j,contact in enumerate(d.contact):
            a=contact.efc_address
            if a<0:
                continue
            g,h=contact.geom
            require(g==self.floor and h in self.slots and contact.dim==3,'unexpected contact or order')
            k=self.slots[h]
            require(np.all(d.efc_type[a:a+3]==MJ.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)
                    and np.all(d.efc_id[a:a+3]==j),'invalid force rows')
            q[5+2*k]+=d.efc_force[a]*jac[a]
            q[6+2*k]+=d.efc_force[a+1:a+3]@jac[a+1:a+3]
            count[k]+=1
            cone[k]+=int(d.efc_state[a]==MJ.mjtConstraintState.mjCNSTRSTATE_CONE)
            axial[k]+=d.efc_force[a]*np.dot(contact.pos-d.geom_xpos[h],d.geom_xmat[h,6:9])
        other=(~loss)&(d.efc_type!=MJ.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)
        q[-1]=d.efc_force[other]@jac[other]
        p=project(self.mass,m.dof_damping,dt,self.sel)
        residual=[abs(d.qfrc_constraint-q[3:].sum(axis=0)).max(),
                  abs(self.mass@d.qacc-q.sum(axis=0)).max(),
                  abs(p@q.sum(axis=0)-(d.qvel-velocity)[self.sel]).max(),
                  abs(d.qfrc_passive+m.dof_damping*velocity).max()]
        self.output.append((before-self.offset,q[:,self.sel].T,p@q.T,p[:,self.vi],
                            count,cone,axial,d.efc_state[loss].copy(),residual,d.qfrc_actuator[self.vi]))


def replay(c,variant,duration):
    offset=int(c['switch']-c['t0'])
    length=((offset+duration+499999)//500000)*500000
    card,bot=tc.plant()
    observer=Decompose(bot.model,offset)
    with patch.object(ic,'Observe',return_value=observer):
        z=ic.replay(c,card,bot,variant,length)
    ic.verify(c,variant,z)
    a=z['t'].searchsorted(offset)
    t=z['t'][a:]-offset
    obs,torque,dv,p,counts,cones,axial,dry,errors,motor=map(np.stack,zip(*observer.output))
    np.testing.assert_array_equal(t[:-1],obs)
    delay=np.tile([4*MS,0,0,4500000],4)
    index=z['stamp'].searchsorted(t[:-1,None]+offset-delay,'right')-1
    require(index.min()>=0,'missing prehistory')
    cmd=z['cmd'][index,np.arange(16)]
    ref,speed,ff,kp,kd,cap=cmd.transpose(2,0,1)
    feedback=-kp*z['q'][a:-1]-kd*z['dq'][a:-1]
    setpoint=kp*ref+kd*speed+ff
    cap=np.minimum(cap,bot.limits)
    np.testing.assert_allclose(motor,np.clip(setpoint+feedback,-cap,cap),atol=1.e-10,rtol=0)
    pieces=np.stack((setpoint,feedback,motor-setpoint-feedback),axis=2)
    split=p@pieces
    np.testing.assert_allclose(split.sum(2),dv[:,:,0],rtol=0,atol=1.e-10)
    z.update(t=t,q=z['q'][a:],dq=z['dq'][a:],load_N=z['load_N'][a:],
             gap_mm=z['gap_mm'][a:],stamp=z['stamp']-offset,
             dv=np.concatenate([split,dv[:,:,1:]],axis=2),
             tau=np.concatenate([pieces[:,INTS],torque[:,:,1:]],axis=2),
             count=counts,cone=cones,axial_Nm=axial,dry=dry,error=errors)
    x={k:z[k] for k in ('t','q','dq','cmd','stamp','load_N','gap_mm','dv','tau','count',
                        'cone','axial_Nm','dry','error')}
    check(x)
    return x


def check(x):
    require(x['t'][0]==0 and np.all(np.diff(x['t'])>0),'bad clock')
    require(not reject(x),'force balance failed')
    np.testing.assert_allclose(np.diff(x['dq'][:,INTS],axis=0),x['dv'].sum(2),atol=1.e-10,rtol=0)


def job(args):
    name,out=args
    c=tc.load_case(name)
    for variant in VAR:
        z=replay(c,variant,1000*MS)
        import io
        file=out/f'{name}-{variant}.npz'
        with io.BytesIO() as b:
            np.savez(b,**z)
            if file.exists():
                require(file.read_bytes()==b.getvalue(),'different trajectory')
            else:
                with file.open('xb') as handle:
                    handle.write(b.getvalue())
        print(name,variant,len(z['t']),np.max(z['error'],axis=0),flush=True)


def run(out):
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(job,[(n,out) for n in tc.CASES]))

def reject(x):
    return (not np.isfinite(x['error']).all() or np.any(abs(x['error'])>=[1.e-8,1.e-6,1.e-10,1.e-8]))
