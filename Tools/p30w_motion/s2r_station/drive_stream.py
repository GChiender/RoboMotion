"""Free SR9 rollouts with a delayed, passive rolling moment on the wheel body."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco as mj
import numpy as np
from s2r_unseen import cadence as previous
from s2r_unseen.cadence import sim,real,ref,MS,require,fingerprint
from .drive_math import allocate,torque

HERE=real.ROOT/'unit_tests/task_p30w_s2r_station/drive'
ORDER=('FL','FR','RL','RR')


def training():
    # D1 only. Stop before the next turn. Restrict all downstream clocks and fields.
    (_,r,a,_),_=list(sim.free.base.read(sim.free.CHECK))
    start=int(a['t'][0])
    events=r['cmd_t'][(r['cmd_t']>=start)&(r['cmd_t']<a['t'][-1])&
                      np.diff(r['cmd'][:,2]!=0,prepend=False)]
    require(len(events)>=4,'two turns')
    end=events[3]+1000*MS
    t=a['t'][a['t']<=end]
    require(len(t)>0 and end-t[-1]<20*MS and not r['cmd'][r['cmd_t'].searchsorted(end)-1].any(),'prefix')
    data=dict(joint_names=r['joint_names'])
    for clock,keys in [('send_ns',('q','dq','pose')),('raw_target_send_ns',('raw_target',)),
                       ('raw_imu_send_ns',('raw_imu',)),('cmd_t',('cmd',))]:
        n=r[clock].searchsorted(t[-1]+20*MS)
        for field in (clock,*keys):
            data[field]=r[field][:n].copy()
    gates={name:(t[1:]>=on+1000*MS)&(t[1:]<off) for name,(on,off)
           in zip(('D1L','D1R'),events[:4].reshape(-1,2),strict=True)}
    args=dict(t=t,params=a['params'],names=a['names'],
              cmd=dict(cmd=data['cmd'],cmd_board_ns=data['cmd_t']))
    return data,args,gates


class Monitor:
    def __init__(self,m,names,n,arm,mm):
        self.model=m
        self.id=sim.verify_model(m,names)
        self.body=m.geom_bodyid[self.id]
        self.joint=np.array([m.joint(name).id for name in names[-4:]])
        self.off=m.geom_pos[self.id,1]
        self.idx={int(g):j for j,g in enumerate(self.id)}
        require(list(names[-4:])==[p+'_foot_joint' for p in ORDER] and m.opt.integrator==0,'Euler axes')
        np.testing.assert_array_equal(m.geom_size[self.id,:2],np.tile([.108,.0225],(4,1)))
        np.testing.assert_array_equal(m.jnt_axis[self.joint],np.tile([0.,1.,0.],(4,1)))
        np.testing.assert_array_equal(m.jnt_bodyid[self.joint],self.body)
        np.testing.assert_array_equal(m.geom_pos[self.id][:,[0,2]],0.)
        self.arm,self.mm=arm,mm
        self.s=mj.MjData(m)
        self.normal=np.zeros((n,4))
        self.support=np.zeros((n,4))
        self.omega=np.zeros((n,4))
        self.moment=np.zeros((n,4))
        self.gap=np.zeros((n,4))
        self.counters=np.empty(6)
        self.jac=np.empty((3,m.nv))
        self.k=0

    def apply(self,m,d):
        # Kinematics in a scratch state so that the baseline solver caches remain intact.
        k,s=self.k,self.s
        if k==0:
            require(m is self.model and not d.xfrc_applied.any(),'foreign force')
        s.qpos[:]=d.qpos
        s.qvel[:]=d.qvel
        mj.mj_kinematics(m,s)
        mj.mj_comPos(m,s)
        mj.mj_comVel(m,s)
        a=s.xaxis[self.joint]
        h=np.sqrt((a[:,:2]**2).sum(1))
        if min(h)<=1.e-7:
            raise ValueError('vertical axle')
        unit=a[:,:2]/h[:,None]
        self.gap[k]=s.xpos[self.body,2]+self.off*a[:,2]-.108*h-.0225*abs(a[:,2])
        self.omega[k]=(unit*s.cvel[self.body,:2]).sum(1)
        if k:
            self.support[k]=allocate(self.normal[k-1],self.gap[k],self.arm)
        moment=torque(self.omega[k],self.support[k],self.mm)
        self.moment[k]=moment
        d.xfrc_applied[self.body,3:5]=moment[:,None]*unit
        if k%997==0:
            for j,b in enumerate(self.body):
                mj.mj_jacBody(m,s,None,self.jac,int(b))
                omega=self.jac@d.qvel
                np.testing.assert_allclose(omega,s.cvel[b,:3],atol=1e-10)
                np.testing.assert_allclose(omega@d.xfrc_applied[b,3:],self.omega[k,j]*moment[j],atol=1e-10)

    def read(self,m,d):
        k=self.k
        for j,contact in enumerate(d.contact):
            if contact.efc_address<0:
                continue
            g,b=contact.geom
            if g!=0 or b not in self.idx or contact.frame[2]<.99999:
                raise ValueError('unsupported contact')
            mj.mj_contactForce(m,d,j,self.counters)
            self.normal[k,self.idx[b]]+=self.counters[0]
        if k%997==0:
            z=d.geom_xpos[self.id,2]
            a=d.geom_xmat[self.id,8]
            np.testing.assert_allclose(self.gap[k],z-.108*np.sqrt(1.-a*a)-.0225*abs(a),rtol=0.,atol=1.e-9)
        self.k+=1

    def check(self):
        require(self.k==len(self.omega) and self.normal.min()>=0 and np.isfinite(self.normal).all(),'normal')
        delayed=np.vstack([np.zeros(4),self.normal[:-1]])
        allowed=delayed*(self.gap<=0.)
        expected=allowed
        if self.arm=='mirror':
            expected=allowed[:,[1,0,3,2]]
        if self.arm=='equal':
            expected=allowed.sum(axis=1,keepdims=True)*np.full((1,4),.25)
        np.testing.assert_allclose(self.support,expected,rtol=0.,atol=1e-11)
        np.testing.assert_allclose(self.support.sum(1),allowed.sum(1),rtol=1e-12,atol=1.e-11)
        m=-self.mm/1000.*expected*self.omega/np.hypot(.15,self.omega)
        np.testing.assert_allclose(self.moment,m,atol=1.e-11,rtol=0.)
        power=self.moment*self.omega
        require(power.max()<=0. and np.isfinite(power).all(),'active source')
        cut=slice(None,-40)
        bins=[]
        for i,wheel in enumerate(ORDER):
            contact=self.support[cut,i]>0
            bins.append(dict(wheel=wheel,steps=len(contact),supported=int(sum(contact)),
                airborne_torque=int(sum((self.gap[cut,i]>0.)&contact&(self.moment[cut,i]!=0.))),
                blocked_stale=int(sum((self.gap[cut,i]>0.)&(delayed[cut,i]>0))),
                load_mean=self.support[cut,i].mean(),max_abs_torque=max(abs(self.moment[cut,i])),
                dissipated_J=-power[cut,i].sum()*.0005,max_power_W=max(power[cut,i])))
        return bins


def integrate(key,a,init,arm,mm,path):
    step=mj.mj_step
    install=sim.prior.install
    traces=[]
    def init_traces(runner,seed,variant):
        result=install(runner,seed,variant)
        traces.append(Monitor(runner.world.model,a['names'],len(a['t'])*40,arm,mm))
        return result
    def tap(m,d):
        if not traces:
            return step(m,d)
        trace=traces[0]
        trace.apply(m,d)
        step(m,d)
        trace.read(m,d)
    with patch.object(sim,'HERE',path),patch.object(sim.prior,'install',init_traces),patch.object(mj,'mj_step',tap):
        z=sim.integrate(a,init,'base',None,None)
    require(not z['events'][:,4].any(),'re-injection')
    tr,=traces
    return z,tr


def rollout(key,arm,mm):
    r,a,windows=training() if key=='D1' else ref.source(key)
    with TemporaryDirectory(dir=HERE) as scratch:
        path=Path(scratch)
        with patch.object(sim.prior.past,'HERE',path):
            init=sim.prior.inputs('D1' if key in ('D1','D12') else key,r,a)
        latest=max(init[k] for k in ('joint_ns','imu_ns','cmd_ns','mit_ns'))
        require(latest<a['t'][0],'initial')
        z,tr=integrate(key,a,init,arm,mm,path)
    if key=='D12' and arm=='base':
        orig=real.free.original('D12','full')
        np.testing.assert_array_equal(orig['loads_N'],tr.normal[::40])
        np.testing.assert_array_equal(orig['x'],z['history'][::40])
    return r,a,windows,z,tr,latest
