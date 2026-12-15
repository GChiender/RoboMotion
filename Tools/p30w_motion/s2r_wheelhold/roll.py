"""Run SR9/full at 0.5 ms with only the frozen initial seed and board SE2 as inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_station import lateral_run as lat,drive_stream as ds
from s2r_station.lateral_run import MS,require,real,sim,src,sha
from .parameters import GRID
HERE=real.ROOT/'unit_tests/task_p30w_s2r_wheelhold/main'
OLD=lat.HERE.parent
PIN='b798e863d7d9a1762fbc65d6ba89443e442af8168043ffd88ef830cca1ce0de6'
WHEELS=('FL','FR','RL','RR')

def tune(r,seed,cfg):
    w=r.world
    m=w.model
    ids=np.asarray(w.vi[-4:])
    actuator=np.asarray(w.ai[-4:])
    require(cfg==GRID[cfg.name] and len(set(ids))==4 and
        tuple(x[:2] for x in seed['names'][-4:])==WHEELS,'wheel order')
    geoms=sim.verify_model(m,seed['names'])
    require(np.all(m.dof_damping[ids]==1.) and not m.dof_frictionloss[ids].any() and
            not m.dof_armature[ids].any() and np.all(m.actuator_gainprm[actuator,0]==1) and
            np.all(m.geom_friction[geoms,0]==.7) and np.all(m.geom_solref[np.r_[0,geoms],0]==.005)
            and np.all(m.actuator_trnid[actuator,0]==m.dof_jntid[ids]),'model mismatch')
    if not cfg.feed:r.actor.feed.hold=False
    m.dof_damping[ids]=cfg.visc
    m.dof_armature[ids]=cfg.rotor
    m.dof_frictionloss[ids]=cfg.loss
    m.actuator_gainprm[actuator,0]=cfg.gain
    m.geom_friction[geoms,0]=cfg.mu
    m.geom_solref[np.r_[0,geoms],0]=cfg.tc
    if cfg.stiff:
        m.dof_solref[ids,0]=.005
        m.dof_solimp[ids,:2]=.99
    if cfg.rotor:mj.mj_setConst(m,mj.MjData(m))
    return ids

class Monitor:
    def __init__(self,n,cfg):
        self.log=np.zeros((n,4,5))
        self.ready=False
        self.cfg=cfg
        self.i=0
        self.forward=mj.mj_step
        self.install=sim.prior.install

    def setup(self,r,p,branch):
        require(branch=='full' and not self.ready,'seed')
        self.ids=tune(r,p,self.cfg)
        self.ready=True
        self.data=r.data
        return self.install(r,p,branch)

    def step(self,m,d):
        self.forward(m,d)
        if not self.ready:return
        require(d is self.data,'data')
        if self.i>=len(self.log):raise ValueError('overrun')
        # Frictionloss constraints precede contacts. The wheel DOFs have no limits.
        idx=self.ids
        out=self.log[self.i]
        dry=out[:,3]
        if self.cfg.loss:
            if self.i==0:
                typ=d.efc_type[:d.ne+d.nf]
                inds=np.flatnonzero(typ==int(mj.mjtConstraint.mjCNSTR_FRICTION_DOF))
                dofs=d.efc_id[inds].tolist()
                self.ci=inds[[dofs.index(v) for v in idx]]
            require(np.array_equal(d.efc_id[self.ci],idx),'dry friction binding')
            dry[:]=d.efc_force[self.ci]
        out[:,0]=d.qfrc_actuator[idx]
        out[:,1]=d.qfrc_passive[idx]
        out[:,2]=d.qfrc_constraint[idx]-dry
        out[:,4]=d.qfrc_bias[idx]
        self.i+=1

    def integrate(self,a,seed,folder):
        with patch.object(sim,'HERE',folder),patch.object(sim.prior,'install',self.setup),patch.object(mj,'mj_step',self.step):
            z=sim.integrate(a,seed,'base',None,None)
        require(len(self.log)==self.i and np.isfinite(self.log).all() and not z['events'].reshape(-1,6)[:,4].any(),'dynamics')
        require(np.max(np.abs(self.log[:,:,3]))<=self.cfg.loss+1e-9,'dry friction bounds')
        if self.cfg.loss:require(np.max(np.abs(self.log[:,:,3]))>0,'missing friction')
        np.testing.assert_allclose(self.log[:,:,1],-self.cfg.visc*z['history'][:,38:],rtol=1.e-10,atol=1.e-10)
        return z,self.log

def prepare():
    require(sha(OLD/'SHA256SUMS')==PIN,'changed station')
    data,source=lat.load()
    _,_,template,_=sim.archive('CL2')
    rows={r['clip']:r for r in real.load_rows(lat.INDEX/'脉冲.csv') if r['clip'] in lat.NAMES}
    return data,template,rows,source

def predict(k,arm,inputs,silent=False):
    native=sim.phase.transfer.Independent
    if k in lat.NAMES:
        data,template,rows,_=inputs
        r,a,gaps=lat.extract(data,rows[k],template,2620)
        def build(cmd,*args):
            require(not cmd['cmd'][:,[0,2]].any(),'pure lateral')
            return native(dict(cmd,cmd=np.zeros_like(cmd['cmd'])),*args)
    else:
        require(k in ('C184','D12') and not silent,'transfer')
        r,a,_=ds.ref.source(k)
        build=native
    with TemporaryDirectory() as tmp,patch.object(sim.prior.past,'HERE',Path(tmp)),\
            patch.object(sim.phase.transfer,'Independent',build):
        seed=sim.prior.inputs('D1' if k=='D12' else k,r,a)
        previous=max(seed[v] for v in ('joint_ns','imu_ns','mit_ns','cmd_ns'))
        require(previous<a['t'][0] and set(a)=={'t','params','cmd','names'},'future feedback')
        if silent:a=dict(a,cmd=dict(a['cmd'],cmd=np.zeros_like(a['cmd']['cmd'])))
        z,signals=Monitor(len(a['t'])*40,GRID[arm]).integrate(a,seed,Path(tmp))
    require(sim.base.old.LAG==1450,'clock')
    if silent:require(not z['walk'].any() and not z['shaped'].any(),'silent')
    return r,a,z,signals,previous
