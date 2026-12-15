"""Perturb only one component of the SR9 trunk's mass-centre vector."""
from unittest.mock import patch
import mujoco as mj
import numpy as np
from s2r_frameguard import motion_body as parent
from s2r_crossdepth.phase_run import Monitor, real, require, STEP, MS
from .motion import LEVELS

NATIVE = np.array([.0000621, -.012012, .0118531])
WHEELS=('FL','FR','RL','RR')

def shift(m,mm,direction):
    if mm not in LEVELS or direction not in ('x','y'):
        raise ValueError('COM grid')
    b=m.body('base_link').id
    np.testing.assert_allclose(m.body_ipos[b],NATIVE,atol=1e-12,rtol=0)
    lock=parent.install(m,0,'native')
    fixed=(m.body_inertia,m.body_iquat,m.body_mass,m.body_pos,m.geom_size,m.geom_pos,
           m.dof_damping,m.dof_armature,m.geom_friction,m.geom_solref,m.actuator_ctrlrange,m.qpos0)
    digest=real.fingerprint(*fixed)
    expected=m.body_ipos.copy()
    idx='xy'.index(direction)
    expected[b,idx]+=mm/1000
    if mm:
        m.body_ipos[b,idx]=expected[b,idx]
        mj.mj_setConst(m,mj.MjData(m))
    np.testing.assert_array_equal(m.body_ipos,expected)
    require(real.fingerprint(*fixed)==digest,'non-COM fields')
    lock.update(protected=digest,x_mm=m.body_ipos[b,0]*1000,y_mm=m.body_ipos[b,1]*1000,
                assembly_delta_mm=mm*lock['mass']/lock['total'])
    return lock

def simulate(key,r,a,parts,direction,mm):
    start=int(a['t'][0])
    horizon=len(a['t'])*40
    times=start+np.arange(horizon)*STEP
    windows={name:np.flatnonzero((times>=on-400*MS)&(times<on)) for name,on,_ in parts}
    require(all(len(ix)==(401 if key=='D1' and name=='D7' else 800) for name,ix in windows.items()),'prefix')
    measure=np.zeros(horizon,bool)
    for ix in windows.values():measure[ix]=True
    load=np.zeros((horizon,4))
    wrench=np.empty(6)
    native=Monitor.step
    def observe(self,m,d):
        i=self.i
        active=self.ready
        native(self,m,d)
        if not active or not measure[i]:return
        ids={int(k):j for j,k in enumerate(self.geo)}
        for j,c in enumerate(d.contact):
            floor,wheel=c.geom
            require(floor==0 and wheel in ids,'contact')
            mj.mj_contactForce(m,d,j,wrench)
            load[i,ids[wheel]]+=wrench[0]
    actual=parent.install
    # parent.integrate applies its install hook once, before any dynamics.
    def configure(m,value,axis):
        with patch.object(parent,'install',actual):
            return shift(m,value,axis)
    with patch.object(parent,'install',configure),patch.object(Monitor,'step',observe):
        z,_,grid,receipt=parent.integrate(key,r,a,mm,direction)
    np.testing.assert_array_equal(grid,times)
    require(not z['events'].reshape(-1,6)[:,4].any(),'feedback injection')
    normals=[]
    for name,ix in windows.items():
        force=load[ix].mean(axis=0)
        require(np.isfinite(force).all() and (force>0).all(),'wheel load')
        normals.append(dict(clip=name,axis=direction,mm=mm,samples=len(ix),full400ms=len(ix)==800,total_N=force.sum(),
                   left_minus_right_N=force@[1.,-1.,1.,-1.],**dict(zip(WHEELS,force))))
    return z,grid,receipt,normals
