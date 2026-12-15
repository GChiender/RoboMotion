"""Observe free SR9 contact at 2 kHz. The only physical intervention is collision radius."""
from pathlib import Path
import numpy as np
import mujoco as mj
from unittest.mock import patch
from tempfile import TemporaryDirectory
from s2r_still.real import sha,require,MS,fingerprint
from s2r_still import real
from s2r_unseen import clock_roll as ref
from s2r_jointpatrol import turn_sim as sim
from s2r_rgb import contact_static as static
from s2r.native import World
from s2r_sweep.seeded import clearance
from .contact_math import rim,correction,project

HERE=real.ROOT/'unit_tests/task_p30w_s2r_foresight/contact'
PIN='6c0e4199827a3049aacd2867deaf77cf760bb7caeb1022c788d1792f6511c3c1'
ORDER=[0,2,1,3]
LABELS=['FL','FR','RL','RR']
SIGNS={'base':0,'forward':1,'reverse':-1}

def static_offset(key,raw,t0):
    geo=static.Geometry(World().model)
    require(list(raw['joint_names'])==list(static.NAMES) and [static.LEGS[i] for i in ORDER]==LABELS,'order')
    rows=[]
    deltas=[]
    for n in range(5):
        a=t0-3000*MS+n*200*MS
        b=a+200*MS
        def clip(field,threshold):
            t=raw[field]
            i,j=t.searchsorted([a,b])
            require(0<i<j<len(t) and np.diff(t[i-1:j+1]).max()<=threshold*MS and t[j]<t0,'clip')
            return slice(i,j)
        state=clip('send_ns',4)
        imu=raw['raw_imu'][clip('raw_imu_send_ns',10)]
        cmd=raw['cmd'][clip('cmd_t',50)]
        dq=raw['dq'][state]
        q=raw['q'][state]
        require(static.steady(dq,imu[:,3:6],cmd,imu[:,:3]),'nonstatic')
        if 'state' in raw:
            status=raw['state'][state]
            require((status[:,:,5]==4096).all() and not status[:,:,6].any(),'status')
        centres,axes=geo(np.median(q,axis=0))
        normal,extent=static.plane(centres,axes)
        cz=centres@normal
        az=axes@normal
        gap=rim(cz,az,.108)
        require(abs(np.ptp(gap)-extent)<1e-10,'support')
        delta=correction(gap,az)
        require(np.ptp(rim(cz,az,.108+delta))<1e-10 and max(abs(delta))<.005,'unphysical')
        delta=delta[ORDER]
        rows.append(dict(sequence=key,start_ns=a,end_ns=b,used=int(key=='C184'),joints=len(q),imus=len(imu),
                        gyro_peak=np.linalg.norm(imu[:,3:6],axis=1).max(),joint_peak=np.abs(dq).max(),
                        spread_mm=extent*1000,source=fingerprint(raw['send_ns'][state],dq,q,imu,cmd),
                        **dict(zip(LABELS,delta*1000))))
        deltas.append(delta)
    return rows,np.mean(deltas,axis=0)

def resize(w,ids,names,delta):
    """Update the compiled cylinder and its single-leaf bounds, preserving inertial terms."""
    m,d=w.model,w.data
    old=d.qpos.copy()
    fields=('body_mass','body_inertia','geom_pos','geom_quat','dof_damping','dof_armature','actuator_gear')
    frozen={field:getattr(m,field).copy() for field in fields}
    for i,off in zip(ids,delta,strict=True):
        b=m.geom_bodyid[i]
        j=m.body_bvhadr[b]
        require(m.body_bvhnum[b]==1 and m.bvh_nodeid[j]==i,'wheel BVH')
        np.testing.assert_allclose(m.bvh_aabb[j,3:],[.0225,.108,.108],rtol=0,atol=1e-8)
        m.geom_size[i,0]+=off
        m.geom_aabb[i,3:5]=m.geom_size[i,0]
        m.geom_rbound[i]=np.linalg.norm(m.geom_size[i,:2])
        m.bvh_aabb[j,4:]+=off
    mj.mj_setConst(m,mj.MjData(m))
    d.qpos[2]-=clearance(m,d,names).min()
    d.qacc_warmstart[:]=0.
    mj.mj_forward(m,d)
    require(abs(clearance(m,d,names).min())<1.e-9,'floor')
    np.testing.assert_array_equal(np.delete(old,2),np.delete(d.qpos,2))
    for field,v in frozen.items():np.testing.assert_array_equal(v,getattr(m,field))
    return float(d.qpos[2]-old[2])

class Trace:
    def __init__(self,w,ids,n):
        m=w.model
        require(m.opt.integrator==0 and m.opt.cone==1 and m.npair==0,'Euler contact')
        self.ids=ids
        self.lookup={int(i):j for j,i in enumerate(ids)}
        self.m=m
        self.jac=np.empty((3,m.nv));self.f=np.empty(6)
        self.normal=np.zeros((n,4))
        self.slip=np.zeros((n,4,2))
        self.z=np.empty((n,4))
        self.ax=np.empty((n,4,3))
        self.vel=np.empty((n,4))
        self.ind=w.vi[-4:]
        self.steps=0
        self.points=0
        self.shift=0.
        self.extra=0

    def tap(self,m,d,v):
        require(m is self.m,'model')
        k=self.steps
        ids=self.ids
        self.z[k]=d.geom_xpos[ids,2]
        self.ax[k]=d.geom_xmat[ids,2::3]
        self.vel[k]=v[self.ind]
        for i,c in enumerate(d.contact):
            p,h=c.geom
            if c.efc_address<0:continue
            if p!=0 or h not in self.lookup:
                self.extra+=1
                continue
            j=self.lookup[h]
            mj.mj_contactForce(m,d,i,self.f)
            f=self.f[0]
            require(f>=0 and c.dim==3 and c.frame[2]>.99999,'normal')
            mj.mj_jac(m,d,self.jac,None,c.pos,m.geom_bodyid[h])
            x,y=self.jac[:2]@v
            a,b=self.ax[k,j,:2]
            u=a*a+b*b
            self.normal[k,j]+=f
            self.slip[k,j,0]+=f*(x*b-y*a)**2/u
            self.slip[k,j,1]+=f*(x*a+y*b)**2/u
            if self.points%503==0:
                each=project(np.array([[a,b]]),np.array([[x,y]]))[0]
                np.testing.assert_allclose(each,[(x*b-y*a)/np.sqrt(u),(x*a+y*b)/np.sqrt(u)],atol=1e-12)
            self.points+=1
        self.steps+=1

    def finish(self,z):
        np.testing.assert_array_equal(z['history'][:,38:42],self.vel)
        require(self.extra==0 and self.steps==len(self.z) and np.isfinite(self.slip).all(),'unexpected contacts')
        height=rim(self.z,self.ax[:,:,2],self.m.geom_size[self.ids,0])
        require(not np.any((height>.001)&(self.normal>0)),'force above plane')
        return height

def integrate(key,a,init,arm,offset,tmp):
    original=sim.verify_model
    install=sim.prior.install
    step=mj.mj_step
    stages=[]
    def prep(r,seed,kind):
        val=install(r,seed,kind)
        w=r.world
        ids=original(w.model,a['names'])
        tr=Trace(w,ids,len(a['t'])*40)
        if arm!='base':
            tr.shift=resize(w,ids,a['names'],offset*SIGNS[arm])
        stages.append(tr)
        return val
    def verify(m,names):
        tr,=stages
        require(m is tr.m and tuple(names)==tuple(a['names']),'model identity')
        np.testing.assert_array_equal(m.geom_size[tr.ids,0],.108+offset*SIGNS[arm])
    def watch(m,d):
        if not stages:
            return step(m,d)
        v=d.qvel.copy()
        step(m,d)
        stages[0].tap(m,d,v)
    with patch.object(sim,'HERE',tmp), patch.object(sim.prior,'install',prep), patch.object(
          sim,'verify_model',verify),patch.object(mj,'mj_step',watch):
        z=sim.integrate(a,init,'base',None,None)
    tr,=stages
    zheight=tr.finish(z)
    require(not z['events'][:,4].any(),'no injection')
    if key=='D12' and arm=='base':
        archive=sim.free.original(key,'full')
        np.testing.assert_array_equal(tr.normal[::40],archive['loads_N'])
        np.testing.assert_allclose(tr.slip[::40].sum(axis=2),archive['contact_sq_N_m2s2'],atol=1e-14,rtol=1e-11)
    return z,tr,zheight

def load(key,arm,offset):
    r,a,w=ref.source(key)
    with TemporaryDirectory(dir=HERE) as dest:
        tmp=Path(dest)
        with patch.object(sim.prior.past,'HERE',tmp):
            init=sim.prior.inputs('D1' if key=='D12' else key,r,a)
        require(max(init[k] for k in ['joint_ns','imu_ns','cmd_ns','mit_ns'])<a['t'][0],'initial')
        z,tr,height=integrate(key,a,init,arm,offset,tmp)
    return r,a,w,z,tr,height

if __name__=='__main__':
    r,a,_=ref.source('C184')
    rows,delta=static_offset('C184',r,a['t'][0])
    print(delta,flush=True)
    for arm in ('base','forward'):
        *_,z,tr,height=load('C184',arm,delta)
        print(arm,tr.shift,height.min(),height.max(),tr.normal.mean(),tr.points,flush=True)
