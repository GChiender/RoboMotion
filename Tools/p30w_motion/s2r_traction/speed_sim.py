"""Replay archived autonomous policy. Capture sensor values and true contact velocities before each step."""
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import sys,json
import numpy as np
import mujoco as mj
from s2r_contact.policy_closed import free,bare
from s2r.native import record
from s2r_transfer.timed import load_raw
from s2r_rgb.inputs import sha,write,require
from .speed import geom,MS,rotate

STEP=500000


def weighted(contacts):
    n=np.zeros(4)
    v=np.zeros((4,3))
    for wh,force,vel in contacts:
        n[wh]+=force
        v[wh]+=force*np.asarray(vel)
    return v/np.maximum(n[:,None],1e-12),n


def package(acc,k):
    ends=np.arange(k,len(acc),k)
    return ends,acc[:len(ends)*k].reshape(-1,k,3).mean(1)


def phase(t,events):
    return [(t>=a+1000*MS)&(t<b-1000*MS) for a,b in events]


class Recorder:
    def __init__(self):
        self.step=mj.mj_step

    def __call__(self,m,d):
        if d.time==0.:
            self.q=[];self.v=[];self.imu=[];self.force=[];self.slip=[]
            self.lookup=geom.ids(m)
            self.jac=np.empty((3,m.nv))
            self.cforce=np.empty(6)
            self.qi=[m.joint(n).qposadr[0] for n in geom.NAMES]
            self.vi=[m.joint(n).dofadr[0] for n in geom.NAMES]
            require(m.opt.timestep==.0005 and m.geom(0).name=='floor','model')
        q=d.qpos.copy();v=d.qvel.copy()
        self.step(m,d)
        # Euler sensors and kinematic Jacobians are pre-integration even though qpos/qvel advanced.
        self.imu.append(np.r_[d.sensor('body-linear-acceleration').data,v[3:6],q[[4,5,6,3]]])
        if (len(self.imu)-1)%4==0:
            self.q.append(np.r_[q[:7],q[self.qi]])
            self.v.append(np.r_[v[:6],v[self.vi]])
            points=[]
            for k in range(d.ncon):
                obj=d.contact[k]
                lo,hi=sorted(obj.geom)
                if lo!=0:
                    continue
                require(hi in self.lookup,'non-wheel contact')
                mj.mj_contactForce(m,d,k,self.cforce)
                mj.mj_jac(m,d,self.jac,None,obj.pos,m.geom_bodyid[hi])
                points.append((self.lookup[hi],float(self.cforce[0]),self.jac@v))
            slip,force=weighted(points)
            self.force.append(force);self.slip.append(slip)


def collect(path,frozen,group,dest):
    raw=load_raw(path)
    ref=frozen/f'g{group}_hold.npz'
    cfg=json.loads((frozen/'freeze.json').read_text())
    h=json.loads((frozen/'physical.json').read_text())
    require(sha(ref)==next(z['sha256'] for z in h['scores'] if z['source']==ref.name),'prior digest')
    old=dict(np.load(ref))
    grid=old['board']
    r=Recorder()
    with patch.object(mj,'mj_step',r):
        s=free(bare(raw),grid,cfg['guard_us'],'hold')
        require(len(r.imu)==3200,'warmup')
        for k in range(len(grid)):
            np.testing.assert_array_equal(record(s),old['sim'][k])
            s.step(None)
        np.testing.assert_array_equal(s.targets,old['sim_mit'])
    q,v,imu=np.array(r.q),np.array(r.v),np.array(r.imu)
    rot=rotate(imu[:,6:])
    gravity=s.world.model.opt.gravity.copy()
    accel=np.einsum('ijk,ik->ij',rot,imu[:,:3])+gravity
    dv=np.diff(v[:,:3],axis=0)
    _,expected=package(accel,4)
    err=abs(dv-expected*.002)
    print('sensor consistency',group,err.max(),np.mean(err**2)**.5,flush=True)
    time=grid[0]+(np.arange(len(imu))-3200)*STEP
    ev=raw['turn_command_board_ns'][2*group-2:2*group]
    with dest.open('xb') as f:
        np.savez_compressed(f,t=time[::4],q=q[:,7:],dq=v[:,6:],origin=q[:,:3],vt=v[:,:3],att=q[:,3:7],
             omega=v[:,3:6],truth_slip=r.slip,force=r.force,imu_t=time,imu=imu,gravity=gravity,
             edges=ev,world_acc=accel)
    return dict(group=group,source=sha(ref),file=dest.name,sha256=sha(dest),n_state=len(q),n_imu=len(imu),
                max_dv_error=float(err.max()),rms_dv_error=float(np.mean(err**2)**.5))


def launch(job):
    return collect(*job)


def run(path,frozen,out):
    out.mkdir()
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(launch,[(path,frozen,g,out/f'sim{g}.npz') for g in (1,2)]))
    write(out/'sim.json',dict(raw=sha(path),freeze=sha(frozen/'freeze.json'),step_ns=STEP,rows=rows))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
