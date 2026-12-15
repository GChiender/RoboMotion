"""Bounded sensitivity to static IMU mount, hip joint reference, wheel traction."""
from pathlib import Path
import sys,json,itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from s2r import yaw
from s2r.identify import group,score as motion
from s2r.native import Modes
from s2r.contact import score as whole
from s2r_rgb.inputs import write,sha,require
from .timed import Aligned,compare,load_raw,SHA,print_result,SYNC

ZERO=(0,0,1,0)
MOUNT=(1,1,1,0)
GRID=[(rx,ry,q,m) for rx,ry in [(0,0),(1,1),(-1,-1),(2,2),(1,0),(0,1),(-1,0),(0,-1)]
      for q,m in itertools.product([0.,.5,1.,1.5],[-.18,0.,.18])]


def rotation(rx,ry):
    a,b=np.radians([rx,ry])
    c,s=np.cos(a),np.sin(a)
    u,v=np.cos(b),np.sin(b)
    return np.array([[u,0.,v],[0.,1.,0.],[-v,0.,u]])@np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])


def to_sensor(sim,m):
    out=sim.copy()
    if np.array_equal(m,np.eye(3)):return out
    quat=np.empty(4)
    mj.mju_mat2Quat(quat,m.ravel())
    for a,b in zip(out,sim):mj.mju_mulQuat(a[3:7],b[3:7],quat)
    out[:,7:10]=sim[:,7:10]@m
    return out


def drift(row):
    values=[v['shift_deg'] for k in ('left','right') for v in row[k]]
    if any(a is None for a in values):return None
    return max(abs(d) for d in values)


class Mounted(Modes):
    def __init__(self,world,m):
        super().__init__(world)
        self.m=m

    def step(self,omega,gravity,q,dq,command):
        return super().step(omega@self.m,gravity@self.m,q,dq,command)


class Robot(Aligned):
    def __init__(self,raw,grid,fixed,params):
        super().__init__(raw,grid,SYNC)
        rx,ry,scale,asym=params
        self.m=rotation(rx*fixed['alpha_deg'],ry*fixed['beta_deg'])
        w=self.world
        if not np.array_equal(self.m,np.eye(3)):self.actor=w.actor=Mounted(w,self.m)
        m=w.model
        if scale!=1.:
            m.qpos0[w.qi[:4]]*=scale
            mj.mj_setConst(m,w.data)
        if asym:
            for name in ('FL','FR','RL','RR'):
                m.geom(name+'_foot_0').friction[0]=.70+(asym if name.endswith('L') else -asym)
        if params!=ZERO:
            w.reset()
            for _ in range(80):w.step([0.,0.,0.])
            self.epoch=w.data.time
            self.prior_target=w.previous
            self.omega,self.down=w.data.qvel[3:6].copy(),w.gravity()
            self.pos=w.data.qpos[w.qi]
            self.vel=w.data.qvel[w.vi]


def evaluate(job):
    path,fixed,params,split,out=job
    raw=load_raw(path)
    src=group(raw,split)
    w=Robot(raw,src['board'],fixed,params)
    row,arrays=compare(w,src,raw)
    sensor=to_sensor(arrays['sim'],w.m)
    sensor_angle=yaw(sensor[:,[4,5,6,3]])
    sensor_angle-=sensor_angle[0]
    row['body_yaw_rmse_deg']=row['yaw_rmse_deg']
    row['body_tilt_peak_deg']=row['peak_tilt_deg']
    row.update(motion(src,sensor[:,9],sensor_angle))
    ix=raw['imu_board_ns'].searchsorted(src['board'],side='right')-1
    row['gyro_xyz_rmse']=np.sqrt(np.mean((sensor[:,7:10]-raw['imu'][ix,3:6])**2,axis=0)).tolist()
    whole(row,dict(arrays,sim=sensor),raw)
    row.pop('objective',None)
    row.update(split=split,params=list(params),worst_phase_deg=drift(row))
    if out:
        key=f'g{split+1}_case{GRID.index(params):02}.npz'
        if params==ZERO:
            target=out.parent/'时序'/f'g{split+1}_4_10_-1.npz'
            with np.load(target) as ref:
                for k in ref.files:np.testing.assert_array_equal(arrays[k],ref[k])
        with (out/key).open('xb') as f:
            np.savez_compressed(f,**arrays,sensor=sensor[:,3:10],sensor_angle=sensor_angle)
        row.update(trace=key)
    return row


def run(path,fixed,out):
    out.mkdir()
    f=json.loads(fixed.read_text())
    np.testing.assert_allclose(rotation(f['alpha_deg'],f['beta_deg']),f['R'],rtol=0,atol=1e-14)
    write(out/'plan.json',dict(script=sha(Path(__file__)),source=SHA,static_sha256=sha(fixed),
        grid=GRID,columns=['mount_x_scale','mount_y_scale','hip_ref_scale','left_minus_nominal_mu'],
        criteria=['comparison','worst_phase_deg'],timing=SYNC))
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs=[(path,f,g,0,None) for g in GRID]
        train=list(pool.map(evaluate,jobs))
        stable=[a for a in train if a['stable'] and a['worst_phase_deg'] is not None]
        values={k:min(stable,key=lambda a:a[k])['params'] for k in ('comparison','worst_phase_deg')}
        frozen=out/'frozen.json'
        write(frozen,dict(train=train,selected=values))
        picks=list(dict.fromkeys([ZERO,MOUNT,(0,0,0.,0.),*(tuple(v) for v in values.values())]))
        check=list(pool.map(evaluate,[(path,f,g,i,out) for i in (0,1) for g in picks]))
    first,second=check[:len(picks)],check[len(picks):]
    for g,row in zip(picks,first):
        require({k:v for k,v in row.items() if k!='trace'}==train[GRID.index(g)],'non-deterministic')
    write(out/'scores.json',dict(first=first,second=second,selected_sha=sha(frozen)))
    for row in check:print_result(row)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
