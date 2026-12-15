"""Run the archived policy in the SR9 free-base robot. No transport imports or outputs."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from . import yaw,DT,drive_filter
from .identify import score,write

ROOT=Path(__file__).resolve().parents[3]
BENCH=ROOT/'unit_tests/task_p30w_sim_real'
sys.path.insert(0,str(BENCH/'interactive'))
from policy_live import World
sys.path.insert(0,str(BENCH/'policy'))
from turn_driver import Driver,CFG

class Modes:
    def __init__(self,world):
        self.world=world
        self.driver=Driver('zero')
        self.q0=self.driver.walk.q0
    def reset(self):
        self.driver.walk.reset()
        self.driver.stand.reset()
        self.driver.mode=None
    def step(self,omega,gravity,q,dq,command):
        rate=float(command[2])
        return self.driver.step(rate**2>CFG['cutoff_value'],omega,gravity,q,dq,rate)

def world():
    robot=World()
    robot.actor=Modes(robot)
    for _ in range(80):robot.step([0.,0.,0.])
    return robot

def record(robot):
    d=robot.data
    return np.r_[d.qpos[:7],d.qvel[3:6],d.qpos[robot.qi],d.qvel[robot.vi]]

def trial(source,raw,scale,half,robot=None):
    if robot is None:robot=world()
    values=[]
    for u in drive_filter(source['command'],scale,half):
        values.append(record(robot))
        robot.step([0.,0.,u])
    v=np.array(values)
    angles=yaw(v[:,[4,5,6,3]])
    tilt=np.degrees(np.arccos(np.clip(1-2*np.sum(v[:,4:6]**2,axis=1),-1,1)))
    diag=score(source,v[:,9],angles-angles[0])
    tt=source['board']
    idx=raw['state_board_ns'].searchsorted(tt,side='right')-1
    state=raw['state'][idx]
    names=list(robot.actor.driver.walk.names)
    order=[names.index(n) for n in raw['joint_names']]
    delta=np.stack([v[:,10:26][:,order]-state[:,:,0],v[:,26:42][:,order]-state[:,:,1]],axis=-1)
    err=np.sqrt(np.mean(delta**2,axis=0))
    ia=raw['imu_board_ns'].searchsorted(tt,side='right')-1
    gz=np.sqrt(np.mean((v[:,7:10]-raw['imu'][ia,3:6])**2,axis=0))
    legs=np.arange(16)%4!=3
    diag.update(scale=scale,smoothing_half_s=half,peak_tilt_deg=float(tilt.max()),
            base_z_min=float(v[:,2].min()),gyro_xyz_rmse=gz.tolist(),
            peak_drift_m=float(np.linalg.norm(v[:,:2]-v[0,:2],axis=1).max()),
            joint_order=list(raw['joint_names']),per_axis_rmse_rad_or_rad_s=np.where(legs,err[:,0],err[:,1]).tolist(),
            worst_leg_rmse=float(err[legs,0].max()),worst_wheel_rmse=float(err[~legs,1].max()),
            stable=bool(tilt.max()<45 and v[:,2].min()>.25))
    quality=diag['yaw_rmse_deg']+10*diag['gyro_z_rmse_rad_s']+diag['worst_wheel_rmse']+10*diag['worst_leg_rmse']
    diag['objective']=float(quality+(0 if diag['stable'] else 10000))
    return diag,dict(board=tt,sim=v,axis_names=names,relative_angle=angles-angles[0],real_angle=source['angle'])
def run(out,path):
    root=out/'原厂策略闭环';root.mkdir()
    def replay(group,scale,half):
        src=np.load(out/'转向模型'/(group+'.npz'),allow_pickle=False)
        result,run=trial(src,raw,scale,half)
        name=f'{group}_{scale:.3f}_{half:.2f}'
        np.savez_compressed(root/(name+'.npz'),**run)
        write(root/(name+'.json'),result)
        print(name,*(round(result[k],3) for k in ['yaw_rmse_deg','peak_tilt_deg','gyro_z_rmse_rad_s','worst_leg_rmse','worst_wheel_rmse']),flush=True)
        return result
    raw=dict(np.load(path,allow_pickle=False))
    values=[replay('first',1.3,0.)]
    # Nominal config jerk-limited half ramp ~208 ms at unit input.
    for sc in (1.17,1.235,1.30,1.365,1.43):
        for h in (.14,.2,.26):
            values.append(replay('first',sc,h))
    best=min(values,key=lambda v:v['objective'])
    write(root/'selected.json',best)
    hold=[]
    for sc,h in dict.fromkeys([(1.3,0.),(1.3,.2),(best['scale'],best['smoothing_half_s'])]):
        hold.append(replay('second',sc,h))
    write(root/'experiment.json',dict(first=values,second=hold,winner=best))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
