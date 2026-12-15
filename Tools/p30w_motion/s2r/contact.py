"""Second offline system-identification pass. No simulator output replaces acquired data."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
import sys,json,hashlib
import numpy as np
from .native import world,trial
from .identify import SHA,write
from . import tilt_error

BASE=(.7,1.,4.5)
def install(values):
    mu,damping,friction=values
    w=world()
    m=w.model
    for name,i in zip(w.actor.driver.walk.names,w.vi):
        if name.endswith('_foot_joint'):
            m.geom(name.removesuffix('_joint')+'_0').friction[0]=mu
            m.dof_damping[i]=damping
        if name.endswith(('_thigh_joint','_calf_joint')):
            m.dof_frictionloss[i]=friction
    w.reset()
    for _ in range(80):w.step([0.,0.,0.])
    return w

def score(row,arrays,raw):
    t=arrays['board']
    idx=raw['imu_board_ns'].searchsorted(t,side='right')-1
    if np.any(idx<0):raise ValueError('no causal IMU')
    tilt=tilt_error(arrays['sim'][:,[4,5,6,3]],raw['imu'][idx,6:10])
    row.update(tilt_error_deg=float(np.mean(tilt**2)**.5),tilt_error_peak_deg=float(tilt.max()))
    row['comparison']=row['yaw_rmse_deg']/3+row['tilt_error_deg']+row['worst_leg_rmse']/.02+row['worst_wheel_rmse']/.15+max(row['gyro_xyz_rmse'])/.05
    return row

def evaluate(args):
    out,path,split,values=args
    inputs=np.load(out/'转向模型'/(split+'.npz'))
    with np.load(path) as z:raw={k:z[k] for k in ['state_board_ns','state','imu_board_ns','imu','joint_names']}
    row,arrays=trial(inputs,raw,1.3,.2,install(values))
    row['physics']=values
    if values==BASE:
        ref=np.load(out/'原厂策略闭环'/(split+'_1.300_0.20.npz'))
        np.testing.assert_allclose(arrays['sim'],ref['sim'],rtol=0.,atol=1e-10)
    name=split+'_'+'_'.join(f'{v:.2f}' for v in values)
    file=out/'原厂策略闭环/接触参数'/name
    np.savez_compressed(str(file)+'.npz',**arrays)
    return score(row,arrays,raw)

def run(out,path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('input digest')
    folder=out/'原厂策略闭环/接触参数'
    folder.mkdir()
    configs=list(product([.5,.7,.9],[0,.5,1.,2.],[0.,2.25,4.5]))
    with ProcessPoolExecutor(max_workers=4) as pool:
        first=list(pool.map(evaluate,((out,path,'first',v) for v in configs)))
    best=min(first,key=lambda r:(not r['stable'],r['comparison']))
    write(folder/'frozen.json',dict(first=first,selected=best,parameter_order=['wheel_mu','wheel_damping','thigh_calf_frictionloss']))
    chosen=json.loads((folder/'frozen.json').read_text())['selected']['physics']
    second=[evaluate((out,path,'second',values)) for values in dict.fromkeys([BASE,tuple(chosen)])]
    write(folder/'second.json',second)
    for r in second:print({k:r[k] for k in ['physics','comparison','yaw_rmse_deg','tilt_error_deg','worst_leg_rmse','worst_wheel_rmse','gyro_xyz_rmse','stable']})
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
