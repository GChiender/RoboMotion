"""Offline exact-MIT, free-base P30W replay. No client or physical control interface."""
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import copy, hashlib, json, sys
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'Tools/p30w_motion'))
import dynamics as dyn
from dynamics_score import quaternion_at, rmse

BASE=(Path.home() / 'Workspace/RoboDog/实验')
NPZ=BASE/'P30W_动作整理/手动双向三圈_20261212T100859Z/主操作段_原频率.npz'
URDF=BASE/'P30W_can3_相机_20261210T055907Z/主板文件/share/latentos_assets/robot/P30W/C0/HW0D3/p30w_c0_hw0d3.urdf'
PREVIOUS=BASE/'P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01'
import os
OUT=Path(os.environ.get('P30W_REPLAY_OUTPUT',BASE/'P30W_仿真训练/手动双向三圈_20261212T100859Z/物理回放'))
NS, MS = 1_000_000_000, 1_000_000
WHEEL=np.arange(16)%4==3
LEGS=~WHEEL
NAMES=dyn.JOINTS
DIGEST='3978e0e4ef2d33b19a8e32d244b78d5cfaa6a63dd1c67488b0e8f7a3b0753dcc'

def require(condition,msg):
    if not condition:
        raise ValueError(msg)

def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()

def cut(d,index,right_only=False):
    """Split on the two disjoint command pairs, never at the physical reversal."""
    require(index in (0,1) and d['turn_direction'].tolist()==['CCW','CW']*2,'split')
    require(d['joint_names'].tolist()==NAMES,'order')
    require(d['target_fields'].tolist()[:6]==['position','velocity','effort','stiffness','damping','max_effort'],'schema')
    require(d['state_fields'].tolist()==['position','velocity','effort','motor_temp','pcb_temp','state_num','err_num','heart'],'feedback')
    require(d['imu_fields'].tolist()=='ax ay az wx wy wz qx qy qz qw'.split(),'IMU schema')
    gates=d['turn_command_board_ns'][2*index:2*index+2].copy()
    require(gates.shape==(2,2) and np.all(np.diff(gates.ravel())>0),'timing')
    if right_only:
        gates=gates[1:]
    state=d['state_board_ns']
    initial_idx=state.searchsorted(gates[0,0]-200*MS,'right')-1
    require(initial_idx>=0,'state history')
    t0=int(state[initial_idx])
    t1=int(gates[-1,-1]+1500*MS)
    obs={}; audit={}
    for k,limit in dyn.MAX_GAP_NS.items():
        t=d[k+'_board_ns']
        lo=t.searchsorted(t0-(6*MS if k=='target' else 0),'right')-1
        hi=t.searchsorted(t1,'right')
        require(0<=lo<hi and hi-lo>=2 and t1-t[hi-1]<=limit and t0-t[lo]<=limit+(6*MS if k=='target' else 0),'boundary '+k)
        ts=t[lo:hi].copy()
        obs[k+'_ts']=ts
        obs[k]=d[k][lo:hi].copy()
        dt=np.diff(ts)
        require(np.all((dt>0)&(dt<=limit)) and np.isfinite(obs[k]).all(),'invalid stream '+k)
        host=np.diff(d[k+'_host_mono_ns'][lo:hi])
        audit[k]=dict(n=len(ts),max_board_ms=float(dt.max()/MS),max_host_ms=float(host.max()/MS),
                      host_over_20ms=int((host>20*MS).sum()),first_ns=int(ts[0]),last_ns=int(ts[-1]))
    require(np.all(obs['state'][:,:,5]==4096) and not np.any(obs['state'][:,:,6]),'non-nominal')
    require(np.all(np.abs(np.linalg.norm(obs['imu'][:,6:],axis=1)-1)<.02),'bad quaternion')
    require(np.all(obs['target'][:,:,3:6]>=0),'MIT limits')
    initial=dict(q=obs['state'][0,:,0].copy(),dq=obs['state'][0,:,1].copy(),imu=obs['imu'][0].copy())
    tc=obs.pop('target_ts'); u=obs.pop('target')[:,:,:6].copy()
    audit['MIT_sha256']=hashlib.sha256(tc.tobytes()+u.tobytes()).hexdigest()
    return dict(t0=t0,t1=t1,initial=initial,tc=tc,u=u,obs=obs,gates=gates,index=index,audit=audit)

def yaw(q):
    x,y,z,w=q.T
    return np.degrees(np.unwrap(np.arctan2(2*(w*z+x*y),w*w+x*x-y*y-z*z)))

def load():
    require(dyn.file_digest(NPZ)==DIGEST and dyn.file_digest(URDF)=='9806f99efa7ed5eb1b167761ef654482e6a731e8eacafa6d59b3c80cf23a07a6','source drift')
    return dict(np.load(NPZ,allow_pickle=False))

def model_set():
    sys.path.insert(0,str(ROOT/'unit_tests/task_p30w_sim_real/intake'))
    import replay_group
    card,models=replay_group._load(PREVIOUS)
    stock=dyn.load_model(URDF)
    ref=models['ref_j']
    require(card['urdf_sha256']==stock.sources['urdf_sha256'],'different device')
    return card,stock,ref

def configure(models,profile):
    card,stock,ref=models
    if profile=='factory':
        return stock,None
    friction,drag,lag=profile
    model=copy.copy(ref.model)
    p=copy.deepcopy(card['effective_parameters'])
    for name in NAMES:
        i=model.joint(name).dofadr[0]
        if name.endswith('_foot_joint'):
            model.geom(name.split('_')[0]+'_foot_0').friction[0]=friction
            model.dof_damping[i]=drag
            p[name]['delay_ms']=lag
        if name.endswith('_hip_joint'):
            require(model.dof_damping[i]==1 and p[name]['extra_damping_nm_s_rad']==0,'hip drag')
    return replace(ref,model=model),p

def simulate(robot,parameters,t0,t1,initial,tc,u):
    """The solver has no access to any post-initialization measured signal."""
    return dyn.simulate(robot,t0,t1,initial,tc,u,parameters)
