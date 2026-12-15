"""Re-run a full reference and test the effect of sampling it on historical sensor clocks."""
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_pivot.free import prior,base,MS,require
from . import slip


def dense(r,args,raw,z):
    seed=prior.inputs('D1',raw,args)
    prior.install(r,seed,'full')
    want=z['x']
    n=0
    model=r.world.model
    require(model.opt.timestep==0.0005,'physics step')
    x=np.empty((len(want)*40,42))
    advance=mj.mj_step
    def tap(m,d):
        nonlocal n
        x[n,:7]=d.qpos[:7]
        x[n,7:10]=d.qvel[3:6]
        x[n,10:26]=d.qpos[r.qi]
        x[n,26:42]=d.qvel[r.vi]
        n+=1
        advance(m,d)
    speed=[]
    with patch.object(mj,'mj_step',tap):
        for _ in want:
            speed.append(r.data.qvel[:2].copy())
            r.step(None)
    require(len(x)==n,'samples')
    np.testing.assert_array_equal(want,x[::40])
    np.testing.assert_array_equal(z['mit'],r.targets)
    np.testing.assert_array_equal(z['vxy'],speed)
    return x


def stagger(r,args,raw,z,walk,kinematics,stats):
    x=dense(r,args,raw,z)
    t=z['t']
    j=slip.stamp(raw,t,'send_ns',4)
    i=slip.stamp(raw,t,'raw_imu_send_ns',10)
    order=[list(raw['joint_names']).index(n) for n in z['axes'][:12]]
    step=MS//2
    wheel=(raw['send_ns'][j]-t[0])//step
    imu=(raw['raw_imu_send_ns'][i]-t[0])//step
    old=j.copy()
    for _ in range(4):
        use=np.logical_and.reduce([(raw[k][old][:,order]==raw[k][old-1][:,order]).all(1) for k in ('q','dq')])
        if not use.any():break
        old[use]-=1
    require((j-old).max()<=3,'unexpected repeated values')
    hold=(raw['send_ns'][old]-t[0])//step
    require(min(hold[walk].min(),imu[walk].min())>=0,'history')
    out=dict(physics=len(x),steps=len(t),targets=len(r.targets),hold_frames=int(np.sum((old!=j)&walk)))
    for tag,leg in [('sampled',wheel),('sampled_held',hold)]:
        y=x[wheel[walk]].copy()
        y[:,:10]=x[imu[walk],:10]
        y[:,10:22]=x[leg[walk],10:22]
        y[:,26:38]=x[leg[walk],26:38]
        _,v,_=kinematics(r.world,z['axes'],y)
        out[tag]=stats(slip.pair_bound(v['centre'],v['edge']))
    return out
