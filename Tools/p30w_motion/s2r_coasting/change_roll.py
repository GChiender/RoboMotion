"""SR9 from raw SE2. Only the diagnostic branches condition on the baseline MIT tape."""
from concurrent.futures import ProcessPoolExecutor
import copy,json,sys
from pathlib import Path
from unittest.mock import patch
import mujoco as mj
import numpy as np
from . import brake_sim as base
from .brake_sim import DEV,CHECK,sha,record,phase,policy_clock,old,require
from .change_math import MS,command

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_coasting/change'
B=base.HERE/'正式'
LOCK='fc8bc558c46e5abf45636a2a5eb037b5249e16bb7d4144e4d737c3c2d39f32af'
STEP=MS//2


def archived(name):
    manifest=B/'回执.json'
    require(sha(manifest)==LOCK and sha(B/name)==json.loads(manifest.read_text())['files'][name],'changed input')
    with np.load(B/name) as a:return dict(a)


def row(w,d):
    return np.r_[d.qpos[:7],d.qvel[3:6],d.qpos[w.qi],d.qvel[w.vi]]


def alternative(w,start,dense,u,tick,j,delay,axis):
    d=copy.copy(start)
    t=tick[j]+STEP*np.arange(600)
    tape=command(u,j,j+2,axis)
    idx=tick.searchsorted(t[:,None]-delay*STEP,'right')-1
    feed=tape[idx,np.arange(16)]
    reach=np.minimum(feed[:,:,5],w.limit)
    trace=np.empty((len(t)+1,42))
    torque=np.empty((len(t),16))
    for i,x in enumerate(feed):
        trace[i]=row(w,d)
        q,dq,ff,kp,kd,_=x.T
        tau=ff+kp*(q-d.qpos[w.qi])+kd*(dq-d.qvel[w.vi])
        torque[i]=np.clip(tau,-reach[i],reach[i])
        d.ctrl[w.ai]=torque[i]
        mj.mj_step(w.model,d)
    trace[-1]=row(w,d)
    require(np.isfinite(trace).all() and not any(warn.number for warn in d.warning),'branch instability')
    if axis is None:np.testing.assert_array_equal(trace,dense)
    return trace,torque


def run(job):
    out,key,args=job
    phase.WORK=policy_clock.WORK=HERE
    g=args['t']
    ref=archived(key+'_0_0.npz')
    actor=phase.independent(args['cmd'],g,old.LAG,args['params'])
    w=actor.world
    tick=actor.ticks
    np.testing.assert_array_equal(tick,ref['tick'])
    switches=np.flatnonzero(actor.walking[:-1]&~actor.walking[1:])+1
    np.testing.assert_array_equal(tick[switches],ref['switch'])
    nsteps=len(g)*40
    ix=(tick[switches]-g[0])//STEP
    require(np.all((ix>200)&(ix<nsteps-700)),'clock support')
    targets=set(ix)
    selected=np.zeros(nsteps,bool)
    for s in ix:selected[s-200:s+701]=True
    origins={}
    traced={}
    step=mj.mj_step
    n=0
    def tap(model,d):
        nonlocal n
        if selected[n]:
            traced[n]=row(w,d)
            if n in targets:origins[n]=copy.copy(d)
        step(model,d)
        n+=1
    with patch.object(mj,'mj_step',tap):
        x=[]
        for _ in g:
            x.append(record(actor))
            actor.step(None)
    require(n==nsteps and len(origins)==len(ix),'dense')
    np.testing.assert_array_equal(ref['x'],x)
    u=np.asarray(actor.targets)
    np.testing.assert_array_equal(ref['mit'],u)
    labels=[key] if key in DEV else [key+'L',key+'R']
    for name,j,m in zip(labels,switches,ix,strict=True):
        require(np.all(u[j,:,:]==u[j+1,:,:]) and np.any(u[j,:4,0]!=u[j+2,:4,0]),'first stand')
        step_ids=np.arange(m-200,m+701)
        dense=np.array([traced[i] for i in step_ids])
        delay=actor.delay[:,0]
        result=[alternative(w,origins[m],dense[200:801],u,tick,j,delay,axis)
                for axis in [None,*range(16),'hips']]
        states,torque=map(np.array,zip(*result))
        span=slice(j-10,j+36)
        with (out/(name+'.npz')).open('xb') as f:
            np.savez_compressed(f,axis=ref['axes'],t=g[0]+step_ids*STEP,x=dense,delay=delay,
                                tick=tick[span],mit=u[span],edge=tick[j],branch=states,tau=torque)
        print(name,states.shape,int(tick[j]),flush=True)


def launch(out):
    out.mkdir()
    for keys in (DEV,CHECK):
        todo=[(out,key,args) for key,_,args,_ in base.read(keys)]
        with ProcessPoolExecutor(3) as pool:list(pool.map(run,todo))


if __name__=='__main__':launch(Path(sys.argv[1]))
