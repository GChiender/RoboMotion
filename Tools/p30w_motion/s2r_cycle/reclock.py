"""Replay the real SE2 stream through 10 ms input shaping, 20 ms ONNX, and 0.5 ms physics."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys, json
import numpy as np
import mujoco as mj
from s2r.native import trial,CFG,World,Modes
from s2r.contact import score
from s2r.identify import SHA, group, write
from s2r.assess import wave
from .policy_rebuild import profile, prior
from .run_cycle import sha
from .cycle import choose
MS=1_000_000
# Grid begins 200 ms before the first edge. +1.5 ms from the first group's stationary clock.
PHASE=1_500_000
BASE=(0,.59,1.,0.,0.)
GRID=list(product([0,4,8],[.39,.59],[.6,1.,1.4],[-.25,0.,.25],[-.025,0.,.025]))


def schedule(yaw):
    filtered=profile(yaw)
    walking=filtered**2>CFG['cutoff_value']
    fire=np.zeros(len(yaw),bool)
    fire[0]=True
    for i in range(1,len(yaw)):
        fire[i]=not fire[i-1] or walking[i]!=walking[i-1]
    return filtered,fire


def held(delay,new,old,tick):
    return np.where(delay>tick,old,new)


class Reclocked:
    def __init__(self,raw,grid,params):
        lag,hip,damping,bias,com_y=params
        self.ticks=grid.repeat(2)+np.tile([PHASE,10*MS+PHASE],len(grid))
        if np.any(np.diff(self.ticks)!=10*MS):
            raise ValueError('nonuniform physics schedule')
        ix=prior(raw['cmd_board_ns'],self.ticks,0,50*MS)
        cmd=raw['cmd'][ix]
        if np.any(cmd[:,:2]) or cmd[0,2]!=0:
            raise ValueError('only zero-initial yaw allowed')
        self.filtered,self.fire=schedule(cmd[:,2])
        w=World()
        self.world=w
        self.actor=w.actor=Modes(w)
        self.data,self.qi,self.vi=w.data,w.qi,w.vi
        m=w.model
        if w.period!=40 or list(w.delay)!=[8]*4+[0]*12 or not 0<=lag<=8:
            raise ValueError('unsupported timing')
        m.dof_armature[w.vi[:4]]=hip
        m.dof_damping[w.vi[-4:]]=damping+np.array([1,-1,1,-1])*bias
        if com_y:
            m.body('base_link').ipos[1]+=com_y
            mj.mj_setConst(m,w.data)
        w.reset()
        for _ in range(80):
            w.step([0.,0.,0.])
        self.delay=(w.delay+lag)[:,None]
        self.cuts=sorted({0,13,19,20,*map(int,self.delay[:,0])})
        self.count=0
        self.targets=[]
        self.omega,self.down=(w.data.qvel[3:6].copy(),w.gravity())
        self.pos=w.data.qpos[w.qi]
        self.vel=w.data.qvel[w.vi]

    def step(self,unused):
        # native.trial supplies the scoring grid and records BEFORE each step.
        # The simulator reads its own causal SE2 schedule, never the baseline filtered signal.
        w=self.world
        m,d=w.model,w.data
        for j in range(2):
            k=self.count*2+j
            # Action t=+1.5 ms. Joint input t=-.5 ms, gyro t=-3.5 ms, except the initial static frame.
            if j==0:
                self._advance(w.previous,2)
                self.pos=d.qpos[w.qi]
                self.vel=d.qvel[w.vi]
                self._advance(w.previous,1)
            old=w.previous
            if self.fire[k]:
                w.previous=self.actor.step(self.omega,self.down,self.pos,self.vel,[0.,0.,self.filtered[k]])
            self.targets.append(w.previous)
            n=17 if j else 20
            for start,end in zip(self.cuts,self.cuts[1:]):
                if start>=n: break
                self._advance(held(self.delay,w.previous,old,start),min(end,n)-start)
                if end==13:
                    self.omega=d.qvel[3:6].copy()
                    self.down=w.gravity()
                if end==19 and n>=19:
                    self.pos=d.qpos[w.qi]
                    self.vel=d.qvel[w.vi]
        self.count+=1
        if any(a.number for a in d.warning) or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise RuntimeError('integration fault')

    def _advance(self,mit,length):
        w=self.world
        d=w.data
        q,dq,ff,kp,kd,effort=mit.T
        cap=np.minimum(effort,w.limit)
        for _ in range(length):
            tau=ff+kp*(q-d.qpos[self.qi])+kd*(dq-d.qvel[self.vi])
            d.ctrl[w.ai]=np.clip(tau,-cap,cap)
            mj.mj_step(w.model,d)


def evaluate(job):
    path,split,params,folder=job
    with np.load(path,allow_pickle=False) as src:
        raw={k:src[k] for k in ('joint_names','turn_command_board_ns','state','imu','target','cmd',
                    'state_board_ns','imu_board_ns','target_board_ns','cmd_board_ns')}
    src=group(raw,split)
    w=Reclocked(raw,src['board'],params)
    row,arr=trial(src,raw,1.3,.2,w)
    if abs(w.data.time-1.6-len(src['board'])*.02)>1.e-8:
        raise ValueError('drifted clock')
    row.pop('smoothing_half_s')
    row.update(split=split,params=params,filter='10ms limited jerk profile')
    score(row,arr,raw)
    arr.update(tick_ns=w.ticks,filtered=w.filtered,fired=w.fire,sim_mit=np.array(w.targets))
    j=list(raw['joint_names']).index('RR_foot_joint')
    index=raw['state_board_ns'].searchsorted(src['board'],side='right')-1
    real=raw['state'][index,j,1]
    sim=arr['sim'][:,26+list(arr['axis_names']).index('RR_foot_joint')]
    for (a,b),side in zip(src['edges'],('CCW','CW')):
        move=(src['board']>=a+1000*MS)&(src['board']<b-1000*MS)
        row[side]=dict(real=wave(real[move]),sim=wave(sim[move]),
            rr_rmse=float(np.mean((real[move]-sim[move])**2)**.5))
    if folder:
        with (folder/(('first','second')[split]+'_'+'_'.join(map(str,params))+'.npz')).open('xb') as f:
            np.savez_compressed(f,**arr)
    return row


def run(path,out):
    if sha(path)!=SHA:raise ValueError('unknown input')
    out.mkdir(parents=True)
    write(out/'plan.json',dict(script=sha(Path(__file__)),source=SHA,phase_ns=PHASE,fit_pair=1,
            columns=['extra_delay_ticks','hip_armature','wheel_damping','left_minus_mean_damping','delta_com_y_m'],
            objective='stable then minimum s2r.contact.score comparison',grid=GRID))
    with ProcessPoolExecutor(max_workers=14) as pool:
        rows=list(pool.map(evaluate,((path,0,v,None) for v in GRID)))
        frozen=out/'frozen.json'
        write(frozen,dict(selected=choose(rows),first=rows))
        vals=list(dict.fromkeys([BASE,tuple(json.loads(frozen.read_text())['selected']['params'])]))
        results=list(pool.map(evaluate,[(path,i,v,out) for i in [0,1] for v in vals]))
    if results[:len(vals)]!=[rows[GRID.index(v)] for v in vals]:raise ValueError('replay mismatch')
    write(out/'check.json',dict(frozen_sha256=sha(frozen),first=results[:len(vals)],second=results[len(vals):]))
    for row in results:
        print(row['split'],row['params'],[round(row[k],4) for k in ('comparison','yaw_rmse_deg',
            'worst_leg_rmse','worst_wheel_rmse','tilt_error_deg')],row['CCW'],row['CW'])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
