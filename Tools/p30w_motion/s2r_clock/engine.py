"""SE2 closed-loop simulation. Only the initializer sees earlier hardware targets and feedback."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from s2r_initial import autonomous as au,state
from s2r_initial.asym_eval import mechanics
from s2r.native import record
from s2r_cycle.reclock import held
from .timing import STEP,PHASE,FRAME,MS,MODES,cycle,require

SCRATCH=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_clock/update'


def prepare(offset,first,mode,base):
    require(mode in MODES,'variant')
    return offset if mode in ('ten','both') else 0,first if mode in ('parity','both') else base


def slot(ns):
    require(ns>=0,'negative step')
    return int((ns+STEP//2)//STEP)


def launch(offset,first):
    age=FRAME-PHASE-offset-(0 if first else FRAME//2)
    return max(0,8-slot(age))


def create(request,board,guard,offset,params=None):
    require(set(request)=={'cmd','cmd_board_ns'} and guard==1450,'only recorded SE2')
    with patch.object(au.policy_clock,'WORK',SCRATCH):
        r,idx=au.controller(request['cmd_board_ns'],request['cmd'],board+offset,guard*1000)
    if params is not None:mechanics(r.world.model,params)
    return r,idx


def run(request,board,guard,index,clock,mode,initial=None,params=None,sensors=(4,10)):
    """All end points are evaluated at the original 20 ms sample times, without shifting outputs."""
    offset,first=clock
    require(0<=index<len(board)-1 and (index==0)==(initial is None),'init')
    require(np.all(np.diff(board)==FRAME) and type(guard) is int,'grid')
    n=2*index
    delta=offset if mode in ('ten','both') else 0
    r,idx=create(request,board,guard,delta,params)
    chosen,start=prepare(offset,first,mode,r.fire[n])
    require(delta==chosen,'clock')
    w,d=r.world,r.data
    pending=0
    if initial is not None:
        require(mode in ('fixed','both') and int(board[index])==initial['t'],'prefix modes')
        if mode=='both':
            require(np.all(r.walking[n-11:n+1]),'not in walk')
            r.fire[n-10:n]=cycle(r.walking[n-10:n],start)
        # install needs its own internal clock label, distinct from the physical state at board[index].
        note=state.install(r,index,dict(initial,t=initial['t']+delta),'z',True,-.003)
        if mode=='both':
            require(abs(np.array(note['offset_ms'])).max()<.5,'phase mismatch')
            pending=launch(offset,start)
            if pending:r.prior_target=initial['prior'][-1].copy()
    r.fire[n:]=cycle(r.walking[n:],start)
    require(list(r.actor.driver.walk.names)==list(w.actor.driver.walk.names),'driver')
    stamp=r.ticks[n:-2]
    rel=stamp-int(board[index])
    joint,imu=sensors
    require(0<joint<20 and 0<imu<20,'sensor age')
    end=40*(len(board)-1-index)
    events={}
    def add(t,kind,value=0):
        if 0<=t<=end:events.setdefault(t,[]).append((kind,value))
    for t in range(0,end+1,40):add(t,'score')
    for k in range(len(rel)):
        at=slot(rel[k])
        add(at-joint,'joint')
        add(at-imu,'imu')
        add(at,'publish',k)
        add(at+8,'hip')
    # Also retain sensor reads for the next potential tick, even when it is just past the score end.
    for j,kind in [(joint,'joint'),(imu,'imu')]:
        add(slot(rel[-1]+10*MS)-j,kind)
    require(set(r.delay.ravel())=={0,8} and w.model.opt.timestep==.0005,'model')
    latest=pending-8
    if pending:add(pending,'hip')
    rows=[]
    begin=d.time
    prev=0
    for now in sorted(events):
        if now!=prev:
            target=held(r.delay,w.previous,r.prior_target,prev-latest)
            r._advance(target,now-prev)
            prev=now
        for tag,k in events[now]:
            if tag=='score':
                require(not any(v.number for v in d.warning),'physics')
                rows.append(record(r))
            elif tag=='joint':
                r.pos=d.qpos[w.qi]
                r.vel=d.qvel[w.vi]
            elif tag=='imu':
                r.omega=d.qvel[3:6].copy()
                r.down=w.gravity()
            elif tag=='publish':
                require(len(r.targets)==n+k,'tick order')
                r.prior_target=w.previous
                if r.fire[n+k]:w.previous=r.actor.step(r.omega,r.down,r.pos,r.vel,[0.,0.,r.filtered[n+k]])
                r.targets.append(w.previous)
                latest=now
    require(abs(d.time-begin-end*.0005)<1e-8 and len(rows)==len(board)-index,'end')
    require(len(r.targets)-n==len(stamp) and np.isfinite(rows).all(),'publication count')
    return dict(board=board[index:],sim=np.asarray(rows),mit=np.asarray(r.targets[n:]),ticks=stamp,
          fire=r.fire[n:-2],walking=r.walking[n:-2],target_index=requests_for(idx,n,len(stamp)),profile=r.shaped[n:-2],
          delta_ns=delta,pending=pending,first=bool(start),executed=(rel+STEP//2)//STEP*STEP+int(board[index]))


def requests_for(idx,n,length):
    require(len(idx)==300+n+length+2,'bad warmup length')
    return idx[300+n:-2]
