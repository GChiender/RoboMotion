"""Policy input experiments on observed update times, plus an autonomous policy wrapper."""
import numpy as np
from typing import NamedTuple

from .policy import Hold, prior, latest, command, MS, require, TIMING, seed
from .policy_clock import full_request, smooth


class Inputs(NamedTuple):
    omega: np.ndarray
    down: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    previous: np.ndarray

    def replace(self,other,mask):
        def axes(a,b):
            return np.column_stack([b[:,:12] if mask&2 else a[:,:12],b[:,12:] if mask&4 else a[:,12:]])
        return Inputs(*(other[:2] if mask&1 else self[:2]),axes(self.q,other.q),axes(self.dq,other.dq),
                      other.previous if mask&8 else self.previous)


def measured(raw,c,timing=TIMING):
    x,w,g,*_=prior.inputs(raw,c,timing)
    return Inputs(w,g,x[:,:,0],x[:,:,1],c['previous'])


def arrivals(t,events):
    j=latest(t,events)
    require(np.max(events-t[j])<=21*MS,'stale comparator')
    return j


def shape(raw,clock,lag,mode):
    if mode=='yaw':
        x=command(raw['cmd_board_ns'],raw['cmd'],clock,lag)
        return np.column_stack([np.zeros((len(clock),2)),prior.profile(x)])
    require(mode in ('sync','independent'),'smoothing')
    return smooth(full_request(raw,clock,lag),mode=='sync')


def conditional_profile(raw,c,guard,mode):
    if mode=='yaw':
        return shape(raw,c['steps'],guard,mode)
    ids=c['ids'][0]-np.arange(300,0,-1)*5
    require(ids[0]>=0,'history')
    clock=np.r_[raw['target_board_ns'][ids],c['steps']]
    require(max(abs(np.diff(clock)-10*MS))<MS,'prefix clock')
    return shape(raw,clock,guard,mode)[300:]


class Feed:
    def __init__(self,driver,hold,anchor=None):
        self.driver=driver
        self.hold=hold
        self.stand=Hold(anchor)

    def action(self,walking,w,g,q,dq,speed,past=None):
        d=self.driver
        actor=d.walk if walking else d.stand
        switch=d.mode is not None and d.mode!=walking
        if switch:
            actor.reset()
        old=None if switch or past is None else actor.previous_action(past[:actor.size])
        out=actor.step(w,g,q[:actor.size],dq[:actor.size],speed,previous=old)
        d.mode=walking
        if not walking:
            out=np.vstack((out,np.tile([0,0,0,0,prior.CFG['cutoff_kd'],60.],(4,1))))
        if self.hold:
            pos=np.clip(q[12:],-12.5,12.5) if self.hold=='limited' else q[12:]
            out[12:,2]=self.stand.update(walking,pos)
        return out


def predict(inputs,walking,commands,teacher=None,anchor=None):
    driver=Feed(prior.Driver('zero'),anchor is not None,anchor)
    y=[]
    for i,m in enumerate(walking):
        last=inputs.previous[i] if teacher is not None and teacher[i] else None
        y.append(driver.action(m,inputs.omega[i],inputs.down[i],inputs.q[i],inputs.dq[i],commands[i],last))
    return np.asarray(y)


def conditional(raw,c,mode,guard,method='teacher',inputs=None):
    series=conditional_profile(raw,c,guard,mode)
    requested=series[c['at']]
    teacher=(c['t']<c['start']) if method=='recurrent' else np.ones(len(c['t']),bool)
    obs=inputs if inputs is not None else measured(raw,c)
    return predict(obs,c['walk'],requested,teacher,seed(raw,c)),series
