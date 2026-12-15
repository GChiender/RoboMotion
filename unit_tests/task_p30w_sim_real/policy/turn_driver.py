"""Offline pure yaw pulse reconstruction. No hardware command path."""
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'interactive'))
from policy_input import Actor, DEFAULT, _checked, yaml

CFG=yaml.safe_load(_checked(DEFAULT,'locomotion.yaml'))['velocity_command']
SCALE=CFG['velocity_yaw_scale']
JERK=CFG['max_jerk'][2]
ACC=CFG['max_acceleration'][2]
MS=1_000_000


def transition(request, seconds):
    """Zero initial/final acceleration, short symmetric jerk-limited change of yaw rate."""
    distance=abs(request)*SCALE
    t=np.asarray(seconds)
    if (not np.isfinite(distance) or not np.isfinite(t).all() or np.any(t<0)
            or distance*JERK>ACC**2):
        raise ValueError('unsupported triangular profile')
    half=np.sqrt(distance/JERK)
    return np.sign(request)*np.where(t<half,JERK*t*t/2,
                        distance-JERK*np.maximum(2*half-t,0)**2/2)


def sensor_rows(stamps,query,age):
    if np.any(np.diff(stamps)<=0):
        raise ValueError('non-increasing clock')
    rows=stamps.searchsorted(query)-1
    if np.any(rows<0) or np.any(query-stamps[rows]>age):
        raise ValueError('missing causal packet')
    return rows


def schedule(t, first, se2, velocity):
    """Only the first stationary tick fixes phase. Later events use SE2 and clocks."""
    if (len(t)<2 or not 0<=first<len(t) or len(se2)<3 or velocity.shape!=(len(se2),3)
            or not np.isfinite(velocity).all() or np.any(velocity[:,:2]!=0)
            or np.any(np.diff(t)<=0) or np.diff(t).max()>4*MS
            or np.diff(se2).max()>50*MS):
        raise ValueError('unsupported input or clock gap')
    slots=np.arange(first,len(t),5)
    lookup=sensor_rows(se2,t[slots],50*MS)
    yaw=velocity[lookup,2]
    edges=np.flatnonzero(np.diff(velocity[:,2]))+1
    changes=np.flatnonzero(np.diff(yaw))+1
    if (len(edges)!=2 or len(changes)!=2 or yaw[0]!=0 or yaw[-1]!=0
            or velocity[0,2]!=0 or velocity[-1,2]!=0):
        raise ValueError('expected one complete pure yaw pulse')
    start,stop=changes
    peak=yaw[start]
    duration=2*np.sqrt(abs(peak)*SCALE/JERK)
    if (stop-start)*.01<duration or (len(slots)-stop)*.01<duration:
        raise ValueError('incomplete ramp')
    filtered=np.zeros(len(slots))
    filtered[start:stop]=transition(peak,np.arange(1,stop-start+1)*.01)
    filtered[stop:]=peak*SCALE-transition(peak,np.arange(1,len(slots)-stop+1)*.01)
    # Empirical mode rule for the archived level-ground pulses only.
    moving=filtered**2>CFG['cutoff_value']
    picks=[0]
    for k in range(1,len(slots)):
        if moving[k]!=moving[k-1] or k-picks[-1]==2:
            picks.append(k)
    return slots[picks],moving[picks],filtered[picks]


class Driver:
    def __init__(self,init='zero'):
        self.walk=Actor(history_init=init)
        self.stand=Actor(stand=True,history_init=init)
        if self.walk.names[:12]!=self.stand.names or self.stand.dt!=self.walk.dt or self.walk.dt!=.02:
            raise ValueError('policy configuration mismatch')
        self.mode=None

    def step(self,walking,omega,gravity,q,dq,yaw,previous=None):
        """Use previous only in a one-step check, or to prime pre-window history."""
        actor=self.walk if walking else self.stand
        switch=self.mode is not None and self.mode!=walking
        if switch:
            actor.reset()
        prior=None
        if previous is not None:
            if previous.shape!=(16,6):
                raise ValueError('expected all 16 MIT axes')
            if not switch:
                prior=actor.previous_action(previous[:actor.size])
        out=actor.step(omega,gravity,q[:actor.size],dq[:actor.size],[0.,0.,yaw],previous=prior)
        self.mode=walking
        if not walking:
            wheels=np.tile([0.,0.,0.,0.,CFG['cutoff_kd'],60.],(4,1))
            out=np.vstack([out,wheels])
        return out
