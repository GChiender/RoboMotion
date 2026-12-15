"""Select a schedule using only prior walking outputs. Independent of future stand targets."""
from itertools import product
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .time_frames import need,pick,choose
from s2r_contact import policy_clock as pc,policy_forecast as pf,policy

def cut(raw,at):
    out={}
    for tag in ('target','cmd','imu','state'):
        t=tag+'_board_ns'
        i=raw[t].searchsorted(at)
        out[t]=raw[t][:i]
        out[tag]=raw[tag][:i]
    return out

def select(raw,at,order):
    t=raw['target_board_ns'];u=raw['target']
    need(all(raw[k+'_board_ns'][-1]<at for k in ('state','imu','target','cmd')),'untrimmed input')
    grid=t[len(t)%5::5]
    gaps=np.flatnonzero(abs(np.diff(grid)-10_000_000)>=1_000_000)
    if len(gaps):grid=grid[gaps[-1]+1:]
    grid=grid[-300:]
    c=raw['cmd_board_ns']
    grid=grid[grid>c[0]+1450000]
    scratch=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_recovery/timing'
    with patch.object(pc,'WORK',scratch):
        speed=pf.shape(raw,grid,1450,'sync')
    active=np.flatnonzero(np.diff(u[:,:,:2],axis=0).any(axis=(1,2)))+1
    ix=active[-12:]
    need(len(ix)==12 and np.all(np.diff(ix)==10)and np.all(u[ix,3::4,4]==3),'walking prefix')
    ticks=t[ix]
    ix_grid=grid.searchsorted(ticks)
    need((grid[ix_grid]==ticks).all(),'grid')
    speeds=speed[ix_grid]
    prior=u[ix-1][:,order,:6]
    ref=u[ix][:,order,:6]
    stats=[]
    for a,b in product(range(2),repeat=2):
        inputs=pf.measured(raw,dict(t=ticks,order=order,previous=prior),dict(imu_skip=a,state_skip=b))
        pred=pf.predict(inputs,np.ones(12,bool),speeds,np.ones(12,bool))
        stats.append(int(policy.matches(pred[5:]-ref[5:]).sum()))
    winner=choose(stats)
    im,jt=raw['imu_board_ns'],raw['state_board_ns']
    if winner is None:winner=tuple(len(t)-1-pick(t,at,800000)for t in (im,jt))
    return dict(zip(('n00','n01','n10','n11'),stats),first=ticks[0],last=ticks[-1],
                fallback=int(choose(stats)is None),imu_skip=winner[0],state_skip=winner[1])
