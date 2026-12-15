"""Offline decomposition only. Distinguish policy-conditional and integrated trajectories."""
import hashlib
import json
from pathlib import Path

import numpy as np
from s2r_cycle import policy_rebuild as prior
from s2r_rgb.inputs import MS, require, sha, write
from s2r_transfer.pose_check import export

LAGS_US=(0,1400,1450,1500,2000)
TIMING=dict(state_skip=0,imu_skip=1,cmd_skip=0)


def latest(t,queries):
    require(len(t)>0 and len(queries)>0 and np.all(np.diff(t)>0) and np.all(np.diff(queries)>0),'clock')
    i=t.searchsorted(queries)-1
    require(i.min()>=0,'missing past')
    return i


def command(t,request,ticks,guard_us):
    require(type(guard_us) is int and 0<=guard_us<=2000,'late or future')
    x=ticks-guard_us*1000
    i=latest(t,x)
    data=request[i]
    require(np.max(x-t[i])<=50*MS and np.isfinite(data).all() and not data[:,:2].any(),'wrong SE2')
    return data[:,2]


class Hold:
    """The entry angle is local either to measured states or to the simulator."""
    def __init__(self,anchor=None):
        self.anchor=anchor

    def update(self,walking,angles):
        require(angles.shape==(4,) and np.isfinite(angles).all(),'angles')
        if walking:
            self.anchor=None
            return np.zeros(4)
        if self.anchor is None:
            self.anchor=angles.copy()
        return prior.CFG['cutoff_kp']*(self.anchor-angles)


def stages(t,edges):
    (a,b),(c,d)=edges
    sec=1000*MS
    limits=[a,a+2*sec,a+4*sec,a+7*sec,b-sec//2,b,b+sec//2,c,c+2*sec,c+4*sec,c+7*sec,d-sec//2,d,d+sec//2]
    require(np.all(np.diff(limits)>0),'short turn')
    names=['warm','L_start','L_early','L_mid','L_late','L_ease','L_release','between',
           'R_start','R_early','R_mid','R_late','R_ease','R_release','end']
    return np.array(names)[np.searchsorted(limits,t,'right')]


def matches(d):
    return (np.max(np.abs(d[:,:12,0]),axis=1)<=1e-6)&(np.max(np.abs(d[:,12:,1]),axis=1)<=1e-5)


def score(d):
    require(d.ndim==3 and d.shape[1:]==(16,6) and len(d)>0 and np.isfinite(d).all(),'invalid MIT')
    err=prior.active(d)
    active=matches(d)
    packet=np.all(abs(d)<=np.array([1e-6,1e-5,1e-8,1e-8,1e-8,1e-8]),axis=(1,2))
    rms=lambda x:float(np.mean(x*x)**.5)
    w=err[:,12:]
    return dict(n=len(d),active_hits=int(active.sum()),packet_hits=int(packet.sum()),
                ff_missed=int((abs(d[:,:,2]).max(1)>1e-8).sum()),
                gains_missed=int((abs(d[:,:,3:]).max((1,2))>1e-8).sum()),
                leg=rms(err[:,:12]),wheel=rms(w),left=rms(w[:,[0,2]]),right=rms(w[:,[1,3]]),
                front=rms(w[:,:2]),rear=rms(w[:,2:]),ff_peak=float(abs(d[:,:,2]).max()))


def seed(raw,c):
    """Anchor from a previous standing event only, before this comparison starts."""
    all_t=raw['target_board_ns']
    j=c['ids'][0]
    target=raw['target']
    i=np.flatnonzero(np.any(np.diff(target[:j,:,:2],axis=0)!=0,axis=(1,2)))[-1]+1
    require(i<j and all_t[i]<c['start'] and np.all(target[i,3::4,4]==prior.CFG['cutoff_kd']),'no standing prefix')
    z=raw['state_board_ns'].searchsorted(all_t[i])-1
    idx=c['order'][12:]
    require(z>=0 and all_t[i]-raw['state_board_ns'][z]<5*MS,'old prehistory')
    return raw['state'][z,idx,0]+target[i,idx,2]/prior.CFG['cutoff_kp']


def corrections(raw,c,mit):
    x=prior.inputs(raw,c,TIMING)[0]
    changed=mit.copy()
    h=Hold(seed(raw,c))
    for i,m in enumerate(c['walk']):
        changed[i,12:,2]=h.update(m,x[i,12:,0])
    return changed


def predict(raw,c,lag,teacher=True):
    u=command(raw['cmd_board_ns'],raw['cmd'],c['steps'],lag)
    mit,speed,*_=prior.infer(raw,dict(c,u=u),TIMING,teacher=teacher)
    return corrections(raw,c,mit),speed


def changepoints(t,x):
    return t[1:][x[1:]!=x[:-1]]


def calibrate(raw):
    c=prior.clip(raw,0)
    use=c['t']>=c['start']
    truth=changepoints(c['t'],c['walk'])
    variants=[]
    for lag in LAGS_US:
        mit,_=predict(raw,c,lag)
        u=command(raw['cmd_board_ns'],raw['cmd'],c['steps'],lag)
        inferred=changepoints(c['steps'],prior.profile(u)**2>prior.CFG['cutoff_value'])
        require(len(inferred)==len(truth),'mode')
        variants.append(dict(guard_us=lag,mode_ms=((inferred-truth)/MS).tolist(),
                        **score((mit-c['actual'])[use])))
    # At equal hits take the largest margin to either neighbour (mid-gap decision delegated to freeze()).
    return variants
